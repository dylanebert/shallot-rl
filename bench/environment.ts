import { execFileSync } from "node:child_process";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { CartpoleBalance } from "../src";
import { EnvironmentRollout } from "./environment-rollout";
import { humanoidEnvironment } from "./humanoid-environment";
import { hostLoad } from "./load";

if (process.argv[2] === "humanoid") {
    const args = process.argv.slice(3);
    const diagnostic = args[0] === "--diagnostic";
    if (diagnostic) args.shift();
    await humanoidEnvironment(args.map(Number), diagnostic);
    process.exit(process.exitCode ?? 0);
}

const steps = 10560;
const profileSteps = 1020;
const args = process.argv.slice(2);
const diagnostic = args[0] === "--diagnostic";
if (diagnostic) args.shift();
if (diagnostic && os.platform() !== "darwin") throw new Error("Ungated diagnostics are Mac-only");
const physicsOnly = args[0] === "--physics-only";
if (physicsOnly) args.shift();
const counts = args.map(Number);
if (!counts.length) counts.push(1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072);
let invalid = false;
function load(label: string) {
    const snapshot = hostLoad();
    console.log(JSON.stringify({ label, ...snapshot }));
    invalid ||= snapshot.competingCpu > 100;
    return snapshot.competingCpu;
}
if (load("start") > 100 && !diagnostic)
    throw new Error("Competing CPU exceeds 100%; refusing to start");
function clocks() {
    if (os.platform() === "linux")
        console.log(
            execFileSync("nvidia-smi", [
                "--query-gpu=name,driver_version,clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv",
            ])
                .toString()
                .trim(),
        );
}
clocks();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
if (!adapter.features.has("timestamp-query")) throw new Error("timestamp-query required");
const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
device.addEventListener("uncapturederror", (event) => {
    throw new Error(event.error.message);
});
const shallot = await Bun.file(
    new URL("../node_modules/@dylanebert/shallot/package.json", import.meta.url),
).json();
console.log(
    JSON.stringify({
        host: os.hostname(),
        cpu: os.cpus()[0]?.model,
        os: `${os.type()} ${os.release()}`,
        bun: Bun.version,
        shallot: shallot.version,
        physics: (
            await Bun.file(
                new URL(
                    "../node_modules/@dylanebert/shallot-gpu-physics/package.json",
                    import.meta.url,
                ),
            ).json()
        ).version,
        webgpu: (
            await Bun.file(new URL("../node_modules/webgpu/package.json", import.meta.url)).json()
        ).version,
        adapter: Object.fromEntries(
            ["vendor", "architecture", "device", "description", "isFallbackAdapter"].map((k) => [
                k,
                (adapter.info as unknown as Record<string, unknown>)[k],
            ]),
        ),
        steps,
        profileSteps,
        counts,
        physicsOnly,
        diagnostic,
        limits: {
            maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
            maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
        },
    }),
);
console.log(
    "22 calls of 16x30 steps (10560 total). Environment calls retain trainer-layout observations, rewards, termination/truncation masks and terminal observations; physics-only calls do not. Synchronized: sum of per-call submit-to-completion intervals, encoding excluded. Asynchronous: first call encoding through final completion including all encoding/submission. Both exclude initial reset, compilation and >=2s warmup; no timed readback. Fixed zero actions; environment includes reward, observation and fresh randomized autoreset at step 600. Physics-only omits environment kernels and autoreset. Separate timestamp rollout: resetSpan includes two empty bracketing passes; other stages sum pass GPU durations. Port dt=1/60, four substeps, no joint damping; MuJoCo dt=0.01 and limit response differ. Comparison count 2048; all sweep rows retained.",
);
try {
    for (const count of counts) {
        const env = new CartpoleBalance(device, count);
        const batch = physicsOnly ? env.physics : env;
        const history = physicsOnly ? undefined : new EnvironmentRollout(device, env, count, 5, 1);
        async function rollout(synchronized: boolean) {
            let ms = 0;
            const rolloutStart = performance.now();
            for (let i = 0; i < steps; i += 480) {
                const encoder = device.createCommandEncoder();
                for (let outer = 0; outer < 16; outer++)
                    for (let inner = 0; inner < 30; inner++) {
                        if (history) history.encode(encoder, outer * 30 + inner, env);
                        else batch.encode(encoder);
                    }
                const commands = encoder.finish();
                const start = performance.now();
                device.queue.submit([commands]);
                if (synchronized) {
                    await device.queue.onSubmittedWorkDone();
                    ms += performance.now() - start;
                }
            }
            if (!synchronized) {
                await device.queue.onSubmittedWorkDone();
                ms = performance.now() - rolloutStart;
            }
            return ms;
        }
        for (const synchronized of [true, false]) {
            const boundary = synchronized ? "synchronized" : "asynchronous";
            const warm = performance.now();
            do {
                batch.reset();
                await device.queue.onSubmittedWorkDone();
                await rollout(synchronized);
            } while (performance.now() - warm < 2000);
            batch.reset();
            await device.queue.onSubmittedWorkDone();
            const ms = await rollout(synchronized);
            console.log(
                JSON.stringify({
                    count,
                    boundary,
                    ms,
                    worldStepsPerSecond: (count * steps * 1000) / ms,
                    simulatedSecondsPerSecond: (count * steps * 1000) / ms / 60,
                }),
            );
            load(`after ${count} ${boundary}`);
        }
        history?.dispose();
        const query = device.createQuerySet({ type: "timestamp", count: 4096 });
        const resolve = device.createBuffer({
            size: 4096 * 8,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        const read = device.createBuffer({
            size: 4096 * 8,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const totals: Record<string, number> = {};
        batch.reset();
        await device.queue.onSubmittedWorkDone();
        for (let i = 0; i < profileSteps; i++) {
            const names: string[] = [];
            const encoder = device.createCommandEncoder();
            batch.encode(encoder, (stage) => {
                const index = names.length * 2;
                names.push(stage);
                return {
                    querySet: query,
                    beginningOfPassWriteIndex: index,
                    endOfPassWriteIndex: index + 1,
                };
            });
            encoder.resolveQuerySet(query, 0, names.length * 2, resolve, 0);
            encoder.copyBufferToBuffer(resolve, 0, read, 0, names.length * 16);
            device.queue.submit([encoder.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const times = new BigUint64Array(read.getMappedRange());
            names.forEach((name, j) => {
                totals[name] = (totals[name] ?? 0) + Number(times[j * 2 + 1]! - times[j * 2]!);
            });
            read.unmap();
        }
        console.log(
            JSON.stringify({
                count,
                stageMicrosecondsPerBatchedStep: Object.fromEntries(
                    Object.entries(totals).map(([k, ns]) => [k, ns / profileSteps / 1000]),
                ),
            }),
        );
        query.destroy();
        resolve.destroy();
        read.destroy();
        env.dispose();
        load(`after ${count}`);
    }
    load("end");
    clocks();
    console.log(
        diagnostic
            ? "DIAGNOSTIC: ungated Mac run, not qualification"
            : `Run ${invalid ? "INVALID" : "valid"}`,
    );
    if (invalid && !diagnostic) process.exitCode = 1;
} finally {
    device.destroy();
}
