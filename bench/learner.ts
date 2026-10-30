import { execFileSync } from "node:child_process";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { ppoLayout } from "../src/ppo";
import { ITERATION_SHAPE, Iteration } from "./iteration";
import { hostLoad } from "./load";

const diagnostic = process.argv.includes("--diagnostic");
const profileOnly = process.argv.includes("--profile");
if (diagnostic && os.platform() !== "darwin") throw new Error("Diagnostics are Mac-only");
let invalid = false;
function load(label: string) {
    const snapshot = hostLoad();
    console.log(JSON.stringify({ label, ...snapshot }));
    invalid ||= snapshot.competingCpu > 100;
    return snapshot.competingCpu;
}
if (!diagnostic && load("start") > 100) throw new Error("Load gate refused start");
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
// All learner buffers are storage bindings; request their largest size, not
// the adapter's maxima. The environment and inference buffers are smaller.
const layout = ppoLayout(ITERATION_SHAPE);
const largestBuffer =
    4 *
    Math.max(
        layout.size,
        layout.terminal + ITERATION_SHAPE.trajectories * ITERATION_SHAPE.observations,
        ITERATION_SHAPE.epochs * ITERATION_SHAPE.minibatches * layout.n * ITERATION_SHAPE.actions,
        ITERATION_SHAPE.epochs * ITERATION_SHAPE.trajectories,
    );
const device = await adapter.requestDevice({
    requiredFeatures: ["timestamp-query"],
    requiredLimits: {
        maxStorageBufferBindingSize: largestBuffer,
        maxBufferSize: largestBuffer,
    },
});
device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
});
console.log(
    JSON.stringify({
        host: os.hostname(),
        bun: Bun.version,
        cpu: os.cpus()[0]?.model,
        os: `${os.type()} ${os.release()}`,
        adapter: Object.fromEntries(
            ["vendor", "architecture", "device", "description", "isFallbackAdapter"].map((k) => [
                k,
                (adapter.info as unknown as Record<string, unknown>)[k],
            ]),
        ),
        adapterFeatures: [...adapter.features].sort(),
        versions: Object.fromEntries(
            await Promise.all(
                ["@dylanebert/shallot", "@dylanebert/shallot-gpu-physics", "typegpu", "webgpu"].map(
                    async (name) => [
                        name,
                        (
                            await Bun.file(
                                new URL(`../node_modules/${name}/package.json`, import.meta.url),
                            ).json()
                        ).version,
                    ],
                ),
            ),
        ),
        limits: {
            storage: device.limits.maxStorageBufferBindingSize,
            buffer: device.limits.maxBufferSize,
        },
        diagnostic,
        profileOnly,
        seed: 42,
    }),
);
console.log(
    "2048 envs, 16x30 rollout, 16 epochs x32 minibatches; both rates count the 983040-sample batch once, not sixteen times; seeded device LeCun uniform, action/entropy Gaussian draws and Fisher-Yates permutations. No readback inside iteration. Wall time includes host encoding/submission and one final completion, after compilation/warmup. GPU per-kernel timings are a separate diagnostic, not subtracted from wall time. Port dt=1/60 four substeps, no damping, fresh reset at 600; reference dt=.01, damping, cached reset at 1000.",
);
void device.lost.then((info) => console.error("Device lost", info.reason, info.message));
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
const iteration = new Iteration(device);
console.log("constructed");
iteration.reset();

async function run(updateOnly: boolean, batches = 512) {
    const start = performance.now();
    if (!updateOnly) {
        for (let first = 0; first < 480; first += 30) {
            const e = device.createCommandEncoder();
            iteration.encodeRollout(e, first, first + 30);
            device.queue.submit([e.finish()]);
        }
    }
    // Keep command buffers below the desktop GPU watchdog without waiting or
    // reading back between batches. This submission overhead is timed.
    for (let first = 0; first < batches; first++) {
        const e = device.createCommandEncoder();
        iteration.encodeUpdate(e, first, first + 1);
        device.queue.submit([e.finish()]);
        // Dawn/Metal may coalesce submits until its completion event is pumped.
        // Request a flush, but do not await GPU completion or inspect results.
        void device.queue.onSubmittedWorkDone();
        await new Promise<void>((resolve) => setImmediate(resolve));
    }
    await device.queue.onSubmittedWorkDone();
    const ms = performance.now() - start;
    return {
        updateOnly,
        ms,
        ...(batches === 512
            ? { samplesPerSecond: 983040000 / ms }
            : { diagnosticMinibatches: batches }),
    };
}
try {
    console.log(JSON.stringify({ warmup: await run(false, profileOnly ? 2 : 512) }));
    for (let pair = 0; pair < (profileOnly ? 0 : 3); pair++) {
        for (const updateOnly of pair % 2 ? [true, false] : [false, true]) {
            console.log(JSON.stringify({ pair, ...(await run(updateOnly)) }));
            if (!diagnostic) load(`pair ${pair} ${updateOnly ? "update" : "whole"}`);
        }
    }
    // Separate diagnostic, not part of any whole/update wall interval. Read back
    // only timestamps after all kernels of this sampled minibatch have finished.
    const query = device.createQuerySet({ type: "timestamp", count: 512 });
    const resolve = device.createBuffer({
        size: 4096,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
        size: 4096,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const e = device.createCommandEncoder();
    const names: string[] = [];
    iteration.ppo.encodeUpdate(e, 0, 1, (stage) => {
        const index = names.length * 2;
        names.push(stage);
        return {
            querySet: query,
            beginningOfPassWriteIndex: index,
            endOfPassWriteIndex: index + 1,
        };
    });
    e.resolveQuerySet(query, 0, names.length * 2, resolve, 0);
    e.copyBufferToBuffer(resolve, 0, read, 0, names.length * 16);
    device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const times = new BigUint64Array(read.getMappedRange());
    console.log(
        JSON.stringify({
            sampledMinibatchKernelUs: names.map((stage, index) => ({
                stage,
                us: Number(times[index * 2 + 1]! - times[index * 2]!) / 1000,
            })),
            note: "One sampled minibatch plus normalizer, not a summed full-update profile.",
        }),
    );
    read.unmap();
    const rolloutStart = performance.now();
    for (let first = 0; first < 480; first += 30) {
        const encoder = device.createCommandEncoder();
        iteration.encodeRollout(encoder, first, first + 30);
        device.queue.submit([encoder.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    console.log(JSON.stringify({ rolloutDiagnosticMs: performance.now() - rolloutStart }));
    query.destroy();
    resolve.destroy();
    read.destroy();
    if (!diagnostic) load("end");
    clocks();
    console.log(diagnostic ? "DIAGNOSTIC" : `Run ${invalid ? "INVALID" : "valid"}`);
    if (invalid && !diagnostic) process.exitCode = 1;
} finally {
    iteration.dispose();
    device.destroy();
}
