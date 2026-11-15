import { execFileSync } from "node:child_process";
import os from "node:os";
import { parseArgs } from "node:util";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import type { Learner, LearnerFactory } from "../src/learner";
import { ppoLayout } from "../src/ppo";
import { Iteration } from "./iteration";
import { learnerTask } from "./learner-task";
import { hostLoad } from "./load";
import { profileUpdate } from "./update-profile";

const { values } = parseArgs({
    args: process.argv.slice(2),
    options: {
        env_name: { type: "string", default: "CartpoleBalance" },
        diagnostic: { type: "boolean" },
        profile: { type: "boolean" },
        learner: { type: "string" },
    },
});
const envName = values.env_name;
const { task, shape } = learnerTask(envName);
const diagnostic = values.diagnostic ?? false;
const profileOnly = values.profile ?? false;
// A package learner's update is timed as training runs it: the seeded draws, the batch's
// host crossing, the update and its parameters' return to the WebGPU actor.
const createLearner: LearnerFactory | undefined = values.learner
    ? (await import(values.learner)).createLearner
    : undefined;
if (createLearner && profileOnly) throw new Error("--profile times the WebGPU learner only");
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
// A package learner's batch is read back through one staging buffer of all three.
const layout = ppoLayout(shape);
const storage =
    4 *
    Math.max(
        layout.size,
        layout.terminal + shape.trajectories * shape.observations,
        shape.epochs * shape.minibatches * layout.n * shape.actions,
        shape.epochs * shape.trajectories,
    );
const staging =
    4 *
    (layout.oldDistribution +
        shape.trajectories * shape.steps * 2 * shape.actions +
        shape.epochs * shape.minibatches * layout.n * shape.actions +
        shape.epochs * shape.trajectories);
const largestBuffer = createLearner ? Math.max(storage, staging) : storage;
const device = await adapter.requestDevice({
    requiredFeatures: ["timestamp-query"],
    requiredLimits: {
        maxStorageBufferBindingSize: storage,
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
        learner: values.learner ?? "webgpu",
        envName,
        shape,
    }),
);
console.log(
    `${envName}: ${shape.observations} observations, ${shape.actions} actions. 2048 envs, 16x30 rollout, 16 epochs x32 minibatches; both rates count the 983040-sample batch once, not sixteen times; seeded device LeCun uniform, action/entropy Gaussian draws and Fisher-Yates permutations. No readback inside iteration. Wall time includes host encoding/submission and one final completion, after compilation/warmup. GPU per-kernel timings are a separate diagnostic, not subtracted from wall time. Port dt=1/60 four substeps, fresh reset at ${task.episodeLength}; reference dt=${envName === "HumanoidWalk" ? ".025" : ".01"}, cached reset at 1000. Whole iterations include each task's differing physics; update-only uses resident data.`,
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
const iteration = new Iteration(device, 42, true, task);
console.log("constructed");
iteration.reset();
const learner: Learner | undefined = await createLearner?.(shape, iteration.webgpu.parameters);

async function run(updateOnly: boolean, batches = 512) {
    const start = performance.now();
    if (!updateOnly) {
        for (let first = 0; first < 480; first += 30) {
            const e = device.createCommandEncoder();
            iteration.encodeRollout(e, first, first + 30);
            device.queue.submit([e.finish()]);
        }
    }
    if (learner) {
        await iteration.learn(learner);
        const ms = performance.now() - start;
        const parts = learner as { time?: unknown; profile?: () => Record<string, number> };
        return {
            updateOnly,
            ms,
            samplesPerSecond: 983040000 / ms,
            time: parts.time,
            ...(parts.profile ? { profile: parts.profile() } : {}),
        };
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
const monitor = diagnostic ? undefined : setInterval(() => load("minute"), 60000);
try {
    console.log(JSON.stringify({ warmup: await run(false) }));
    for (let pair = 0; pair < (profileOnly ? 0 : 3); pair++) {
        for (const updateOnly of pair % 2 ? [true, false] : [false, true]) {
            console.log(JSON.stringify({ pair, ...(await run(updateOnly)) }));
            if (!diagnostic) load(`pair ${pair} ${updateOnly ? "update" : "whole"}`);
        }
    }
    if (profileOnly) await profileUpdate(device, iteration);
    if (!diagnostic) load("end");
    clocks();
    console.log(diagnostic ? "DIAGNOSTIC" : `Run ${invalid ? "INVALID" : "valid"}`);
    if (invalid && !diagnostic) process.exitCode = 1;
} finally {
    clearInterval(monitor);
    learner?.dispose();
    iteration.dispose();
    device.destroy();
}
