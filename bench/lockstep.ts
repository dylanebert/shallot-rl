// A package learner beside the WebGPU learner on the same rollout batches: the WebGPU
// learner acts, as in a default run, and both update from each iteration's batch, the
// package keeping its own state. Each iteration's parameters are compared tensor by tensor
// at the float64 reference's tolerance, 1e-4 of the tensor's largest magnitude, so drift
// between learners is measured apart from the environment's divergence over rollouts.
// A twin of the package, started with every other nonzero initial weight one float32 ulp
// away, measures the package's own sensitivity to rounding. On HumanoidWalk, shallot-rl-cuda
// diverges from its twin about as far as from the WebGPU learner (a132a15).
// bun --preload ./bench/preload.ts bench/lockstep.ts <cartpole|humanoid> <learner module> [iterations=5] [seed=0]
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { HUMANOID } from "../src/humanoid";
import { ITERATION_SHAPE, Iteration } from "../src/iteration";
import type { HostParameters, Learner, LearnerFactory } from "../src/learner";
import { ppoLayout } from "../src/ppo";
import { CARTPOLE } from "../src/task";

const [target, module, count = "5", seedText = "0"] = process.argv.slice(2);
if ((target !== "cartpole" && target !== "humanoid") || !module)
    throw new Error("Usage: lockstep.ts <cartpole|humanoid> <learner module> [iterations] [seed]");
const task = target === "humanoid" ? HUMANOID : CARTPOLE;
const seed = Number(seedText);
const createLearner: LearnerFactory = (await import(module)).createLearner;
const shape = { ...ITERATION_SHAPE, observations: task.observations, actions: task.actions };
const l = ppoLayout(shape);
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
const size =
    4 *
    Math.max(
        l.size,
        l.terminal + 32768 * task.observations,
        16 * 983040 * task.actions,
        16 * 32768,
    );
const batchBytes =
    4 *
    (l.oldDistribution +
        shape.trajectories * shape.steps * 2 * task.actions +
        shape.epochs * shape.trajectories * shape.steps * task.actions +
        shape.epochs * shape.trajectories);
const device = await adapter.requestDevice({
    requiredLimits: {
        maxBufferSize: Math.max(size, batchBytes),
        maxStorageBufferBindingSize: size,
    },
});
device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
});
const iteration = new Iteration(device, seed, true, task);
iteration.reset();
const learner = await createLearner(shape, iteration.webgpu.parameters);
const initial = await iteration.webgpu.parameters.readHost();
const nudged = new Float32Array(initial.weights);
const bits = new Uint32Array(nudged.buffer);
for (let i = 0; i < bits.length; i += 2) if (nudged[i] !== 0) bits[i] += 1;
const twin = await createLearner(shape, {
    readHost: async () => ({ ...initial, weights: nudged }),
});
let packaged!: HostParameters;
let twinned!: HostParameters;
let time = 0;
// Reads the batch for the package first; the WebGPU update leaves the batch's buffers unchanged.
const both: Learner = {
    async update(batch) {
        const start = performance.now();
        packaged = await (await learner.update(batch)).readHost();
        time = performance.now() - start;
        twinned = await (await twin.update(batch)).readHost();
        return iteration.webgpu.update(batch);
    },
    dispose() {},
};
const tensors: [string, keyof HostParameters, number, number][] = [];
for (const [name, layers] of [
    ["policy", l.p.layers],
    ["value", l.v.layers],
] as const)
    layers.forEach((layer, i) => {
        tensors.push([`${name}.${i}.weight`, "weights", layer.weight, layer.input * layer.width]);
        tensors.push([`${name}.${i}.bias`, "weights", layer.bias, layer.width]);
    });
for (const key of ["mean", "variance", "deviation"] as const)
    tensors.push([`normalizer.${key}`, key, 0, task.observations]);
// Each tensor's largest error relative to its largest expected magnitude, worst first.
function distance(actual: HostParameters, expected: HostParameters) {
    const errors: [string, number][] = tensors.map(([name, key, offset, length]) => {
        let error = 0;
        let largest = 0;
        for (let i = offset; i < offset + length; i++) {
            error = Math.max(error, Math.abs(actual[key][i] - expected[key][i]));
            largest = Math.max(largest, Math.abs(expected[key][i]));
        }
        return [name, error / largest];
    });
    return errors.sort((a, b) => b[1] - a[1]);
}
let failed = false;
try {
    for (let index = 1; index <= Number(count); index++) {
        for (let first = 0; first < 480; first += 30) {
            const e = device.createCommandEncoder();
            iteration.encodeRollout(e, first, first + 30);
            device.queue.submit([e.finish()]);
        }
        await iteration.learn(both);
        const expected = await iteration.webgpu.parameters.readHost();
        const worst = distance(packaged, expected);
        failed ||= !(worst[0][1] <= 1e-4);
        console.log(
            JSON.stringify({
                iteration: index,
                worst: worst.slice(0, 3),
                pass: worst[0][1] <= 1e-4,
                twin: distance(twinned, packaged).slice(0, 3),
                counters: [...packaged.counters],
                expectedCounters: [...expected.counters],
                packageUpdateMs: time,
                packageTime: (learner as { time?: unknown }).time,
            }),
        );
        iteration.env.reset((seed + Math.imul(index, 0x9e3779b9)) >>> 0);
    }
} finally {
    learner.dispose();
    twin.dispose();
    iteration.dispose();
    device.destroy();
}
process.exitCode = failed ? 1 : 0;
