import { expect, test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    CPUPolicy,
    GO1_PPO_SHAPE,
    ppoLayout,
    GO1_RESULT_LAYOUT as R,
} from "@dylanebert/shallot-rl";
import { flatten, ppoFixture, referenceAction } from "@dylanebert/shallot-rl/reference";
import type { ActorArguments } from "../src";
import { inferFixture } from "./inference-fixture";

test.skipIf(!cudaAvailable())("CUDA Cartpole Swish checkpoint matches CPU actions", async () => {
    const worlds = 128;
    const shape = {
        observations: 5,
        actions: 1,
        policy: [32, 32, 32, 32],
        value: [4],
        trajectories: worlds,
        steps: 1,
        minibatches: 1,
        epochs: 1,
    };
    const layout = ppoLayout(shape);
    const weights = Float32Array.from(
        { length: layout.parameters },
        (_, i) => Math.sin(i * 1.73) * 0.2,
    );
    const mean = Float32Array.of(-0.1, 0.5, 0.01, -2, 3);
    const deviation = Float32Array.of(0.3, 0.7, 1.2, 4, 0.5);
    const checkpoint = new Float32Array(layout.checkpointEnd);
    checkpoint.set(weights);
    checkpoint.set(mean, layout.mean);
    checkpoint.set(deviation, layout.deviation);
    const cpu = new CPUPolicy(shape, checkpoint);
    const initial = {
        weights,
        mean,
        deviation,
        variance: new Float32Array(5),
        counters: new Uint32Array(3),
    };
    const input = Float32Array.from(
        { length: worlds * 5 },
        (_, i) => Math.sin(i * 2.73) * (i % 4 === 0 ? 100 : 2),
    );
    const actual = await inferFixture(shape, initial, input);
    for (let i = 0; i < worlds; i++) {
        expect(
            Math.abs(cpu.action(input.subarray(i * 5, i * 5 + 5)) - actual[i][0]),
            `world ${i}`,
        ).toBeLessThanOrEqual(2e-5);
    }
});

const shape = { ...GO1_PPO_SHAPE, trajectories: 4, steps: 3, minibatches: 1, epochs: 1 };
const a = shape.actions;
const layout = ppoLayout(shape);

function hash(x: number) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
}
function gaussian(x: number) {
    const f = Math.fround;
    const uniform = (key: number) => f(((hash(key) >>> 8) + 0.5) / 16777216);
    return f(
        f(Math.sqrt(-2 * f(Math.log(uniform(x))))) *
            f(Math.cos(f(f(2 * Math.PI) * uniform(x ^ 0xa511e9b3)))),
    );
}
const counter = 27;
const step = 3;
const expectedDraw = (seed: number, i: number) => gaussian(hash(seed ^ counter) ^ hash(i) ^ step);
// Find a real tail draw even for the single world; do not inject samples into the kernel.
let seed = 1;
while (Math.abs(expectedDraw(seed, 0)) < 4) seed++;

function expectSameWords(actual: Float32Array, wanted: Float32Array, label: string) {
    const words = new Uint32Array(wanted.buffer);
    const mismatch = new Uint32Array(actual.buffer).findIndex((word, i) => word !== words[i]);
    expect(mismatch, label).toBe(-1);
}

for (const worlds of [1, 8192]) {
    test.skipIf(!cudaAvailable())(
        `CUDA actor Go1 parity and drive: ${worlds} worlds`,
        async () => {
            const { CUDALearner, CudaGo1Task } = await import("../src");
            const { native } = await import("../src/native");
            const { state } = ppoFixture(shape, true);
            let rng = 0x497c2ae1;
            for (const layer of state.policy.parameters) {
                for (const row of layer.weights) {
                    for (let k = 0; k < row.length; k++) {
                        rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
                        row[k] = Math.fround(((rng / 2 ** 32 - 0.5) * 2) / Math.sqrt(row.length));
                    }
                }
            }
            // Wide scales make the pre-tanh Jacobian matter, even when tanh rounds to ±1.
            state.policy.parameters.at(-1)!.bias[a] = 12;
            const stats = ({ mean, variance, deviation }: typeof state.statistics) => ({
                mean: new Float32Array(mean),
                variance: new Float32Array(variance),
                deviation: new Float32Array(deviation),
            });
            const initial = {
                weights: new Float32Array(
                    [state.policy, state.value].flatMap((n) => n.parameters.flatMap(flatten)),
                ),
                ...stats(state.statistics),
                valueNormalizer: stats(state.valueStatistics!),
                counters: new Uint32Array([state.statistics.count, 0, state.step]),
            };
            const checkpoint = new Float32Array(layout.checkpointEnd);
            checkpoint.set(initial.weights);
            for (const field of ["mean", "variance", "deviation"] as const) {
                checkpoint.set(initial[field], layout[field]);
                checkpoint.set(initial.valueNormalizer[field], layout.valueNormalizer![field]);
            }
            const cpu = new CPUPolicy(shape, checkpoint);
            const learner = new CUDALearner(shape, initial);
            const probe = native.create(shape, initial);
            const task = new CudaGo1Task(worlds);
            const twin = new CudaGo1Task(worlds);
            // Deliberately nonpacked: offsets need not be in inference output order.
            const outputStride = 3 * a + 11;
            const row = native.actorTestBuffer(worlds * outputStride);
            const probeRow = native.actorTestBuffer(worlds * outputStride);
            const draws = native.actorTestBuffer(worlds * a);
            const sampledActions = native.actorTestBuffer(worlds * a);
            try {
                const pointers = task.devicePointers();
                const args: ActorArguments = {
                    worlds,
                    observations: pointers.results,
                    observationStride: R.stride,
                    observationOffset: R.observation,
                    actions: pointers.actions,
                    output: row,
                    outputStride,
                    rawOffset: a + 5,
                    logProbabilityOffset: 1,
                    meanOffset: 2 * a + 7,
                    logitOffset: 3,
                    deterministic: true,
                    seed,
                    counter,
                    step,
                };
                for (const instance of [twin, task]) {
                    instance.reset(0x123abc);
                    for (let i = 0; i < step; i++) instance.step();
                }
                learner.act({ ...args, output: probeRow });
                const deterministic = native.actorTestBuffer(worlds * a, pointers.actions);
                const results = task.readResult();
                const stochastic = { ...args, deterministic: false };
                native.act(
                    probe,
                    { ...stochastic, actions: sampledActions, output: probeRow },
                    draws,
                );
                const actions = native.actorTestBuffer(worlds * a, sampledActions);
                twin.setActions(actions);
                learner.act(stochastic);
                task.step();
                twin.step();
                const outputs = native.actorTestBuffer(worlds * outputStride, row);
                const taskActions = native.actorTestBuffer(worlds * a, pointers.actions);
                const noise = native.actorTestBuffer(worlds * a, draws);
                const errors = Array<number>(5).fill(0);
                const magnitudes = errors.slice();
                let cpuError = 0;
                let drawError = 0;
                let maxDraw = 0;
                // The reference follows one world in 8, and the last; the bit comparisons below, all.
                for (let i = (worlds - 1) % 8; i < worlds; i += 8) {
                    const obsStart = i * R.stride + R.observation;
                    const observation = results.subarray(obsStart, obsStart + shape.observations);
                    const first = i * a;
                    const out = i * outputStride;
                    const z = Array.from(noise.subarray(first, first + a));
                    const expected = referenceAction(state, Array.from(observation), z);
                    const target = cpu.actions(observation);
                    for (let j = 0; j < a; j++) {
                        cpuError = Math.max(
                            cpuError,
                            Math.abs(deterministic[first + j] - target[j]),
                        );
                        drawError = Math.max(
                            drawError,
                            Math.abs(z[j] - expectedDraw(seed, first + j)),
                        );
                        maxDraw = Math.max(maxDraw, Math.abs(z[j]));
                    }
                    const compare = (field: number, actual: number, reference: number) => {
                        errors[field] = Math.max(errors[field], Math.abs(actual - reference));
                        magnitudes[field] = Math.max(magnitudes[field], Math.abs(reference));
                    };
                    for (let j = 0; j < a; j++) {
                        compare(0, actions[first + j], expected[j]);
                        compare(1, outputs[out + args.rawOffset + j], expected[a + j]);
                        compare(3, outputs[out + args.meanOffset + j], expected[2 * a + 1 + j]);
                        compare(4, outputs[out + args.logitOffset + j], expected[3 * a + 1 + j]);
                    }
                    compare(2, outputs[out + args.logProbabilityOffset], expected[2 * a]);
                }
                console.log({ worlds, cpuError, drawError, maxDraw, errors, magnitudes });
                expect(cpuError, "CPU deterministic absolute error").toBeLessThanOrEqual(2e-5);
                expect(drawError, "WGSL draw formula").toBeLessThanOrEqual(3e-6);
                expect(maxDraw, "tail draw").toBeGreaterThan(4);
                for (const [i, field] of [
                    "tanh",
                    "raw",
                    "log probability",
                    "mean",
                    "scale logit",
                ].entries())
                    expect(errors[i], `${field} absolute error`).toBeLessThanOrEqual(
                        1e-4 * magnitudes[i],
                    );
                expectSameWords(taskActions, actions, "task actions");
                expectSameWords(task.readBodies(), twin.readBodies(), "driven bodies");
            } finally {
                for (const ptr of [row, probeRow, draws, sampledActions])
                    native.actorTestBuffer(0, ptr);
                learner.dispose();
                native.destroy(probe);
                task.dispose();
                twin.dispose();
            }
        },
        120_000,
    );
}
