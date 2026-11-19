import { expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    frameBytes,
    GO1_PPO_SHAPE,
    GO1_TASK,
    GO1_HISTORY_LAYOUT as H,
    loadPolicy,
    ppoLayout,
    GO1_RESULT_LAYOUT as R,
} from "@dylanebert/shallot-rl";
import {
    headerBytes,
    parseHeader,
    readFrame,
} from "../node_modules/@dylanebert/shallot-rl/src/record";
import { initialTrainingState } from "../src/training-state";

const shape = { ...GO1_PPO_SHAPE, trajectories: 4, steps: 3, epochs: 1, minibatches: 1 };
const worlds = shape.trajectories;
const a = shape.actions;
const seed = 42;
const actorStride = 3 * a + 1;
const cudaTest = cudaAvailable() ? test : test.skip;
const words = (x: Float32Array) => new Uint32Array(x.buffer, x.byteOffset, x.length);
function sameWords(actual: Uint32Array, expected: Uint32Array, label: string) {
    expect(actual.length, label).toBe(expected.length);
    expect(
        actual.findIndex((word, i) => word !== expected[i]),
        label,
    ).toBe(-1);
}

cudaTest(
    "CUDA training checkpoint loads and matches deterministic actions on Go1 Results",
    async () => {
        const { createTrainingBackend, CUDALearner, CudaGo1Task } = await import("../src");
        const { native } = await import("../src/native");
        const backend = await createTrainingBackend({
            task: "go1",
            seed,
            shape,
            iterations: 1,
            schedule: {
                worlds,
                requestedSteps: worlds * shape.steps,
                updatesPerReset: 1,
                resetsPerEval: 1,
                iterations: 1,
                rewardHorizon: GO1_TASK.episodeSteps,
            },
        });
        const env = new CudaGo1Task(worlds);
        const path = mkdtempSync(join(tmpdir(), "cuda-go1-checkpoint-"));
        const output = native.deviceBuffer(worlds * actorStride);
        try {
            await backend.reset();
            await backend.rollout();
            await backend.learn();
            const checkpoint = await backend.checkpoint();
            const layout = ppoLayout(shape);
            expect(checkpoint.byteLength).toBe(layout.checkpointEnd * 4 + 16);
            const counters = new Uint32Array(checkpoint, layout.checkpointEnd * 4);
            expect(Array.from(counters)).toEqual([worlds * shape.steps, 0, 1, 0]);
            const file = join(path, "checkpoint.bin");
            await Bun.write(file, checkpoint);
            await Bun.write(
                join(path, "checkpoint.json"),
                JSON.stringify({ format: "shallot-ppo-1", shape, bytes: layout.checkpointEnd * 4 }),
            );
            const cpu = await loadPolicy(file);
            const initial = initialTrainingState(shape, seed);
            const twin = new CUDALearner(shape, initial);
            try {
                env.reset(seed);
                const fields = {
                    worlds,
                    ...env.devicePointers(),
                    seed,
                    counter: 0,
                    resultStride: R.stride,
                    observationOffset: R.observation,
                    rewardOffset: R.reward,
                    terminatedOffset: R.terminated,
                    truncatedOffset: R.truncated,
                };
                const shard = twin.criticShard(worlds, 0);
                for (let step = 0; step < shape.steps; step++) {
                    env.captureValueInto(step, shape.steps, shard);
                    twin.rolloutBefore({ ...fields, step });
                    env.step();
                    twin.rolloutAfter({ ...fields, step });
                }
                env.captureValueInto(shape.steps, shape.steps, shard);
                twin.updateDevice(worlds, twin.rolloutDraws({ seed, counter: 0 }));
                const snapshot = new Float32Array(checkpoint);
                const state = twin.readCheckpointState();
                for (const [offset, expected] of [
                    [0, state.weights],
                    [layout.gradient, state.gradient],
                    [layout.firstMoment, state.first],
                    [layout.secondMoment, state.second],
                    [layout.mean, state.mean],
                    [layout.variance, state.variance],
                    [layout.deviation, state.deviation],
                    [layout.valueNormalizer!.mean, state.valueNormalizer!.mean],
                    [layout.valueNormalizer!.variance, state.valueNormalizer!.variance],
                    [layout.valueNormalizer!.deviation, state.valueNormalizer!.deviation],
                ] as const)
                    sameWords(
                        words(snapshot.subarray(offset, offset + expected.length)),
                        words(expected),
                        `checkpoint region ${offset}`,
                    );
                const result = env.readResult();
                twin.act({
                    worlds,
                    observations: fields.results,
                    observationStride: R.stride,
                    observationOffset: R.observation,
                    actions: fields.actions,
                    output,
                    outputStride: actorStride,
                    rawOffset: 0,
                    meanOffset: a,
                    logitOffset: 2 * a,
                    logProbabilityOffset: 3 * a,
                    deterministic: true,
                    seed,
                    counter: 0,
                    step: 0,
                });
                const actions = native.deviceBuffer(worlds * a, fields.actions);
                let error = 0;
                for (let w = 0; w < worlds; w++) {
                    const i = w * R.stride + R.observation;
                    const expected = cpu.actions(result.subarray(i, i + shape.observations));
                    for (let j = 0; j < a; j++)
                        error = Math.max(error, Math.abs(expected[j] - actions[w * a + j]));
                }
                expect(error).toBeLessThan(2e-5);
                console.log(`checkpoint deterministic action max abs ${error}`);
            } finally {
                twin.dispose();
            }
        } finally {
            native.deviceBuffer(0, output);
            env.dispose();
            backend.dispose();
            rmSync(path, { recursive: true, force: true });
        }
    },
);

cudaTest("CUDA evaluator draws and active-world accounting match scalar reads", async () => {
    const { CUDALearner, CudaGo1Task } = await import("../src");
    const { native } = await import("../src/native");
    const { createEvaluator } = await import("../src/training-backend");
    const count = 128,
        index = 3,
        horizon = 4;
    const task = new CudaGo1Task(count);
    const learner = new CUDALearner(shape, initialTrainingState(shape, seed));
    const evaluator = createEvaluator(task, seed);
    const draws = native.deviceBuffer(count * a);
    const f = Math.fround;
    function hash(x: number) {
        x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
        x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
        return x ^ (x >>> 16);
    }
    const u = (x: number) => f(((x >>> 8) + 0.5) / 16777216);
    try {
        evaluator.reset(index);
        const returns = new Float32Array(count),
            lengths = new Uint32Array(count),
            active = new Uint8Array(count).fill(1);
        let drawError = 0;
        for (let step = 0; step < horizon; step++) {
            if (step === 1) {
                task.writeHistory(H.steps, new Uint32Array([GO1_TASK.episodeSteps - 1]));
                const model = go1Model();
                const torso = model.findIndex((body) => body.parent < 0) + 1;
                task.physics.writeBodies(
                    (model.length + 1 + torso) * BODY_LAYOUT.stride + BODY_LAYOUT.rotation,
                    new Float32Array([Math.SQRT1_2, 0, 0, Math.SQRT1_2]),
                );
            }
            evaluator.step(
                learner,
                index,
                step,
                () => {
                    const rows = task.readResult(),
                        flags = words(rows);
                    if (step === 1) {
                        expect(flags[R.truncated]).toBe(1);
                        expect(flags[R.stride + R.terminated]).toBe(1);
                    }
                    for (let w = 0; w < count; w++)
                        if (active[w]) {
                            const r = w * R.stride;
                            returns[w] = f(returns[w] + rows[r + R.reward]);
                            lengths[w]++;
                            if (flags[r + R.terminated] || flags[r + R.truncated]) active[w] = 0;
                        }
                },
                draws,
            );
            const actual = native.deviceBuffer(count * a, draws);
            for (let i = 0; i < actual.length; i++) {
                const x = hash(
                    Math.imul(i + 1, 0x9e3779b9) ^ (index * GO1_TASK.episodeSteps + step) ^ seed,
                );
                const expected = f(
                    f(Math.sqrt(-2 * f(Math.log(u(x))))) *
                        f(Math.cos(f(f(6.28318530718) * u(hash(x))))),
                );
                drawError = Math.max(drawError, Math.abs(actual[i] - expected));
            }
        }
        expect(drawError).toBeLessThan(2e-6);
        const actual = evaluator.read();
        expect(words(actual.returns)).toEqual(words(returns));
        expect(actual.lengths).toEqual(lengths);
        expect(Array.from(lengths.subarray(0, 3))).toEqual([2, 2, horizon]);
        console.log(`evaluation draw max abs ${drawError}; bitwise returns and lengths`);
    } finally {
        native.deviceBuffer(0, draws);
        evaluator.dispose();
        learner.dispose();
        task.dispose();
    }
});

cudaTest(
    "CUDA recorder stores pre-reset bodies, tanh actions and Results in the replay format",
    async () => {
        const { CUDALearner, CudaGo1Task } = await import("../src");
        const { native } = await import("../src/native");
        const { createRecorder } = await import("../src/training-backend");
        const taskWorlds = 2 * worlds;
        const task = new CudaGo1Task(taskWorlds);
        const learner = new CUDALearner(
            { ...shape, trajectories: taskWorlds },
            initialTrainingState(shape, seed),
        );
        const recorder = createRecorder(task, shape.steps, seed);
        const { actions, results } = task.devicePointers();
        const expected: Uint32Array[] = [];
        try {
            task.reset(seed);
            const header = parseHeader(headerBytes(recorder.header));
            const bytes = frameBytes(header);
            const fields = {
                worlds: taskWorlds,
                actions,
                results,
                seed,
                counter: 0,
                resultStride: R.stride,
                observationOffset: R.observation,
                rewardOffset: R.reward,
                terminatedOffset: R.terminated,
                truncatedOffset: R.truncated,
            };
            for (let step = 0; step < shape.steps; step++) {
                if (step === 1)
                    task.writeHistory(H.steps, new Uint32Array([GO1_TASK.episodeSteps - 1]));
                learner.rolloutBefore({ ...fields, step });
                task.step(() => {
                    recorder.capture();
                    const frame = new Uint32Array(bytes / 4);
                    const bodies = words(task.readBodies()).subarray(
                        0,
                        worlds * header.shape![2] * header.bodyStride,
                    );
                    const action = words(native.deviceBuffer(worlds * a, actions));
                    const result = words(task.readResult()).subarray(0, worlds * R.stride);
                    frame.set(bodies);
                    frame.set(action, bodies.length);
                    frame.set(result, bodies.length + action.length);
                    expected.push(frame);
                });
            }
            const frames = recorder.drain();
            expect(frames.length).toBe(bytes * shape.steps);
            for (let step = 0; step < shape.steps; step++) {
                const frame = frames.subarray(bytes * step, bytes * (step + 1));
                sameWords(
                    new Uint32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4),
                    expected[step],
                    `frame ${step}`,
                );
                const parsed = readFrame(header, frame);
                expect(parsed).toHaveLength(worlds);
                expect(parsed[0].ended).toBe(step === 1);
                expect(parsed[0].poses).toHaveLength(header.shape![2]);
            }
            expect(recorder.drain()).toHaveLength(0);
        } finally {
            recorder.dispose();
            learner.dispose();
            task.dispose();
        }
    },
);
