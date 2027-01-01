import { expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    BERKELEY_PPO_SHAPE,
    BERKELEY_RESULT,
    BERKELEY_TASK,
    CPUPolicy,
    frameBytes,
    GO1_PPO_SHAPE,
    GO1_TASK,
    GO1_HISTORY_LAYOUT as H,
    headerBytes,
    loadPolicy,
    PPO_DEFAULTS,
    parseHeader,
    ppoLayout,
    GO1_RESULT_LAYOUT as R,
    readFrame,
} from "@dylanebert/shallot-rl";
import { raceStarts } from "../../tests/race-starts";
import { initialTrainingState } from "../src/training-state";

const shape = { ...GO1_PPO_SHAPE, trajectories: 4, steps: 3, epochs: 1, minibatches: 1 };
const worlds = shape.trajectories;
const a = shape.actions;
const seed = 42;
const actorStride = 3 * a + 1;

import { inferFixture } from "./inference-fixture";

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
    "CUDA retargets training and evaluation worlds without changing learner state",
    async () => {
        const { createTrainingBackend } = await import("../src");
        const backend = await createTrainingBackend({
            task: "berkeley-humanoid",
            seed,
            shape: {
                ...BERKELEY_PPO_SHAPE,
                trajectories: worlds,
                steps: 3,
                epochs: 1,
                minibatches: 1,
            },
            forwardReward: { race: { target: raceStarts.berkeley, start: raceStarts.berkeley } },
            schedule: {
                worlds,
                requestedSteps: worlds * 3,
                updatesPerReset: 1,
                resetsPerEval: 1,
                iterations: 1,
                rewardHorizon: BERKELEY_TASK.episodeSteps,
            },
        });
        try {
            await backend.reset();
            await backend.rollout();
            await backend.learn();
            await backend.drain();
            const checkpoint = await backend.checkpoint();
            const header = backend.recordHeader!;
            const rollout = async () => {
                backend.resetEnvironment(seed);
                await backend.rollout();
                const data = await backend.drain();
                const frame = data.slice(0, frameBytes(header));
                // The reward is clamped at zero; the tracking term under it is not.
                const first = frame.length - header.worlds * header.resultBytes;
                const result = new Float32Array(frame.buffer, first, header.resultBytes / 4);
                return {
                    actions: readFrame(header, frame).map((world) => world.actions),
                    tracking: result[BERKELEY_RESULT.scaledTerms],
                };
            };
            const near = await rollout();
            const zeroNear = await backend.evaluateZeroAction();
            await backend.setRaceTarget!(4);
            sameWords(
                new Uint32Array(await backend.checkpoint()),
                new Uint32Array(checkpoint),
                "retarget checkpoint",
            );
            const far = await rollout();
            const zeroFar = await backend.evaluateZeroAction();
            expect(far.actions).toEqual(near.actions);
            expect(far.tracking).not.toBe(near.tracking);
            if (typeof zeroNear === "number" || typeof zeroFar === "number")
                throw new Error("Expected race speed");
            expect(zeroFar.episodeReward).toBeLessThan(zeroNear.episodeReward);
            expect(zeroFar.forwardSpeed).toBe(zeroNear.forwardSpeed);
        } finally {
            backend.dispose?.();
        }
    },
    30_000,
);

cudaTest(
    "CUDA training checkpoint loads and matches deterministic actions on Go1 Results",
    async () => {
        const { createTrainingBackend, CUDALearner, CudaGo1Task } = await import("../src");
        const { native } = await import("../src/native");
        const backend = await createTrainingBackend({
            task: "go1",
            seed,
            shape,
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
                // An epoch reset restarts the worlds, not the learner's stream of action noise.
                await backend.drain();
                backend.resetEnvironment(seed);
                await backend.rollout();
                const header = backend.recordHeader;
                const [frame] = readFrame(
                    header,
                    (await backend.drain()).subarray(0, frameBytes(header)),
                );
                env.reset(seed);
                twin.rolloutBefore({ ...fields, step: 0, counter: 1 });
                expect(frame.actions).toEqual(
                    Array.from(native.deviceBuffer(worlds * a, fields.actions).subarray(0, a)),
                );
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
    "CUDA Cartpole stochastic evaluation holds one full episode and early tally",
    async () => {
        const { CUDALearner, CudaCartpoleTask } = await import("../src");
        const { native } = await import("../src/native");
        const { createEvaluator, createRecorder } = await import("../src/training-backend");
        const worlds = 128,
            horizon = 600,
            seed = 42;
        const shape = {
            observations: 5,
            actions: 1,
            policy: [4],
            value: [4],
            trajectories: worlds,
            minibatches: 1,
            epochs: 1,
            steps: 1,
        };
        const task = new CudaCartpoleTask(worlds);
        const learner = new CUDALearner(shape, initialTrainingState(shape, seed));
        const evaluator = createEvaluator(task, seed);
        const recorder = createRecorder(task, horizon, seed, worlds);
        const R = task.resultLayout;
        const stepTask = task.step.bind(task);
        let forceEnd = false;
        task.step = (inspect, beforeEvaluation) =>
            stepTask(() => {
                if (forceEnd) {
                    const result = task.readResults();
                    const flags = new Uint32Array(result.buffer, result.byteOffset, result.length);
                    for (let i = 0; i < worlds; i++)
                        flags[i * R.stride + R.terminated] = [1, 2, 4, 4][i % 4];
                    native.actorTestBuffer(
                        result.length,
                        task.devicePointers().results,
                        new Float32Array(result.buffer, result.byteOffset, result.length),
                    );
                }
                inspect?.();
            }, beforeEvaluation);
        const run = (index: number, capture?: (step: number) => void) => {
            evaluator.reset(index);
            for (let step = 0; step < horizon; step++)
                evaluator.step(learner, index, step, () => capture?.(step));
            return evaluator.score();
        };
        try {
            const score = run(0, () => recorder.capture());
            const frames = recorder.drain();
            const size = frameBytes(recorder.header);
            expect(frames.length / size).toBe(horizon);
            const ended = new Uint32Array(worlds);
            let moving = 0,
                sum = 0;
            for (let step = 0; step < horizon; step++) {
                const frame = readFrame(
                    recorder.header,
                    frames.subarray(step * size, (step + 1) * size),
                );
                frame.forEach((row, world) => {
                    expect(row.episodeStep).toBe((step + 1) % horizon);
                    sum += row.reward;
                    if (Math.abs(row.action) > 0.01) moving++;
                    if (row.ended) ended[world]++;
                });
            }
            expect(ended).toEqual(new Uint32Array(worlds).fill(1));
            expect(score).toMatchObject({
                meanEpisodeLength: horizon,
                fallShare: 0,
                lateralBoundShare: 0,
                timeLimitShare: 1,
            });
            expect(moving).toBeGreaterThan(60_000);
            expect(Math.abs(score.episodeReward - sum / worlds)).toBeLessThan(0.001);
            expect(Math.abs(score.rewardPerStep - score.episodeReward / horizon)).toBeLessThan(
                1e-12,
            );
            expect(run(0)).toEqual(score);
            expect(run(1).rewardPerStep).not.toBe(score.rewardPerStep);
            // Each evaluation has its own starts, and the same ones again.
            const starts = [0, 1, 0].map((index) => {
                evaluator.reset(index);
                return task.readResults().subarray(0, 5).join();
            });
            expect(starts[1]).not.toBe(starts[0]);
            expect(starts[2]).toBe(starts[0]);
            forceEnd = true;
            let first = 0;
            const early = run(0, (step) => {
                if (step === 0) {
                    recorder.capture();
                    first =
                        readFrame(recorder.header, recorder.drain()).reduce(
                            (sum, row) => sum + row.reward,
                            0,
                        ) / worlds;
                    forceEnd = false;
                }
            });
            expect(Math.abs(early.episodeReward - first)).toBeLessThan(1e-6);
            expect(Math.abs(early.rewardPerStep - first)).toBeLessThan(1e-6);
            expect(early).toMatchObject({
                meanEpisodeLength: 1,
                fallShare: 0.25,
                lateralBoundShare: 0.25,
                timeLimitShare: 0,
            });
        } finally {
            recorder.dispose();
            evaluator.dispose();
            learner.dispose();
            task.dispose();
        }
    },
    30_000,
);

cudaTest(
    "CUDA Cartpole recorder retains 605 frames over repeated drains",
    async () => {
        const { CudaCartpoleTask } = await import("../src");
        const { native } = await import("../src/native");
        const { createRecorder } = await import("../src/training-backend");
        const seed = 0;
        const task = new CudaCartpoleTask(4);
        const recorder = createRecorder(task, 120, seed, 2);
        const header = recorder.header;
        const size = frameBytes(header);
        const expected = new Uint8Array(256 + 605 * size);
        const got = new Uint8Array(expected.length);
        const { recordHeaderFromCounts } = await import("@dylanebert/shallot-rl");
        expected.set(
            headerBytes(
                recordHeaderFromCounts({
                    resultBytes: task.resultLayout.stride * 4,
                    bodies: task.bodyCount,
                    actions: 1,
                    numEnvs: 4,
                    worlds: 2,
                    policy: "ppo",
                    seed,
                }),
            ),
        );
        got.set(headerBytes(header));
        let offset = 256;
        try {
            task.reset(seed);
            for (let step = 0; step < 605; step++) {
                task.setActions(Float32Array.of(Math.sin(step * 0.03), -0.25, 0, 0));
                task.step(() => {
                    recorder.capture();
                    const frame = new Uint32Array(expected.buffer, 256 + step * size, size / 4);
                    const bodies = words(task.readBodies()).subarray(
                        0,
                        2 * task.bodyCount * header.bodyStride,
                    );
                    frame.set(bodies);
                    frame.set(
                        words(native.deviceBuffer(2, task.devicePointers().actions)),
                        bodies.length,
                    );
                    frame.set(
                        task.readResults().subarray(0, 2 * task.resultLayout.stride),
                        bodies.length + 2,
                    );
                });
                if ((step + 1) % 120 === 0 || step === 604) {
                    const drain = recorder.drain();
                    expect(drain.length).toBe((step === 604 ? 5 : 120) * size);
                    got.set(drain, offset);
                    offset += drain.length;
                }
            }
            expect(offset).toBe(256 + 605 * size);
            sameWords(
                new Uint32Array(got.buffer),
                new Uint32Array(expected.buffer),
                "header and all 605 frames",
            );
            for (const step of [599, 600]) {
                const data = got.subarray(256 + step * size, 256 + (step + 1) * size);
                for (const row of readFrame(parseHeader(got), data)) {
                    expect(row.ended).toBe(step === 599);
                    expect(row.episodeStep).toBe(step === 599 ? 0 : 1);
                }
            }
        } finally {
            recorder.dispose();
            task.dispose();
        }
    },
    30_000,
);

cudaTest(
    "CUDA Humanoid injected 67x21 rollout, record, evaluation and checkpoint stay coupled",
    async () => {
        const { CUDALearner, CudaHumanoidTask } = await import("../src");
        const { native } = await import("../src/native");
        const { createEvaluator, createRecorder } = await import("../src/training-backend");
        const { encodeCheckpoint } = await import("../src/training-state");
        const worlds = 2,
            steps = 30,
            o = 67,
            a = 21;
        const shape = {
            observations: o,
            actions: a,
            policy: PPO_DEFAULTS.policy,
            value: PPO_DEFAULTS.value,
            trajectories: worlds,
            steps,
            minibatches: 1,
            epochs: 1,
        };
        const initial = initialTrainingState(shape, 17);
        const learner = new CUDALearner(shape, initial);
        const task = new CudaHumanoidTask(worlds);
        const R = task.resultLayout;
        const pointers = task.devicePointers();
        const recorder = createRecorder(task, steps, 17, worlds);
        const evaluator = createEvaluator(task, 29);
        const layout = ppoLayout(shape);
        const result = new Float32Array(worlds * R.stride);
        const flags = words(result);
        const fields = {
            worlds,
            ...pointers,
            seed: 17,
            counter: 0,
            resultStride: R.stride,
            observationOffset: R.observation,
            rewardOffset: R.reward,
            terminatedOffset: R.terminated,
            truncatedOffset: R.truncated,
        };
        const publish = (t: number) => {
            for (let w = 0; w < worlds; w++) {
                const base = w * R.stride;
                for (let j = 0; j < o; j++) {
                    result[base + R.observation + j] = j * 0.01 + (t % 3) * 0.001;
                    result[base + R.finalObservation + j] = j * 0.01 + (t % 3 || 3) * 0.001;
                }
                result[base + R.reward] = 1;
                flags[base + R.truncated] = Number(t > 0 && t % 3 === 0);
                flags[base + R.steps] = t % 3 || (t ? 3 : 0);
            }
            native.actorTestBuffer(result.length, pointers.results, result);
        };
        try {
            task.reset(17);
            publish(0);
            for (let step = 0; step < steps; step++) {
                learner.rolloutBefore({ ...fields, step });
                publish(step + 1);
                learner.rolloutAfter({ ...fields, step });
                recorder.capture();
            }
            const { rollout } = learner.readRolloutForTest(worlds);
            const header = parseHeader(headerBytes(recorder.header));
            const bodyWords = task.bodyCount * header.bodyStride * worlds;
            const bodies = words(task.readBodies());
            expect(header.shape).toEqual([o, a, task.bodyCount]);
            const data = recorder.drain();
            const size = frameBytes(header);
            expect(data.length).toBe(steps * size);
            const finalActions = native.deviceBuffer(worlds * a, pointers.actions);
            for (let t = 0; t < steps; t++) {
                const bytes = data.subarray(t * size, (t + 1) * size);
                sameWords(
                    new Uint32Array(bytes.buffer, bytes.byteOffset, bodyWords),
                    bodies,
                    `pose frame ${t}`,
                );
                const frames = readFrame(header, bytes);
                expect(frames).toHaveLength(worlds);
                for (let w = 0; w < worlds; w++) {
                    const k = (w * steps + t) * layout.row;
                    const frame = frames[w];
                    expect([
                        frame.poses.length,
                        frame.actions?.length,
                        frame.reward,
                        frame.episodeStep,
                        frame.ended,
                    ]).toEqual([task.bodyCount, a, 1, (t % 3) + 1, t % 3 === 2]);
                    for (let j = 0; j < o; j++)
                        expect(
                            Math.abs(rollout[k + j] - (j * 0.01 + (t % 3) * 0.001)),
                        ).toBeLessThan(5e-7);
                    for (let j = 0; j < a; j++) {
                        const raw = rollout[k + o + j];
                        expect(Number.isFinite(raw)).toBe(true);
                        expect(Math.abs(frame.actions![j] - Math.tanh(raw))).toBeLessThan(5e-7);
                        if (t === steps - 1)
                            expect(frame.actions![j]).toBe(finalActions[w * a + j]);
                    }
                    expect(Array.from(rollout.subarray(k + o + a + 1, k + o + a + 4))).toEqual([
                        1,
                        1,
                        Number(t % 3 === 2),
                    ]);
                }
            }
            task.step = (inspect) => {
                publish(++evaluationSteps);
                inspect?.();
            };
            let evaluationSteps = 0;
            evaluator.reset(0);
            publish(0);
            for (let t = 0; t < 3; t++) evaluator.step(learner, 0, t);
            const score = evaluator.score();
            expect([evaluationSteps, score.episodeReward, score.rewardPerStep]).toEqual([3, 3, 1]);
            const policy = new CPUPolicy(
                shape,
                new Float32Array(encodeCheckpoint(shape, learner.readCheckpointState())),
            );
            const obs = Float32Array.from({ length: o }, (_, j) => j * 0.01);
            const [gpu] = await inferFixture(shape, initial, obs);
            policy.actions(obs).forEach((action, j) => {
                expect(Math.abs(action - gpu[j])).toBeLessThan(5e-6);
            });
        } finally {
            evaluator.dispose();
            recorder.dispose();
            task.dispose();
            learner.dispose();
        }
    },
);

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
