import { readFileSync } from "node:fs";
import { GO1_HOME, go1Model } from "@dylanebert/shallot-gpu-physics";
import {
    frameBytes,
    GO1_TASK,
    GO1_RESULT_LAYOUT as R,
    recordHeaderFromCounts,
    type TrainingBackendFactory,
    trainingLosses,
} from "@dylanebert/shallot-rl";
import pkg from "../package.json";
import { CudaGo1Task } from "./go1-task";
import { CUDALearner } from "./learner";
import { native } from "./native";
import { encodeCheckpoint, initialTrainingState } from "./training-state";

export function createRecorder(task: CudaGo1Task, steps: number, seed: number) {
    const { worlds } = task;
    const header = recordHeaderFromCounts({
        resultBytes: R.stride * 4,
        bodies: go1Model().length + 1,
        actions: GO1_HOME.length,
        numEnvs: worlds,
        worlds: Math.min(worlds, 4),
        policy: "ppo",
        seed,
    });
    const bodies = header.worlds * header.shape![2] * header.bodyStride;
    const actions = header.worlds * header.shape![1];
    const frame = frameBytes(header) / 4;
    const ring = native.deviceBuffer(steps * frame);
    const pointers = task.devicePointers();
    const bodyPointer = task.physics.devicePointers().bodies;
    let count = 0;
    return {
        header,
        capture() {
            if (count === steps) throw new Error("Drain record ring before reuse");
            const offset = count++ * frame;
            native.copyDevice(ring, offset, bodyPointer, bodies);
            native.copyDevice(ring, offset + bodies, pointers.actions, actions);
            native.copyDevice(
                ring,
                offset + bodies + actions,
                pointers.results,
                header.worlds * R.stride,
            );
        },
        reset() {
            count = 0;
        },
        drain() {
            if (!count) return new Uint8Array();
            const frames = native.deviceBuffer(count * frame, ring);
            count = 0;
            return new Uint8Array(frames.buffer, frames.byteOffset, frames.byteLength);
        },
        dispose: () => native.deviceBuffer(0, ring),
    };
}

export function createEvaluator(task: CudaGo1Task, seed: number) {
    const { worlds } = task;
    const { actions, results } = task.devicePointers();
    const width = GO1_HOME.length;
    const stride = 3 * width + 1;
    const output = native.deviceBuffer(worlds * stride);
    const state = native.deviceBuffer(3 * worlds);
    return {
        reset: (index: number) => task.reset((seed + Math.imul(index, 0x9e3779b9)) >>> 0),
        step(
            learner: CUDALearner,
            index: number,
            step: number,
            inspect?: () => void,
            testDraws?: bigint,
        ) {
            learner.act(
                {
                    worlds,
                    observations: results,
                    observationStride: R.stride,
                    observationOffset: R.observation,
                    actions,
                    output,
                    outputStride: stride,
                    rawOffset: 0,
                    meanOffset: width,
                    logitOffset: 2 * width,
                    logProbabilityOffset: 3 * width,
                    deterministic: false,
                    evaluation: true,
                    seed,
                    counter: 0,
                    step: index * GO1_TASK.episodeSteps + step,
                },
                testDraws,
            );
            task.step(() => {
                native.evaluationSum(
                    worlds,
                    results,
                    R.stride,
                    R.reward,
                    R.terminated,
                    R.truncated,
                    step,
                    state,
                );
                inspect?.();
            });
        },
        read() {
            const data = native.deviceBuffer(2 * worlds, state);
            return {
                returns: data.subarray(0, worlds),
                lengths: new Uint32Array(data.buffer, data.byteOffset + worlds * 4, worlds),
            };
        },
        dispose() {
            native.deviceBuffer(0, state);
            native.deviceBuffer(0, output);
        },
    };
}

export const createTrainingBackend: TrainingBackendFactory = ({ task, seed, shape, schedule }) => {
    if (task !== "go1") throw new Error("The CUDA training backend only supports go1");
    const { worlds } = schedule;
    const { steps, trajectories } = shape;
    if (trajectories !== worlds || !schedule.rewardHorizon)
        throw new Error("CUDA Go1 requires one rollout chunk and a reward horizon");
    const horizon = schedule.rewardHorizon;
    const { driver: cudaDriverApi, ...device } = native.deviceDescription();
    let driver: string | undefined;
    try {
        driver = readFileSync("/proc/driver/nvidia/version", "utf8").match(
            /Kernel Module\s+(\d+(?:\.\d+)+)/,
        )?.[1];
    } catch {
        // The driver API version still works in containers without this proc entry.
    }
    const description = {
        backend: "cuda",
        ...device,
        driver,
        cudaDriverApi,
        packageVersion: pkg.version,
        shallotRl: pkg.devDependencies["@dylanebert/shallot-rl"].split("#")[1],
        shallotGpuPhysics: pkg.dependencies["@dylanebert/shallot-gpu-physics"].split("#")[1],
    };
    const env = new CudaGo1Task(worlds);
    const evalTask = new CudaGo1Task(128);
    const evaluator = createEvaluator(evalTask, (seed ^ 0xa511e9b3) >>> 0);
    const recorder = createRecorder(env, steps, seed);
    const draw = { seed, counter: 0 };
    const fields = {
        worlds,
        ...env.devicePointers(),
        seed,
        resultStride: R.stride,
        observationOffset: R.observation,
        rewardOffset: R.reward,
        terminatedOffset: R.terminated,
        truncatedOffset: R.truncated,
    };
    let learner: CUDALearner;
    let shard: bigint;
    return {
        description,
        recordHeader: recorder.header,
        reset() {
            learner?.dispose();
            learner = new CUDALearner(shape, initialTrainingState(shape, seed));
            shard = learner.criticShard(worlds, 0);
            draw.counter = 0;
            recorder.reset();
            env.reset(seed);
        },
        rollout() {
            for (let step = 0; step < steps; step++) {
                const args = { ...fields, step, counter: draw.counter };
                env.captureValueInto(step, steps, shard);
                learner.rolloutBefore(args);
                env.step(recorder.capture);
                learner.rolloutAfter(args);
            }
            env.captureValueInto(steps, steps, shard);
        },
        async learn() {
            learner.updateDevice(worlds, learner.rolloutDraws(draw));
        },
        async losses() {
            return trainingLosses(learner.readMetrics());
        },
        async drain() {
            return recorder.drain();
        },
        resetEnvironment: (seed) => env.reset(seed),
        async checkpoint() {
            return encodeCheckpoint(shape, learner.readCheckpointState());
        },
        async evaluate(index) {
            evaluator.reset(index);
            for (let step = 0; step < GO1_TASK.episodeSteps; step++)
                evaluator.step(learner, index, step);
            const { returns } = evaluator.read();
            const episodeReward = returns.reduce((a, b) => a + b, 0) / evalTask.worlds;
            return {
                episodeReward,
                rewardPerStep: episodeReward / horizon,
                losses: trainingLosses(learner.readMetrics()),
            };
        },
        async synchronize() {
            native.synchronize();
        },
        dispose() {
            recorder.dispose();
            evaluator.dispose();
            learner?.dispose();
            evalTask.dispose();
            env.dispose();
        },
    };
};
