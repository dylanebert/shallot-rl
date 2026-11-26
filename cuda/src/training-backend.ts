import { readFileSync } from "node:fs";
import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics/rows";
import {
    BERKELEY_RESULT,
    BERKELEY_TASK,
    type ForwardReward,
    frameBytes,
    GO1_TASK,
    recordHeaderFromCounts,
    type TrainingBackendFactory,
    trainingLosses,
} from "@dylanebert/shallot-rl/tasks";
import pkg from "../package.json";
import { CudaAntTask } from "./ant-task";
import { CudaBerkeleyTask } from "./berkeley-task";
import { CudaCartpoleTask } from "./cartpole-task";
import { CudaGo1Task } from "./go1-task";
import { CudaHumanoidTask } from "./humanoid-task";
import { CUDALearner } from "./learner";
import { native, type RaceEvaluation } from "./native";
import { CudaOp3Task } from "./op3-task";
import { encodeCheckpoint, initialTrainingState } from "./training-state";

type CudaTask =
    | CudaGo1Task
    | CudaCartpoleTask
    | CudaHumanoidTask
    | CudaBerkeleyTask
    | CudaOp3Task
    | CudaAntTask;
const requiresCritic = (env: CudaTask): env is CudaGo1Task | CudaBerkeleyTask =>
    env instanceof CudaGo1Task || env instanceof CudaBerkeleyTask;

export function createRecorder(
    task: CudaTask,
    steps: number,
    seed: number,
    captureWorlds = Math.min(task.worlds, 4),
) {
    const { worlds, resultLayout: R } = task;
    const header = recordHeaderFromCounts({
        resultBytes: R.stride * 4,
        bodies: task.bodyCount,
        actions: task.actionWidth,
        numEnvs: worlds,
        worlds: captureWorlds,
        policy: "ppo",
        seed,
    });
    const bodies = header.worlds * task.bodyCount * header.bodyStride;
    const actions = header.worlds * task.actionWidth;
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

function raceEvaluation(task: CudaTask, forward?: ForwardReward) {
    if (!forward?.race) return;
    if (
        !(
            task instanceof CudaGo1Task ||
            task instanceof CudaOp3Task ||
            task instanceof CudaBerkeleyTask
        )
    )
        throw new Error("CUDA race evaluation requires a locomotion task with a course");
    const go1 = task instanceof CudaGo1Task ? go1Model() : undefined;
    const root = go1 ? go1.findIndex((body) => body.parent < 0) : 0;
    const center =
        go1?.[root].center ??
        (task instanceof CudaOp3Task ? task.params.centers[0] : BERKELEY_TASK.centers[0]);
    const dt =
        task instanceof CudaGo1Task
            ? GO1_TASK.controlDt
            : task instanceof CudaOp3Task
              ? task.params.dt
              : BERKELEY_TASK.dt;
    const heading = forward.heading ?? 0;
    const args: RaceEvaluation = [
        task.physics.devicePointers().bodies + BigInt((root + 1) * BODY_LAYOUT.stride * 4),
        task.bodyCount * BODY_LAYOUT.stride,
        center[0],
        center[1],
        center[2],
        Math.cos(heading),
        Math.sin(heading),
    ];
    return { args, dt };
}

export function createEvaluator(
    task: CudaTask,
    seed: number,
    deterministic = false,
    forward?: ForwardReward,
) {
    const { worlds, actionWidth: width, resultLayout: R } = task;
    const { actions, results } = task.devicePointers();
    const stride = 3 * width + 1;
    const output = native.deviceBuffer(worlds * stride);
    const race = raceEvaluation(task, forward);
    const stateWords = (race ? 8 : 3) * worlds;
    const state = native.deviceBuffer(stateWords);
    const read = () => {
        const data = native.deviceBuffer(stateWords, state);
        return {
            returns: data.subarray(0, worlds),
            lengths: new Uint32Array(data.buffer, data.byteOffset + worlds * 4, worlds),
            endReasons: new Uint32Array(data.buffer, data.byteOffset + 2 * worlds * 4, worlds),
            distances: race
                ? new Float64Array(data.buffer, data.byteOffset + 6 * worlds * 4, worlds)
                : undefined,
        };
    };
    return {
        reset(index: number) {
            task.reset((seed + Math.imul(index, 0x9e3779b9)) >>> 0);
            if (race) native.evaluationStart(worlds, state, ...race.args);
        },
        step(
            learner: CUDALearner | undefined,
            index: number,
            step: number,
            inspect?: () => void,
            testDraws?: bigint,
        ) {
            learner?.act(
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
                    deterministic,
                    evaluation: true,
                    seed,
                    counter: 0,
                    step: index * task.episodeSteps + step,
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
                    ...(race?.args ?? []),
                );
                inspect?.();
            });
        },
        read,
        score(horizon?: number) {
            const { returns, lengths, endReasons, distances } = read();
            const elapsedSteps = lengths.reduce((sum, length) => sum + length, 0);
            const episodeReward = returns.reduce((sum, value) => sum + value, 0) / worlds;
            const rewardPerStep = horizon
                ? episodeReward / horizon
                : returns.reduce((sum, value, i) => sum + value / Math.max(lengths[i], 1), 0) /
                  worlds;
            const share = (reason: number) =>
                endReasons.reduce((count, end) => count + Number(end === reason), 0) / worlds;
            return {
                episodeReward,
                rewardPerStep,
                meanEpisodeLength: elapsedSteps / worlds,
                ...(race && distances
                    ? {
                          forwardSpeed:
                              distances.reduce((sum, distance) => sum + distance, 0) /
                              (worlds * task.episodeSteps * race.dt),
                      }
                    : {}),
                fallShare: share(1),
                lateralBoundShare: share(2),
                timeLimitShare: share(3),
            };
        },
        dispose() {
            native.deviceBuffer(0, state);
            native.deviceBuffer(0, output);
        },
    };
}

export const createTrainingBackend: TrainingBackendFactory = ({
    task,
    seed,
    shape,
    schedule,
    scale,
    forwardReward,
}) => {
    if (
        task !== "go1" &&
        task !== "cartpole" &&
        task !== "humanoid" &&
        task !== "berkeley-humanoid" &&
        task !== "op3" &&
        task !== "ant"
    )
        throw new Error(`Unsupported CUDA training task: ${task}`);
    if (
        task === "berkeley-humanoid" &&
        (shape.observations !== BERKELEY_RESULT.observations ||
            shape.valueObservations !== BERKELEY_RESULT.valueObservations ||
            shape.actions !== 12)
    )
        throw new Error("Berkeley rollout requires its separate actor and critic shapes");
    const { worlds, rewardHorizon: horizon } = schedule;
    const { steps, trajectories } = shape;
    const chunks = trajectories / worlds;
    if (!Number.isInteger(chunks) || chunks < 1)
        throw new Error("CUDA rollout trajectories must be divisible by worlds");
    if ((task === "go1" || task === "berkeley-humanoid") && (chunks !== 1 || !horizon))
        throw new Error(`${task} requires one rollout chunk and a reward horizon`);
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
        scale,
        ...device,
        driver,
        cudaDriverApi,
        packageVersion: pkg.version,
        shallotRl: pkg.devDependencies["@dylanebert/shallot-rl"].split("#")[1],
        shallotGpuPhysics: pkg.dependencies["@dylanebert/shallot-gpu-physics"].split("#")[1],
    };
    const Environment = {
        go1: CudaGo1Task,
        op3: CudaOp3Task,
        ant: CudaAntTask,
        cartpole: CudaCartpoleTask,
        humanoid: CudaHumanoidTask,
        "berkeley-humanoid": CudaBerkeleyTask,
    }[task];
    const environment = (count: number, distinctEndReasons = false) =>
        task === "op3"
            ? new CudaOp3Task(count, scale, forwardReward, distinctEndReasons)
            : task === "go1"
              ? new CudaGo1Task(count, 0, forwardReward, distinctEndReasons)
              : task === "berkeley-humanoid"
                ? new CudaBerkeleyTask(count, forwardReward, distinctEndReasons)
                : task === "ant"
                  ? new CudaAntTask(count, scale)
                  : new Environment(count);
    const env = environment(worlds);
    const evalTask = environment(128, true);
    const evaluator = createEvaluator(evalTask, (seed ^ 0xa511e9b3) >>> 0, false, forwardReward);
    const recorder = createRecorder(env, steps * chunks, seed);
    const R = env.resultLayout;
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
            if (requiresCritic(env)) shard = learner.criticShard(worlds, 0);
            draw.counter = 0;
            recorder.reset();
            env.reset(seed);
        },
        rollout() {
            for (let step = 0; step < steps * chunks; step++) {
                const args = { ...fields, step, counter: draw.counter };
                if (requiresCritic(env)) env.captureValueInto(step, steps, shard);
                learner.rolloutBefore(args);
                if (requiresCritic(env) || env instanceof CudaOp3Task || env instanceof CudaAntTask)
                    env.step(recorder.capture);
                else {
                    env.step();
                    recorder.capture();
                }
                learner.rolloutAfter(args);
            }
            if (requiresCritic(env)) env.captureValueInto(steps, steps, shard);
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
        setRaceTarget(target) {
            if (!forwardReward?.race || !("setRaceTarget" in env) || !("setRaceTarget" in evalTask))
                throw new Error("CUDA backend has no race target");
            env.setRaceTarget(target);
            evalTask.setRaceTarget(target);
        },
        async evaluateZeroAction() {
            evaluator.reset(0);
            evalTask.setActions(new Float32Array(evalTask.worlds * evalTask.actionWidth));
            for (let step = 0; step < evalTask.episodeSteps; step++)
                evaluator.step(undefined, 0, step);
            const { episodeReward, forwardSpeed } = evaluator.score(horizon);
            return forwardSpeed === undefined ? episodeReward : { episodeReward, forwardSpeed };
        },
        async evaluate(index) {
            evaluator.reset(index);
            for (let step = 0; step < evalTask.episodeSteps; step++)
                evaluator.step(learner, index, step);
            return {
                ...evaluator.score(horizon),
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
