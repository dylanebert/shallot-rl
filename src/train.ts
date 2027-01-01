import { closeSync, existsSync, mkdirSync, openSync, writeSync } from "node:fs";
import os from "node:os";
import { antTask } from "./ant-task";
import { berkeleyTask } from "./berkeley-task";
import { assertFiniteEvaluation, assertFiniteTrainingState } from "./checkpoint";
import { evaluationProgress } from "./evaluation-progress";
import type { ForwardReward } from "./forward-reward";
import { go1Task } from "./go1-task";
import { op3Task } from "./op3-task";
import { PPO_DEFAULTS, ppoLayout } from "./ppo";
import { raceFacing } from "./race-reward";
import { headerBytes } from "./record";
import { BERKELEY, CARTPOLE, GO1, HUMANOID, OP3, type Task } from "./task";
import type { TrainingBackendFactory } from "./training-backend";
import {
    antSchedule,
    BERKELEY_SCHEDULE,
    forwardSchedule,
    GO1_SCHEDULE,
    LEGACY_SCHEDULE,
    op3Schedule,
    raceTrainingSchedule,
    type TrainingSchedule,
} from "./training-schedule";

function curriculumForTask(taskName: string, scale?: number) {
    switch (taskName) {
        case "go1":
            return go1Task().raceCurriculum;
        case "op3":
            return op3Task(scale).raceCurriculum;
        case "berkeley-humanoid":
            return berkeleyTask().raceCurriculum;
        default:
            throw new Error(`Race reward is not available for ${taskName}`);
    }
}

export async function train(
    seed: number,
    out: string,
    threshold: number | undefined,
    task: Task,
    iterations: number,
    schedule: TrainingSchedule,
    factory: {
        taskName: string;
        create: TrainingBackendFactory;
        scale?: number;
        forwardReward?: ForwardReward;
        checkpointEvery?: number;
        snapshotEvery?: number;
        wallCap?: number;
    },
) {
    const { checkpointEvery, snapshotEvery, wallCap } = factory;
    const race = factory.forwardReward?.race;
    let target = race?.target;
    const curriculum =
        target === undefined ? undefined : curriculumForTask(factory.taskName, factory.scale);
    let raisedTarget = false;
    const recentSpeeds: number[] = [];
    let previousBestSpeed = -Infinity;
    let stopReason: "plateau" | "wall-cap" | "iteration-limit" = "iteration-limit";
    const shape = schedule.shape ?? {
        ...PPO_DEFAULTS,
        observations: task.observations,
        actions: task.actions,
        ...(task.valueObservation ? { valueObservations: task.valueObservation.size } : {}),
    };
    const samples = shape.trajectories * shape.steps;
    const updatesPerEval = schedule.updatesPerReset * schedule.resetsPerEval;
    const start = performance.now();
    const elapsed = () => (performance.now() - start) / 1000;
    const capped = () => wallCap !== undefined && elapsed() >= wallCap;
    // Before the backend, which takes the GPU.
    for (const name of ["train.slrl", "evaluations.jsonl", "metrics.jsonl"])
        if (existsSync(`${out}/${name}`)) throw new Error(`${out} already holds a run`);
    mkdirSync(out, { recursive: true });
    const backend = await factory.create({
        seed,
        schedule,
        shape,
        task: factory.taskName,
        scale: factory.scale,
        ...(factory.forwardReward === undefined ? {} : { forwardReward: factory.forwardReward }),
    });
    const files: number[] = [];
    function create(name: string) {
        const file = openSync(`${out}/${name}`, "wx");
        files.push(file);
        return file;
    }
    try {
        if (target !== undefined && !backend.setRaceTarget)
            throw new Error("Backend does not support race reward");
        const header = {
            ...backend.recordHeader,
            ...(factory.scale !== undefined && factory.scale !== 1 ? { scale: factory.scale } : {}),
        };
        const layout = ppoLayout(shape);
        const evalLimit =
            checkpointEvery === undefined
                ? 1 + Math.ceil(iterations / updatesPerEval)
                : 2 + Math.floor(((iterations - 1) * samples) / Math.max(samples, checkpointEvery));
        console.log(
            JSON.stringify({
                host: os.hostname(),
                cpu: os.cpus()[0]?.model,
                os: `${os.type()} ${os.release()}`,
                bun: Bun.version,
                ...backend.description,
                seed,
                threshold,
                configuration: {
                    ...shape,
                    numEnvs: schedule.worlds,
                    ...(wallCap === undefined
                        ? { numEvals: evalLimit, actualSteps: iterations * samples }
                        : { evaluationLimit: evalLimit, stepLimit: iterations * samples, wallCap }),
                    checkpointEvery,
                    numResetsPerEval: schedule.resetsPerEval,
                    requestedSteps: schedule.requestedSteps,
                    iterationLimit: iterations,
                    evalEnvs: 128,
                    stochasticEvaluation: true,
                },
            }),
        );
        const fd = create("train.slrl");
        writeSync(fd, headerBytes({ ...header, complete: false }));
        const metrics = create("evaluations.jsonl");
        const trainingMetrics = create("metrics.jsonl");
        let trainingWalltime = 0;
        let firstThreshold: unknown = null;
        let steps = 0;
        const snapshotBytes = layout.checkpointEnd * 4;
        async function saveCheckpoint() {
            const checkpoint = await backend.checkpoint();
            if (checkpoint.byteLength !== snapshotBytes + 16)
                throw new Error("Invalid checkpoint size");
            assertFiniteTrainingState(new Float32Array(checkpoint), layout, task.observations);
            await Bun.write(`${out}/checkpoint-${steps}.bin`, checkpoint);
            await Bun.write(
                `${out}/checkpoint-${steps}.json`,
                JSON.stringify(
                    {
                        format: "shallot-ppo-1",
                        seed,
                        shape,
                        episodeLength: task.episodeLength,
                        scale: factory.scale,
                        forwardReward:
                            !race || target === undefined
                                ? factory.forwardReward
                                : {
                                      ...factory.forwardReward,
                                      race: { ...race, target },
                                  },
                        layout,
                        bytes: snapshotBytes,
                        countersOffset: snapshotBytes,
                    },
                    null,
                    2,
                ),
            );
        }
        async function drain() {
            writeSync(fd, await backend.drain());
        }
        let zeroActionEpisodeReward = NaN;
        let zeroActionForwardSpeed: number | undefined;
        async function measureBaseline() {
            const baseline = await backend.evaluateZeroAction();
            zeroActionEpisodeReward =
                typeof baseline === "number" ? baseline : baseline.episodeReward;
            zeroActionForwardSpeed =
                typeof baseline === "number" ? undefined : baseline.forwardSpeed;
            if (!Number.isFinite(zeroActionEpisodeReward))
                throw new Error("Non-finite zero-action episode reward");
            if (target !== undefined && !Number.isFinite(zeroActionForwardSpeed))
                throw new Error("Race requires finite zero-action forward speed");
        }
        let finalEvaluationWall = 0;
        let evaluationIndex = 0;
        let evaluatedSteps = 0;
        async function evaluate(index: number, reset?: () => void) {
            const trained = index !== 0;
            const { reward, wallSeconds, preparationSeconds } = await evaluationProgress({
                drain: trained ? drain : undefined,
                reset,
                checkpoint: trained ? saveCheckpoint : undefined,
                evaluate: async () => {
                    const reward = await backend.evaluate(index);
                    assertFiniteEvaluation(reward);
                    if (target !== undefined && !Number.isFinite(reward.forwardSpeed))
                        throw new Error("Race requires finite evaluated forward speed");
                    return reward;
                },
                synchronize: () => backend.synchronize(),
                now: elapsed,
            });
            finalEvaluationWall = wallSeconds;
            evaluatedSteps = steps;
            const evaluation = {
                index,
                steps,
                ...reward,
                zeroActionEpisodeReward,
                zeroActionForwardSpeed,
                target,
                wallSeconds,
                preparationSeconds,
                samplesPerSecond: steps / wallSeconds,
            };
            if (
                threshold !== undefined &&
                reward.rewardPerStep >= threshold &&
                firstThreshold === null
            )
                firstThreshold = evaluation;
            if (reward.episodeReward < zeroActionEpisodeReward)
                console.warn(
                    `Warning: evaluation ${index} at ${steps} steps returned ${reward.episodeReward}, below zero-action return ${zeroActionEpisodeReward}`,
                );
            console.log(JSON.stringify({ evaluation }));
            writeSync(metrics, `${JSON.stringify(evaluation)}\n`);
            return reward;
        }
        async function advanceTarget(speed: number | undefined) {
            if (speed === undefined || target === undefined || !curriculum) return;
            if (wallCap !== undefined) {
                recentSpeeds.push(speed);
                if (recentSpeeds.length > 3)
                    previousBestSpeed = Math.max(previousBestSpeed, recentSpeeds.shift()!);
                if (raisedTarget && Math.max(...recentSpeeds) < 1.02 * previousBestSpeed) {
                    stopReason = "plateau";
                    return;
                }
            }
            if (speed >= target - curriculum.step && target < curriculum.cap) {
                target = Math.min(curriculum.cap, target + curriculum.step);
                raisedTarget = true;
                await backend.setRaceTarget!(target);
                await measureBaseline();
            }
        }
        await backend.reset();
        await measureBaseline();
        const initial = await evaluate(0);
        if (!capped()) await advanceTarget(initial.forwardSpeed);
        if (capped()) stopReason = "wall-cap";
        for (let update = 1; update <= iterations && stopReason === "iteration-limit"; update++) {
            const iterationStart = performance.now();
            const rollout = backend.rollout();
            if (rollout) await rollout;
            await backend.learn();
            const seconds = (performance.now() - iterationStart) / 1000;
            trainingWalltime += seconds;
            steps += samples;
            let losses: Record<string, number>;
            let evaluation: Record<string, number> = {};
            const evaluating =
                update === iterations ||
                capped() ||
                (checkpointEvery === undefined
                    ? update % updatesPerEval === 0
                    : Math.floor(steps / checkpointEvery) >
                      Math.floor((steps - samples) / checkpointEvery));
            // Reset after each Brax training epoch, keeping learner state.
            const reset =
                update % schedule.updatesPerReset === 0
                    ? () =>
                          backend.resetEnvironment(
                              (seed + Math.imul(update / schedule.updatesPerReset, 0x9e3779b9)) >>>
                                  0,
                          )
                    : undefined;
            if (evaluating) {
                const reward = await evaluate(++evaluationIndex, reset);
                losses = reward.losses;
                evaluation = {
                    "eval/episode_reward": reward.episodeReward,
                    "eval/episode_reward_per_step": reward.rewardPerStep,
                    "eval/zero_action_episode_reward": zeroActionEpisodeReward,
                    "eval/mean_episode_length": reward.meanEpisodeLength,
                    "eval/fall_share": reward.fallShare,
                    "eval/lateral_bound_share": reward.lateralBoundShare,
                    "eval/time_limit_share": reward.timeLimitShare,
                };
                if (reward.forwardSpeed !== undefined)
                    evaluation["eval/forward_speed"] = reward.forwardSpeed;
                if (zeroActionForwardSpeed !== undefined)
                    evaluation["eval/zero_action_forward_speed"] = zeroActionForwardSpeed;
                if (target !== undefined) evaluation["eval/target"] = target;
                if (!capped()) await advanceTarget(reward.forwardSpeed);
            } else {
                losses = await backend.losses();
            }
            const record = {
                iteration: update,
                steps,
                ...losses,
                "training/sps": samples / seconds,
                "training/walltime": trainingWalltime,
                ...evaluation,
            };
            const line = JSON.stringify(record);
            console.log(line);
            writeSync(trainingMetrics, `${line}\n`);
            if (!evaluating) {
                await drain();
                reset?.();
                if (
                    snapshotEvery !== undefined &&
                    Math.floor(steps / snapshotEvery) >
                        Math.floor((steps - samples) / snapshotEvery)
                )
                    await saveCheckpoint();
            }
            if (capped()) stopReason = "wall-cap";
        }
        // The cap can also expire while collecting losses or draining the last rollout.
        if (stopReason === "wall-cap" && evaluatedSteps < steps) await evaluate(++evaluationIndex);
        writeSync(fd, headerBytes({ ...header, complete: true }), 0, 256, 0);
        console.log(
            JSON.stringify({
                firstThreshold,
                endSteps: steps,
                ...(wallCap === undefined ? {} : { stopReason }),
                wallSeconds: wallCap === undefined ? finalEvaluationWall : elapsed(),
            }),
        );
    } finally {
        for (const file of files) closeSync(file);
        backend.dispose();
    }
}

export async function trainCommand(args: string[], createBackend: TrainingBackendFactory) {
    const [target, ...flags] = args;
    if (
        target !== "cartpole" &&
        target !== "humanoid" &&
        target !== "go1" &&
        target !== "op3" &&
        target !== "ant" &&
        target !== "berkeley-humanoid"
    )
        throw new Error(
            "Expected a training task: cartpole, humanoid, go1, op3, ant or berkeley-humanoid",
        );
    const options = new Map<string, string>();
    const supportsScale = target === "ant" || target === "op3";
    const supportsForward = target === "go1" || target === "op3" || target === "berkeley-humanoid";
    for (let i = 0; i < flags.length; i++) {
        const name = flags[i];
        if (name === "--plateau" && supportsForward) {
            options.set(name, "true");
            continue;
        }
        const value = flags[++i];
        if (
            name !== "--seed" &&
            name !== "--out" &&
            name !== "--threshold" &&
            name !== "--iterations" &&
            name !== "--checkpoint-every" &&
            name !== "--snapshot-every" &&
            !(name === "--scale" && supportsScale) &&
            !(
                supportsForward &&
                (name === "--reward" || name === "--lateral-bound" || name === "--wall-cap")
            )
        )
            throw new Error(`Unknown training option: ${name}`);
        if (!value || value.startsWith("--")) throw new Error(`Missing ${name} value`);
        if (!options.has(name)) options.set(name, value);
    }
    function flag(name: string, fallback: string): string {
        return options.get(`--${name}`) ?? fallback;
    }
    function integer(name: string, fallback: number): number {
        const value = Number(flag(name, String(fallback)));
        if (!Number.isSafeInteger(value) || value < (name === "seed" ? 0 : 1))
            throw new Error(`Invalid --${name}`);
        return value;
    }
    const seed = integer("seed", 0);
    if (seed > 0xffffffff) throw new Error("Seed must fit u32");
    const threshold = Number(flag("threshold", "NaN"));
    if (
        options.has("--threshold") &&
        (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)
    )
        throw new Error("Threshold must be between zero and one");
    const reward = options.get("--reward");
    const bound = options.get("--lateral-bound");
    if (reward !== undefined && reward !== "forward" && reward !== "race")
        throw new Error("Expected --reward forward or race");
    const plateau = options.has("--plateau");
    const wallCap = options.has("--wall-cap") ? Number(options.get("--wall-cap")) : undefined;
    if (
        plateau
            ? reward !== "race" ||
              wallCap === undefined ||
              !Number.isFinite(wallCap) ||
              wallCap <= 0
            : wallCap !== undefined
    )
        throw new Error("Use --plateau with --reward race and a positive --wall-cap in seconds");
    const lateralBound = bound === undefined ? undefined : Number(bound);
    if (
        lateralBound !== undefined &&
        (reward === undefined || !Number.isFinite(lateralBound) || lateralBound < 0)
    )
        throw new Error(
            "--lateral-bound requires --reward forward or race and a nonnegative distance",
        );
    const scale = supportsScale ? Number(flag("scale", "1")) : undefined;
    const start = reward === "race" ? curriculumForTask(target, scale).start : undefined;
    const forwardReward =
        start !== undefined
            ? {
                  lateralBound,
                  race: { target: start, start, facing: raceFacing },
              }
            : reward === "forward"
              ? { lateralBound }
              : undefined;
    const ant = antTask(target === "ant" ? scale : undefined);
    const op3EpisodeLength = target === "op3" ? op3Task(scale).episodeSteps : OP3.episodeLength;
    const schedule =
        target === "berkeley-humanoid"
            ? BERKELEY_SCHEDULE
            : target === "ant"
              ? antSchedule(scale, ant.episodeSteps)
              : target === "op3"
                ? op3Schedule(scale, op3EpisodeLength)
                : target === "go1"
                  ? GO1_SCHEDULE
                  : LEGACY_SCHEDULE;
    const shape = "shape" in schedule ? schedule.shape : PPO_DEFAULTS;
    // Keep step counters and checkpoint names exact, with room for evaluation-limit offsets.
    const iterationLimit = plateau
        ? Math.floor((Number.MAX_SAFE_INTEGER - 2) / (shape.trajectories * shape.steps))
        : schedule.iterations;
    const iterations = integer("iterations", iterationLimit);
    const checkpointEvery = options.has("--checkpoint-every")
        ? integer("checkpoint-every", 0)
        : undefined;
    const snapshotEvery = options.has("--snapshot-every")
        ? integer("snapshot-every", 0)
        : undefined;
    if (iterations > iterationLimit)
        throw new Error(`Iterations must be at most ${iterationLimit}`);
    const task =
        target === "berkeley-humanoid"
            ? BERKELEY
            : target === "ant"
              ? {
                    observations: ant.observations,
                    actions: ant.actions,
                    episodeLength: ant.episodeSteps,
                }
              : target === "op3"
                ? { ...OP3, episodeLength: op3EpisodeLength }
                : target === "go1"
                  ? GO1
                  : target === "humanoid"
                    ? HUMANOID
                    : CARTPOLE;
    await train(
        seed,
        flag("out", `${target}-${seed}-${Date.now()}`),
        Number.isNaN(threshold) ? undefined : threshold,
        task,
        iterations,
        reward === "forward" && "shape" in schedule
            ? forwardSchedule(schedule, scale)
            : reward === "race" && "shape" in schedule
              ? raceTrainingSchedule(schedule, scale)
              : schedule,
        {
            taskName: target,
            create: createBackend,
            scale,
            forwardReward,
            checkpointEvery,
            snapshotEvery,
            wallCap,
        },
    );
}

export type {
    TrainingBackend,
    TrainingBackendFactory,
    TrainingBackendOptions,
} from "./training-backend";
