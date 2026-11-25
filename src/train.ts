import { closeSync, mkdirSync, openSync, writeSync } from "node:fs";
import os from "node:os";
import { antTask } from "./ant-task";
import { assertFiniteEvaluation, assertFiniteTrainingState } from "./checkpoint";
import { evaluationProgress } from "./evaluation-progress";
import type { ForwardReward } from "./forward-reward";
import { op3Task } from "./op3-task";
import { PPO_DEFAULTS, ppoLayout } from "./ppo";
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
    type TrainingSchedule,
} from "./training-schedule";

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
    },
) {
    const { checkpointEvery } = factory;
    const shape = schedule.shape ?? {
        ...PPO_DEFAULTS,
        observations: task.observations,
        actions: task.actions,
        ...(task.valueObservation ? { valueObservations: task.valueObservation.size } : {}),
    };
    const samples = shape.trajectories * shape.steps;
    const updatesPerEval = schedule.updatesPerReset * schedule.resetsPerEval;
    const start = performance.now();
    mkdirSync(out, { recursive: true });
    const backend = await factory.create({
        seed,
        schedule,
        shape,
        task: factory.taskName,
        scale: factory.scale,
        ...(factory.forwardReward === undefined ? {} : { forwardReward: factory.forwardReward }),
    });
    const header = {
        ...backend.recordHeader,
        ...(factory.scale !== undefined && factory.scale !== 1 ? { scale: factory.scale } : {}),
    };
    const layout = ppoLayout(shape);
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
                numEvals:
                    checkpointEvery === undefined
                        ? 1 + Math.ceil(iterations / updatesPerEval)
                        : 2 +
                          Math.floor(
                              ((iterations - 1) * samples) / Math.max(samples, checkpointEvery),
                          ),
                checkpointEvery,
                numResetsPerEval: schedule.resetsPerEval,
                requestedSteps: schedule.requestedSteps,
                actualSteps: iterations * samples,
                iterationLimit: iterations,
                evalEnvs: 128,
                stochasticEvaluation: true,
            },
        }),
    );
    const fd = openSync(`${out}/train.slrl`, "wx");
    writeSync(fd, headerBytes({ ...header, complete: false }));
    const metrics = openSync(`${out}/evaluations.jsonl`, "wx");
    const trainingMetrics = openSync(`${out}/metrics.jsonl`, "wx");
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
                    forwardReward: factory.forwardReward,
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
    let zeroActionEpisodeReward: number;
    let finalEvaluationWall = 0;
    let evaluationIndex = 0;
    async function evaluate(index: number, reset?: () => void) {
        const trained = index !== 0;
        const { reward, wallSeconds, preparationSeconds } = await evaluationProgress({
            drain: trained ? drain : undefined,
            reset,
            checkpoint: trained ? saveCheckpoint : undefined,
            evaluate: async () => {
                const reward = await backend.evaluate(index);
                assertFiniteEvaluation(reward);
                return reward;
            },
            synchronize: () => backend.synchronize(),
            now: () => (performance.now() - start) / 1000,
        });
        finalEvaluationWall = wallSeconds;
        const evaluation = {
            index,
            steps,
            ...reward,
            zeroActionEpisodeReward,
            wallSeconds,
            preparationSeconds,
            samplesPerSecond: steps / wallSeconds,
        };
        if (threshold !== undefined && reward.rewardPerStep >= threshold && firstThreshold === null)
            firstThreshold = evaluation;
        if (reward.episodeReward < zeroActionEpisodeReward)
            console.warn(
                `Warning: evaluation ${index} at ${steps} steps returned ${reward.episodeReward}, below zero-action return ${zeroActionEpisodeReward}`,
            );
        console.log(JSON.stringify({ evaluation }));
        writeSync(metrics, `${JSON.stringify(evaluation)}\n`);
        return reward;
    }
    try {
        await backend.reset();
        zeroActionEpisodeReward = await backend.evaluateZeroAction();
        if (!Number.isFinite(zeroActionEpisodeReward))
            throw new Error("Non-finite zero-action episode reward");
        await evaluate(0);
        for (let update = 1; update <= iterations; update++) {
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
            }
        }
        writeSync(fd, headerBytes({ ...header, complete: true }), 0, 256, 0);
        console.log(
            JSON.stringify({
                firstThreshold,
                endSteps: steps,
                wallSeconds: finalEvaluationWall,
            }),
        );
    } finally {
        closeSync(fd);
        closeSync(metrics);
        closeSync(trainingMetrics);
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
    for (let i = 0; i < flags.length; i += 2) {
        const [name, value] = [flags[i], flags[i + 1]];
        if (
            name !== "--seed" &&
            name !== "--out" &&
            name !== "--threshold" &&
            name !== "--iterations" &&
            name !== "--checkpoint-every" &&
            !(name === "--scale" && supportsScale) &&
            !(supportsForward && (name === "--reward" || name === "--lateral-bound"))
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
    if (reward !== undefined && reward !== "forward") throw new Error("Expected --reward forward");
    const lateralBound = bound === undefined ? undefined : Number(bound);
    if (
        lateralBound !== undefined &&
        (reward !== "forward" || !Number.isFinite(lateralBound) || lateralBound < 0)
    )
        throw new Error("--lateral-bound requires --reward forward and a nonnegative distance");
    const forwardReward = reward === "forward" ? { lateralBound } : undefined;
    const scale = supportsScale ? Number(flag("scale", "1")) : undefined;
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
    const iterations = integer("iterations", schedule.iterations);
    const checkpointEvery = options.has("--checkpoint-every")
        ? integer("checkpoint-every", 0)
        : undefined;
    if (iterations > schedule.iterations)
        throw new Error(`Iterations must be at most ${schedule.iterations}`);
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
        forwardReward && "shape" in schedule ? forwardSchedule(schedule, scale) : schedule,
        { taskName: target, create: createBackend, scale, forwardReward, checkpointEvery },
    );
}

export type {
    TrainingBackend,
    TrainingBackendFactory,
    TrainingBackendOptions,
} from "./training-backend";
