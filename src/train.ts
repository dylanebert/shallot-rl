import { execFileSync } from "node:child_process";
import { closeSync, mkdirSync, openSync, writeSync } from "node:fs";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { assertFiniteEvaluation, assertFiniteTrainingState } from "./checkpoint";
import { Evaluator } from "./evaluate";
import { evaluationProgress } from "./evaluation-progress";
import { Iteration, iterationShape } from "./iteration";
import type { Learner, LearnerFactory } from "./learner";
import { ppoLayout } from "./ppo";
import { LOSS_METRICS, trainingLosses } from "./ppo-metrics";
import { headerBytes, RolloutRecorder } from "./record";
import { CARTPOLE, type Task } from "./task";
import { LEGACY_SCHEDULE, type TrainingSchedule } from "./training-schedule";

export async function train(
    seed: number,
    out: string,
    threshold?: number,
    task: Task = CARTPOLE,
    iterations = 90,
    learnerModule = "webgpu",
    schedule: TrainingSchedule = LEGACY_SCHEDULE,
) {
    const createLearner: LearnerFactory | undefined =
        learnerModule === "webgpu" ? undefined : (await import(learnerModule)).createLearner;
    if (learnerModule !== "webgpu" && typeof createLearner !== "function")
        throw new Error("Learner package must export createLearner");
    const shape = schedule.shape ?? iterationShape(task);
    const samples = shape.trajectories * shape.steps;
    const rolloutSteps = samples / schedule.worlds;
    const updatesPerEval = schedule.updatesPerReset * schedule.resetsPerEval;
    const start = performance.now();
    mkdirSync(out, { recursive: true });
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const layout = ppoLayout(shape);
    const size =
        4 *
        Math.max(
            layout.size,
            layout.terminal + shape.trajectories * task.observations,
            shape.epochs * samples * task.actions,
            shape.epochs * shape.trajectories,
            shape.trajectories * (shape.steps + 1) * (shape.valueObservations ?? 0),
        );
    const hostBatchBytes =
        learnerModule === "webgpu"
            ? 0
            : 4 *
              (layout.oldDistribution +
                  shape.trajectories * shape.steps * 2 * task.actions +
                  shape.epochs * shape.trajectories * shape.steps * task.actions +
                  shape.epochs * shape.trajectories);
    const device = await adapter.requestDevice({
        requiredLimits: {
            maxBufferSize: Math.max(size, hostBatchBytes),
            maxStorageBufferBindingSize: size,
        },
    });
    device.addEventListener("uncapturederror", (e) => {
        throw new Error(e.error.message);
    });
    console.log(
        JSON.stringify({
            host: os.hostname(),
            cpu: os.cpus()[0]?.model,
            os: `${os.type()} ${os.release()}`,
            bun: Bun.version,
            versions: Object.fromEntries(
                await Promise.all(
                    [
                        "@dylanebert/shallot",
                        "@dylanebert/shallot-gpu-physics",
                        "typegpu",
                        "webgpu",
                    ].map(async (name) => [
                        name,
                        (
                            await Bun.file(
                                new URL(`../node_modules/${name}/package.json`, import.meta.url),
                            ).json()
                        ).version,
                    ]),
                ),
            ),
            adapter: {
                vendor: adapter.info.vendor,
                device: adapter.info.device,
                architecture: adapter.info.architecture,
                description: adapter.info.description,
            },
            driver:
                os.platform() === "linux"
                    ? execFileSync("nvidia-smi", [
                          "--query-gpu=name,driver_version",
                          "--format=csv",
                      ])
                          .toString()
                          .trim()
                    : os.release(),
            seed,
            threshold,
            learner: learnerModule,
            configuration: {
                ...shape,
                numEnvs: schedule.worlds,
                numEvals: 1 + Math.ceil(iterations / updatesPerEval),
                numResetsPerEval: schedule.resetsPerEval,
                requestedSteps: schedule.requestedSteps,
                actualSteps: iterations * samples,
                iterationLimit: iterations,
                evalEnvs: 128,
                stochasticEvaluation: true,
            },
        }),
    );
    const iteration = new Iteration(device, seed, true, task, schedule.worlds, shape);
    const evaluator = new Evaluator(
        iteration.ppo,
        (seed ^ 0xa511e9b3) >>> 0,
        task,
        schedule.rewardHorizon,
    );
    const recorder = new RolloutRecorder(
        iteration.env,
        Math.min(schedule.worlds, 4),
        rolloutSteps,
        "ppo",
        seed,
    );
    const fd = openSync(`${out}/train.slrl`, "wx");
    writeSync(fd, headerBytes({ ...recorder.header, complete: false }));
    const metrics = openSync(`${out}/evaluations.jsonl`, "wx");
    const trainingMetrics = openSync(`${out}/metrics.jsonl`, "wx");
    const lossRead = device.createBuffer({
        size: LOSS_METRICS.length * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    let trainingWalltime = 0;
    let firstThreshold: unknown = null;
    let steps = 0;
    const snapshotBytes = layout.checkpointEnd * 4;
    const read = device.createBuffer({
        size: snapshotBytes + 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    async function saveCheckpoint() {
        // Compact checkpoint: parameters, gradients, Adam moments, normalizer and
        // counters. No activation/rollout scratch leaves the device.
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(iteration.ppo.memory, 0, read, 0, snapshotBytes);
        e.copyBufferToBuffer(iteration.ppo.counters, 0, read, snapshotBytes, 12);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const checkpoint = read.getMappedRange();
        try {
            assertFiniteTrainingState(new Float32Array(checkpoint), layout, task.observations);
            await Bun.write(`${out}/checkpoint-${steps}.bin`, new Uint8Array(checkpoint).slice());
        } finally {
            read.unmap();
        }
        await Bun.write(
            `${out}/checkpoint-${steps}.json`,
            JSON.stringify(
                {
                    format: "shallot-ppo-1",
                    seed,
                    shape,
                    episodeLength: task.episodeLength,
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
        writeSync(fd, await recorder.drain());
    }
    let finalEvaluationWall = 0;
    async function evaluate(index: number, reset?: () => void) {
        const trained = index !== 0;
        const { reward, wallSeconds, preparationSeconds } = await evaluationProgress({
            drain: trained ? drain : undefined,
            reset,
            checkpoint: trained ? saveCheckpoint : undefined,
            evaluate: async () => {
                const reward = await evaluator.run(index);
                assertFiniteEvaluation(reward);
                return reward;
            },
            synchronize: () => device.queue.onSubmittedWorkDone(),
            now: () => (performance.now() - start) / 1000,
        });
        finalEvaluationWall = wallSeconds;
        const evaluation = {
            index,
            steps,
            ...reward,
            wallSeconds,
            preparationSeconds,
            samplesPerSecond: steps / wallSeconds,
        };
        if (threshold !== undefined && reward.rewardPerStep >= threshold && firstThreshold === null)
            firstThreshold = evaluation;
        console.log(JSON.stringify({ evaluation }));
        writeSync(metrics, `${JSON.stringify(evaluation)}\n`);
        return reward;
    }
    let learner: Learner = iteration.webgpu;
    try {
        iteration.reset();
        if (createLearner) learner = await createLearner(shape, iteration.webgpu.parameters);
        await evaluate(0);
        for (let update = 1; update <= iterations; update++) {
            const iterationStart = performance.now();
            for (let first = 0; first < rolloutSteps; first += shape.steps) {
                const e = device.createCommandEncoder();
                iteration.encodeRollout(e, first, first + shape.steps, (e) => recorder.encode(e));
                device.queue.submit([e.finish()]);
            }
            await iteration.learn(learner);
            const seconds = (performance.now() - iterationStart) / 1000;
            trainingWalltime += seconds;
            steps += samples;
            let losses: Record<string, number>;
            let evaluation: Record<string, number> = {};
            const evaluating = update % updatesPerEval === 0 || update === iterations;
            // Reset after each Brax training epoch, keeping learner state.
            const reset =
                update % schedule.updatesPerReset === 0
                    ? () =>
                          iteration.env.reset(
                              (seed + Math.imul(update / schedule.updatesPerReset, 0x9e3779b9)) >>>
                                  0,
                          )
                    : undefined;
            if (evaluating) {
                const reward = await evaluate(Math.ceil(update / updatesPerEval), reset);
                losses = reward.losses;
                evaluation = {
                    "eval/episode_reward": reward.episodeReward,
                    "eval/episode_reward_per_step": reward.rewardPerStep,
                };
            } else {
                const e = device.createCommandEncoder();
                e.copyBufferToBuffer(
                    iteration.ppo.memory,
                    layout.metrics * 4,
                    lossRead,
                    0,
                    LOSS_METRICS.length * 4,
                );
                device.queue.submit([e.finish()]);
                await lossRead.mapAsync(GPUMapMode.READ);
                losses = trainingLosses(new Float32Array(lossRead.getMappedRange()));
                lossRead.unmap();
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
        writeSync(fd, headerBytes({ ...recorder.header, complete: true }), 0, 256, 0);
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
        lossRead.destroy();
        read.destroy();
        recorder.dispose();
        evaluator.dispose();
        learner.dispose();
        iteration.dispose();
        device.destroy();
    }
}
