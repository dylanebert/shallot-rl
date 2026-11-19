import { execFileSync } from "node:child_process";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { Evaluator } from "./evaluate";
import { Iteration } from "./iteration";
import type { Learner, LearnerFactory } from "./learner";
import { ppoLayout } from "./ppo";
import { LOSS_METRICS, trainingLosses } from "./ppo-metrics";
import { RolloutRecorder } from "./record";
import type { Task } from "./task";
import type { TrainingBackend, TrainingBackendOptions } from "./training-backend";

export async function createWebGPUTrainingBackend(
    { seed, schedule, shape }: Pick<TrainingBackendOptions, "seed" | "schedule" | "shape">,
    task: Task,
    learnerModule: string,
    createLearner?: LearnerFactory,
): Promise<TrainingBackend> {
    const samples = shape.trajectories * shape.steps;
    const rolloutSteps = samples / schedule.worlds;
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
    const description = {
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
        adapter: {
            vendor: adapter.info.vendor,
            device: adapter.info.device,
            architecture: adapter.info.architecture,
            description: adapter.info.description,
        },
        driver:
            os.platform() === "linux"
                ? execFileSync("nvidia-smi", ["--query-gpu=name,driver_version", "--format=csv"])
                      .toString()
                      .trim()
                : os.release(),
    };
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
    const lossRead = device.createBuffer({
        size: LOSS_METRICS.length * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const snapshotBytes = layout.checkpointEnd * 4;
    const read = device.createBuffer({
        size: snapshotBytes + 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    let learner: Learner = iteration.webgpu;
    return {
        description,
        recordHeader: recorder.header,
        async reset() {
            iteration.reset();
            if (createLearner) learner = await createLearner(shape, iteration.webgpu.parameters);
        },
        rollout() {
            for (let first = 0; first < rolloutSteps; first += shape.steps) {
                const e = device.createCommandEncoder();
                iteration.encodeRollout(e, first, first + shape.steps, (e) => recorder.encode(e));
                device.queue.submit([e.finish()]);
            }
        },
        learn: () => iteration.learn(learner),
        async losses() {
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
            const losses = trainingLosses(new Float32Array(lossRead.getMappedRange()));
            lossRead.unmap();
            return losses;
        },
        drain: () => recorder.drain(),
        resetEnvironment: (seed) => iteration.env.reset(seed),
        async checkpoint() {
            // Compact checkpoint: parameters, gradients, Adam moments, normalizer and
            // counters. No activation/rollout scratch leaves the device.
            const e = device.createCommandEncoder();
            e.copyBufferToBuffer(iteration.ppo.memory, 0, read, 0, snapshotBytes);
            e.copyBufferToBuffer(iteration.ppo.counters, 0, read, snapshotBytes, 12);
            device.queue.submit([e.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            try {
                return read.getMappedRange().slice(0);
            } finally {
                read.unmap();
            }
        },
        evaluate: (index) => evaluator.run(index),
        synchronize: () => device.queue.onSubmittedWorkDone(),
        dispose() {
            lossRead.destroy();
            read.destroy();
            recorder.dispose();
            evaluator.dispose();
            learner.dispose();
            iteration.dispose();
            device.destroy();
        },
    };
}
