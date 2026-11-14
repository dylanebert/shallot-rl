// Diagnostic copy of src/train.ts with a warm start from an exported Brax checkpoint.
import { execFileSync } from "node:child_process";
import { closeSync, mkdirSync, openSync, writeSync } from "node:fs";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { assertFiniteTrainingState } from "../../src/checkpoint";
import { Evaluator } from "../../src/evaluate";
import { ITERATION_SHAPE, Iteration } from "../../src/iteration";
import { ppoLayout } from "../../src/ppo";
import { LOSS_METRICS, trainingLosses } from "../../src/ppo-metrics";
import { headerBytes, RolloutRecorder } from "../../src/record";
import { CARTPOLE, type Task } from "../../src/task";

export async function trainWarm(
    warm: string,
    seed: number,
    out: string,
    threshold?: number,
    task: Task = CARTPOLE,
    iterations = 90,
) {
    const shape = { ...ITERATION_SHAPE, observations: task.observations, actions: task.actions };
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
            layout.terminal + 32768 * task.observations,
            16 * 983040 * task.actions,
            16 * 32768,
        );
    const device = await adapter.requestDevice({
        requiredLimits: { maxBufferSize: size, maxStorageBufferBindingSize: size },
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
            configuration: {
                ...shape,
                numEnvs: 2048,
                numEvals: 1 + Math.ceil(iterations / 10),
                numResetsPerEval: 10,
                requestedSteps: 60000000,
                actualSteps: iterations * 983040,
                iterationLimit: iterations,
                evalEnvs: 128,
                stochasticEvaluation: true,
            },
        }),
    );
    const iteration = new Iteration(device, seed, true, task);
    const evaluator = new Evaluator(iteration.ppo, (seed ^ 0xa511e9b3) >>> 0, task);
    const recorder = new RolloutRecorder(iteration.env, 4, 480, "ppo", seed);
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
    const snapshotBytes = (layout.deviation + task.observations) * 4;
    const read = device.createBuffer({
        size: snapshotBytes + 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    async function evaluate(index: number) {
        const reward = await evaluator.run(index);
        // Compact checkpoint: parameters, gradients, Adam moments, normalizer and
        // counters. No activation/rollout scratch leaves the device.
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(iteration.ppo.memory, 0, read, 0, snapshotBytes);
        e.copyBufferToBuffer(iteration.ppo.counters, 0, read, snapshotBytes, 12);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const checkpoint = read.getMappedRange();
        try {
            await Bun.write(`${out}/checkpoint-${steps}.bin`, new Uint8Array(checkpoint).slice());
            assertFiniteTrainingState(
                new Float32Array(checkpoint),
                layout,
                task.observations,
                reward,
            );
        } finally {
            read.unmap();
        }
        const wallSeconds = (performance.now() - start) / 1000;
        const evaluation = {
            index,
            steps,
            ...reward,
            wallSeconds,
            samplesPerSecond: steps / wallSeconds,
        };
        if (threshold !== undefined && reward.rewardPerStep >= threshold && firstThreshold === null)
            firstThreshold = evaluation;
        console.log(JSON.stringify({ evaluation }));
        writeSync(metrics, `${JSON.stringify(evaluation)}\n`);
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
                    evaluation,
                },
                null,
                2,
            ),
        );
        return reward;
    }
    try {
        iteration.reset();
        {
            // Diagnostic warm start: Brax policy, value and normalizer; Adam moments zero.
            const p = await Bun.file(warm).json();
            const l = iteration.ppo.layout;
            const memory = new Float32Array(l.deviation + task.observations);
            const e0 = device.createCommandEncoder();
            const readBack = device.createBuffer({
                size: memory.byteLength,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
            e0.copyBufferToBuffer(iteration.ppo.memory, 0, readBack, 0, memory.byteLength);
            device.queue.submit([e0.finish()]);
            await readBack.mapAsync(GPUMapMode.READ);
            memory.set(new Float32Array(readBack.getMappedRange()));
            readBack.unmap();
            for (const [network, layers] of [
                ["policy", l.p.layers],
                ["value", l.v.layers],
            ] as const)
                layers.forEach((layer, i) => {
                    const w: number[][] = p[network][`['params']['hidden_${i}']['kernel']`];
                    if (w.length !== layer.input || w[0].length !== layer.width)
                        throw new Error(`${network} ${i}`);
                    for (const [k, row] of w.entries())
                        memory.set(row, layer.weight + k * layer.width);
                    memory.set(p[network][`['params']['hidden_${i}']['bias']`], layer.bias);
                });
            memory.fill(0, l.gradient, l.mean);
            memory.set(p.mean, l.mean);
            memory.set(
                p.std.map((x: number) => x * x * p.count),
                l.variance,
            );
            memory.set(p.std, l.deviation);
            device.queue.writeBuffer(iteration.ppo.memory, 0, memory);
            device.queue.writeBuffer(
                iteration.ppo.counters,
                0,
                new Uint32Array([p.count >>> 0, Math.floor(p.count / 2 ** 32), 0]),
            );
            console.log(JSON.stringify({ warm, count: p.count }));
        }
        await evaluate(0);
        for (let index = 1; index <= Math.ceil(iterations / 10); index++) {
            for (let reset = 0; reset < 10 && (index - 1) * 10 + reset < iterations; reset++) {
                const iterationStart = performance.now();
                for (let first = 0; first < 480; first += 30) {
                    const e = device.createCommandEncoder();
                    iteration.encodeRollout(e, first, first + 30, (e) => recorder.encode(e));
                    device.queue.submit([e.finish()]);
                }
                for (let first = 0; first < 512; first++) {
                    const e = device.createCommandEncoder();
                    iteration.encodeUpdate(e, first, first + 1);
                    device.queue.submit([e.finish()]);
                    void device.queue.onSubmittedWorkDone();
                    await new Promise<void>((resolve) => setImmediate(resolve));
                }
                await device.queue.onSubmittedWorkDone();
                const seconds = (performance.now() - iterationStart) / 1000;
                trainingWalltime += seconds;
                steps += 983040;
                let losses: Record<string, number>;
                let evaluation: Record<string, number> = {};
                if (reset === 9 || (index - 1) * 10 + reset + 1 === iterations) {
                    const reward = await evaluate(index);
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
                    iteration: (index - 1) * 10 + reset + 1,
                    steps,
                    ...losses,
                    "training/sps": 983040 / seconds,
                    "training/walltime": trainingWalltime,
                    ...evaluation,
                };
                const line = JSON.stringify(record);
                console.log(line);
                writeSync(trainingMetrics, `${line}\n`);
                writeSync(fd, await recorder.drain());
                // Brax num_resets_per_eval=10 resets the training worlds after
                // each training_epoch, without reinitializing policy/optimizer.
                iteration.env.reset(
                    (seed + Math.imul((index - 1) * 10 + reset + 1, 0x9e3779b9)) >>> 0,
                );
            }
        }
        writeSync(fd, headerBytes({ ...recorder.header, complete: true }), 0, 256, 0);
        console.log(
            JSON.stringify({
                firstThreshold,
                endSteps: steps,
                wallSeconds: (performance.now() - start) / 1000,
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
        iteration.dispose();
        device.destroy();
    }
}
