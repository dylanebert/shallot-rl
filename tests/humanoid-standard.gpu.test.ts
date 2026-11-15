import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { loadPolicy } from "../src/cpu-policy";
import { kernel } from "../src/evaluate";
import { HumanoidWalk } from "../src/humanoid";
import { PPO } from "../src/ppo";
import { runStandardHumanoid } from "../src/standard-humanoid";

// Load-gated A10G final checkpoints: seed 0 of the WebGPU learner (5b54aa9), identical to
// ac4e88d's fixture, and seed 4 of the CUDA learner, its set's median final (4c84eae).
for (const [name, file, sha256] of [
    [
        "final humanoid checkpoint",
        "seed-0-final.bin",
        "1d63807ff06726c8b429a4f2ca8a90b426bd992024f858d1cd927d32e112eb1c",
    ],
    [
        "CUDA learner's final humanoid checkpoint",
        "cuda-seed-4-final.bin",
        "7e41094aa3651e81211623ebc8ff1fbbbad54d3084e10c400603b3ec887c2716",
    ],
])
    test(`${name}: 100 deterministic standard episodes within 5% of port`, async () => {
        const checkpoint = `${import.meta.dir}/fixtures/humanoid/${file}`;
        expect(
            createHash("sha256")
                .update(await Bun.file(checkpoint).bytes())
                .digest("hex"),
        ).toBe(sha256);
        const policy = await loadPolicy(checkpoint);
        const episodes = 100;
        await setupGlobals();
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter || adapter.info.device === "null-backend")
            throw new Error("Real GPU required");
        const device = await adapter.requestDevice();
        device.addEventListener("uncapturederror", (e) => {
            throw new Error(e.error.message);
        });
        const ppo = new PPO(device, {
            ...policy.shape,
            trajectories: 128,
            minibatches: 1,
            epochs: 1,
            steps: 1,
        });
        device.queue.writeBuffer(ppo.memory, 0, policy.values);
        // Humanoid resets have no randomization: seeds 0..99 deliberately give the
        // same pose. Deterministic policies add no exploration noise on either side.
        const env = new HumanoidWalk(device, episodes);
        const storage = (floats: number) =>
            device.createBuffer({
                size: floats * 4,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
        const obs = storage(episodes * 67),
            noise = storage(episodes * 21),
            output = storage(episodes * 85),
            sum = storage(episodes);
        const read = device.createBuffer({
            size: episodes * 4,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const prepare = kernel(
            device,
            [env.results, obs],
            "b1[i]=b0[(i/67u)*139u+i%67u];",
            episodes * 67,
        );
        // Inference rows: 21 actions, 21 raw actions, log probability, 42 logits.
        const inference = ppo.createInference(episodes, obs, noise, output);
        const act = kernel(
            device,
            [output, env.actions],
            "b1[i]=b0[(i/21u)*85u+i%21u];",
            episodes * 21,
        );
        const add = kernel(
            device,
            [env.results, sum],
            "b1[i]=bitcast<u32>(bitcast<f32>(b1[i])+bitcast<f32>(b0[i*139u+134u]));",
            episodes,
        );
        try {
            const start = performance.now();
            env.reset(0);
            // Chunk submission bounds command memory without changing the schedule.
            for (let chunk = 0; chunk < 15; chunk++) {
                const e = device.createCommandEncoder();
                for (let step = 0; step < 100; step++) {
                    prepare(e);
                    inference.encode(e);
                    act(e);
                    env.encode(e);
                    add(e);
                }
                device.queue.submit([e.finish()]);
                await device.queue.onSubmittedWorkDone();
            }
            const e = device.createCommandEncoder();
            e.copyBufferToBuffer(sum, 0, read, 0, episodes * 4);
            device.queue.submit([e.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const port = Array.from(new Float32Array(read.getMappedRange()), (x) => x / 1500);
            read.unmap();
            const portSeconds = (performance.now() - start) / 1000;
            const standardStart = performance.now();
            const standard = await runStandardHumanoid(policy, episodes, 0);
            const standardSeconds = (performance.now() - standardStart) / 1000;
            const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
            const portMean = mean(port),
                standardMean = mean(standard);
            const relativeDifference = Math.abs(standardMean - portMean) / Math.abs(portMean);
            console.log(
                JSON.stringify({
                    checkpoint,
                    sha256,
                    episodes,
                    stepsPerEpisode: 1500,
                    host: os.hostname(),
                    cpu: os.cpus()[0]?.model,
                    bun: Bun.version,
                    adapter: adapter.info.description,
                    port,
                    standard,
                    portMean,
                    standardMean,
                    portSeconds,
                    standardSeconds,
                    relativeDifference,
                }),
            );
            expect(port).toHaveLength(100);
            expect(standard).toHaveLength(100);
            expect(Number.isFinite(relativeDifference)).toBe(true);
            expect(relativeDifference).toBeLessThanOrEqual(0.05);
        } finally {
            env.dispose();
            ppo.dispose();
            for (const b of [obs, noise, output, sum, read]) b.destroy();
            device.destroy();
        }
    }, 600000);
