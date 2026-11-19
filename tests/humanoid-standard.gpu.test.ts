import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { kernel } from "../src/evaluate";
import { HumanoidWalk } from "../src/humanoid";
import { HUMANOID_RESULT as R, HUMANOID_TASK as T } from "../src/humanoid-task";
import { PPO } from "../src/ppo";
import { type HumanoidDeployCase, registerHumanoidDeployTest } from "./humanoid-deploy";

// Load-gated A10G final checkpoints: seed 0 of the WebGPU learner (5b54aa9), identical to
// ac4e88d's fixture, and seed 4 of the CUDA learner, its set's median final (4c84eae).
const checkpoints = [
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
] as const;
const runPort: HumanoidDeployCase["runPort"] = async (policy, episodes, seed) => {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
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
    const obs = storage(episodes * T.observations),
        noise = storage(episodes * T.actions),
        output = storage(episodes * (4 * T.actions + 1)),
        sum = storage(episodes);
    const read = device.createBuffer({
        size: episodes * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const prepare = kernel(
        device,
        [env.results, obs],
        "b1[i]=b0[(i/67u)*139u+i%67u];",
        episodes * T.observations,
    );
    // Inference rows: T.actions actions, T.actions raw actions, log probability, 42 logits.
    const inference = ppo.createInference(episodes, obs, noise, output);
    const act = kernel(
        device,
        [output, env.actions],
        "b1[i]=b0[(i/21u)*85u+i%21u];",
        episodes * T.actions,
    );
    const add = kernel(
        device,
        [env.results, sum],
        `b1[i]=bitcast<u32>(bitcast<f32>(b1[i])+bitcast<f32>(b0[i*${R.stride}u+${R.reward}u]));`,
        episodes,
    );
    try {
        const start = performance.now();
        env.reset(seed);
        // Chunk submission bounds command memory without changing the schedule.
        for (let chunk = 0; chunk * 100 < T.episodeLength; chunk++) {
            const e = device.createCommandEncoder();
            for (let step = 0; step < Math.min(100, T.episodeLength - chunk * 100); step++) {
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
        const port = Array.from(
            new Float32Array(read.getMappedRange()),
            (x) => x / T.episodeLength,
        );
        read.unmap();
        return {
            port,
            adapter: adapter.info.description,
            portSeconds: (performance.now() - start) / 1000,
        };
    } finally {
        env.dispose();
        ppo.dispose();
        for (const b of [obs, noise, output, sum, read]) b.destroy();
        device.destroy();
    }
};

for (const [name, file, sha256] of checkpoints)
    registerHumanoidDeployTest({
        name,
        checkpoint: `${import.meta.dir}/fixtures/humanoid/${file}`,
        sha256,
        runPort,
    });
