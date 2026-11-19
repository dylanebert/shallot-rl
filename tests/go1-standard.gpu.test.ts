import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { loadPolicy } from "../src/cpu-policy";
import { kernel } from "../src/evaluate";
import { Go1JoystickFlatTerrain } from "../src/go1";
import { PPO } from "../src/ppo";
import { runStandardGo1 } from "../src/standard-go1";

const episodes = 100;
const horizon = 1200;
const seed = 0;

test("Go1 final checkpoint: 100 paired standard episodes within 5% of port", async () => {
    const checkpoint = `${import.meta.dir}/fixtures/go1/seed-0-final.bin`;
    expect(
        createHash("sha256")
            .update(await Bun.file(checkpoint).bytes())
            .digest("hex"),
    ).toBe("588d0f872c832a794816994ac37d32e30fb39ecff15f9020a5bd9be64b40d8fe");
    const policy = await loadPolicy(checkpoint);
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const device = await adapter.requestDevice();
    const env = new Go1JoystickFlatTerrain(device, episodes);
    const ppo = new PPO(device, {
        ...policy.shape,
        trajectories: 128,
        minibatches: 1,
        epochs: 1,
        steps: 1,
    });
    device.queue.writeBuffer(ppo.memory, 0, policy.values);
    const storage = (words: number) =>
        device.createBuffer({
            size: words * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
    const obs = storage(episodes * 48),
        noise = storage(episodes * 12),
        output = storage(episodes * 49),
        score = storage(episodes * 2);
    const read = device.createBuffer({
        size: episodes * 8,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const prepare = kernel(
        device,
        [env.results, obs],
        "b1[i]=b0[(i/48u)*363u+i%48u];",
        episodes * 48,
    );
    const inference = ppo.createInference(episodes, obs, noise, output);
    const act = kernel(
        device,
        [output, env.actions],
        "b1[i]=b0[(i/12u)*49u+i%12u];",
        episodes * 12,
    );
    // Freeze each score on its first fall. The missing part of the horizon earns zero.
    const tally = kernel(
        device,
        [env.results, score],
        `
        if(b1[i*2u+1u]==0u){
            b1[i*2u]=bitcast<u32>(bitcast<f32>(b1[i*2u])+bitcast<f32>(b0[i*363u+96u]));
            b1[i*2u+1u]=b0[i*363u+97u];
        }`,
        episodes,
    );
    let portMean = 0,
        portFalls = 0;
    try {
        env.reset(seed);
        for (let chunk = 0; chunk < horizon / 100; chunk++) {
            const encoder = device.createCommandEncoder();
            for (let step = 0; step < 100; step++) {
                prepare(encoder);
                inference.encode(encoder);
                act(encoder);
                env.encode(encoder);
                tally(encoder);
            }
            device.queue.submit([encoder.finish()]);
            await device.queue.onSubmittedWorkDone();
        }
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(score, 0, read, 0, read.size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const bytes = read.getMappedRange();
        const sums = new Float32Array(bytes),
            flags = new Uint32Array(bytes);
        for (let i = 0; i < episodes; i++) {
            portMean += sums[2 * i] / (episodes * horizon);
            portFalls += flags[2 * i + 1];
        }
        read.unmap();
    } finally {
        env.dispose();
        ppo.dispose();
        device.destroy();
    }
    let standardFalls = 0;
    const returns = await runStandardGo1(
        policy,
        episodes,
        seed,
        (frame) => {
            standardFalls += new Uint32Array(frame.buffer)[14 * BODY_LAYOUT.stride + 12 + 97];
        },
        true,
    );
    const standardMean = returns.reduce((sum, reward) => sum + reward, 0) / episodes;
    const gap = Math.abs(standardMean - portMean) / Math.abs(portMean);
    console.log({
        portMean,
        standardMean,
        portFallRate: portFalls / episodes,
        standardFallRate: standardFalls / episodes,
        gap,
    });
    expect(gap).toBeLessThanOrEqual(0.05);
}, 600_000);
