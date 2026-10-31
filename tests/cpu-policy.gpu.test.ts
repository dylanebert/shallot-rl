import { expect, setDefaultTimeout, test } from "bun:test";
import { Transform } from "@dylanebert/shallot";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { CartpoleBalance } from "../src/cartpole";
import { CPUPolicy } from "../src/cpu-policy";
import { kernel } from "../src/evaluate";
import { PPO } from "../src/ppo";
import { readFrame } from "../src/record";
import { createStandardCartpole, initialState } from "../src/standard";

setDefaultTimeout(120000);

test("CPU checkpoint MLP equals zero-noise GPU deterministic actions", async () => {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const device = await adapter.requestDevice();
    const shape = {
        observations: 5,
        actions: 1,
        policy: [32, 32, 32, 32],
        value: [4],
        trajectories: 128,
        minibatches: 1,
        epochs: 1,
        steps: 1,
    };
    const ppo = new PPO(device, shape);
    const buffers: GPUBuffer[] = [];
    const buffer = (size: number, read = false) => {
        const b = device.createBuffer({
            size,
            usage: read
                ? GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
                : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        buffers.push(b);
        return b;
    };
    const count = 128,
        l = ppo.layout;
    device.queue.writeBuffer(
        ppo.memory,
        0,
        Float32Array.from({ length: l.parameters }, (_, i) => Math.sin(i * 1.73) * 0.2),
    );
    const input = Float32Array.from(
        { length: count * 5 },
        (_, i) => Math.sin(i * 2.73) * (i % 4 === 0 ? 100 : 2),
    );
    const obs = buffer(input.byteLength),
        noise = buffer(count * 4),
        output = buffer(count * 20);
    const read = buffer(Math.max((l.deviation + 5) * 4, count * 20), true);
    device.queue.writeBuffer(obs, 0, input);
    device.queue.writeBuffer(ppo.memory, l.mean * 4, Float32Array.of(-0.1, 0.5, 0.01, -2, 3));
    device.queue.writeBuffer(ppo.memory, l.deviation * 4, Float32Array.of(0.3, 0.7, 1.2, 4, 0.5));
    try {
        let e = device.createCommandEncoder();
        e.copyBufferToBuffer(ppo.memory, 0, read, 0, (l.deviation + 5) * 4);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const policy = new CPUPolicy(shape, new Float32Array(read.getMappedRange()).slice());
        read.unmap();
        const inference = ppo.createInference(count, obs, noise, output);
        e = device.createCommandEncoder();
        inference.encode(e);
        e.copyBufferToBuffer(output, 0, read, 0, count * 20);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const gpu = new Float32Array(read.getMappedRange());
        for (let i = 0; i < count; i++)
            expect(
                Math.abs(policy.action(input.subarray(i * 5, i * 5 + 5)) - gpu[i * 5]),
            ).toBeLessThanOrEqual(2e-5);
        read.unmap();
    } finally {
        ppo.dispose();
        for (const b of buffers) b.destroy();
        device.destroy();
    }
});

test("standard scene resets to port seeded states and records its public poses", async () => {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const device = await adapter.requestDevice();
    const env = new CartpoleBalance(device, 1);
    const read = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const stateBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const copyState = kernel(
        device,
        [env.physics.resetStates, stateBuffer],
        "if(i<4u){b1[i]=b0[i];}",
        4,
    );
    const scene = await createStandardCartpole();
    try {
        for (const seed of [0, 1, 42, 0xffffffff]) {
            env.reset(seed);
            const e = device.createCommandEncoder();
            copyState(e);
            e.copyBufferToBuffer(stateBuffer, 0, read, 0, 16);
            device.queue.submit([e.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const gpu = new Float32Array(read.getMappedRange());
            const state = initialState(seed);
            state.forEach((v, i) => {
                expect(Math.abs(v - gpu[i])).toBeLessThan(1e-7);
            });
            read.unmap();
            scene.reset(state);
            const o = scene.observation();
            expect(o[0]).toBeCloseTo(state[0], 6);
            expect(o[1]).toBeCloseTo(Math.cos(state[1]), 6);
            expect(o[2]).toBeCloseTo(-Math.sin(state[1]), 6);
            expect(o[3]).toBeCloseTo(state[2], 6);
            expect(o[4]).toBeCloseTo(state[3], 6);
            const reward = scene.step(0.25);
            expect(Number.isFinite(reward)).toBe(true);
            const frame = readFrame(
                {
                    format: "shallot-cartpole-1",
                    worlds: 1,
                    hz: 60,
                    policy: "deterministic",
                    seed,
                    bodyStride: BODY_LAYOUT.stride,
                    position: BODY_LAYOUT.position,
                    rotation: BODY_LAYOUT.rotation,
                    resultBytes: 60,
                },
                scene.frame(0.25, reward, 600),
            )[0];
            expect(frame.action).toBe(0.25);
            expect(frame.reward).toBe(Math.fround(reward));
            expect(frame.episodeStep).toBe(600);
            expect(frame.ended).toBe(true);
            const t = scene.app.world.storage(Transform);
            scene.entities.forEach((e, b) => {
                expect(frame.poses[b].position).toEqual([
                    t.translation.x.get(e),
                    t.translation.y.get(e),
                    t.translation.z.get(e),
                ]);
                expect(frame.poses[b].rotation).toEqual([
                    t.rotation.x.get(e),
                    t.rotation.y.get(e),
                    t.rotation.z.get(e),
                    t.rotation.w.get(e),
                ]);
            });
        }
    } finally {
        scene.app.dispose();
        env.dispose();
        read.destroy();
        stateBuffer.destroy();
        device.destroy();
    }
});
