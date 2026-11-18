import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics";
import { loadPolicy } from "../src/cpu-policy";
import { GO1, Go1JoystickFlatTerrain } from "../src/go1";
import { PPO } from "../src/ppo";

const [checkpoint, trace, worldsArg] = Bun.argv.slice(2);
if (!checkpoint || !trace)
    throw new Error("Usage: bun bench/go1-policy-rollout.ts checkpoint trace.json [worlds]");
const count = Number(worldsArg ?? 8192);
const batch = Math.min(count, 1024);
if (!Number.isSafeInteger(count) || count < 1 || count % batch !== 0)
    throw new Error("Expected a positive multiple of the inference batch size");
const policy = await loadPolicy(checkpoint);
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || /null|swiftshader|llvmpipe/i.test(JSON.stringify(adapter.info)))
    throw new Error("Expected a hardware GPU adapter");
const device = await adapter.requestDevice();
const env = new Go1JoystickFlatTerrain(device, count);
const ppo = new PPO(
    device,
    { ...policy.shape, trajectories: batch, steps: 1, minibatches: 1, epochs: 1 },
    false,
);
if (ppo.layout.checkpointEnd !== policy.layout.checkpointEnd)
    throw new Error("Checkpoint layout mismatch");
device.queue.writeBuffer(ppo.memory, 0, policy.values);

const storage = (bytes: number) =>
    device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
const obs = storage(batch * 48 * 4);
const logits = storage(batch * 49 * 4);
const inference = ppo.createInference(batch, obs, storage(batch * 12 * 4), logits);
const totals = storage(count * 16);
const kernel = (code: string, buffers: GPUBuffer[], size: number) => {
    const pipeline = device.createComputePipeline({
        layout: "auto",
        compute: { entryPoint: "main", module: device.createShaderModule({ code }) },
    });
    const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return (encoder: GPUCommandEncoder) => {
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(size / 64));
        pass.end();
    };
};
const shards = Array.from({ length: count / batch }, (_, k) => {
    const transfer = (width: number, expression: string, buffers: GPUBuffer[]) =>
        kernel(
            `
        @group(0) @binding(0) var<storage, read> src: array<f32>;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
            let i = id.x;
            if (i >= ${batch * width}u) { return; }
            let lane = i % ${width}u;
            let world = i / ${width}u;
            let global = world + ${k * batch}u;
            ${expression}
        }`,
            buffers,
            batch * width,
        );
    return [
        transfer(48, "dst[i] = src[363u * global + lane];", [env.results, obs]),
        transfer(12, "dst[12u * global + lane] = src[49u * world + lane];", [logits, env.actions]),
    ] as const;
});
const tally = kernel(
    `
    @group(0) @binding(0) var<storage, read> result: array<u32>;
    @group(0) @binding(1) var<storage, read_write> totals: array<vec4u>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        let i = id.x;
        if (i >= ${count}u || totals[i].w != 0u) { return; }
        let b = i * 363u;
        totals[i] = vec4u(bitcast<u32>(bitcast<f32>(totals[i].x) + bitcast<f32>(result[b + 96u])),
                         totals[i].y + 1u, result[b + 97u], result[b + 97u] | result[b + 98u]);
    }`,
    [env.results, totals],
    count,
);

const targets = storage(12 * 4);
const captureTargets = kernel(
    `@group(0) @binding(0) var<storage, read> src: array<f32>;
     @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
     @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
         if (id.x < 12u) { dst[id.x] = src[id.x]; }
     }`,
    [env.physics.targets, targets],
    12,
);
const frames = 1 + GO1.episodeLength;
const bodyBytes = 14 * BODY_LAYOUT.stride * 4;
const diagnosticFrames = 8;
const diagnosticWords = 363 + 12 + 12;
const diagnosticOffset = frames * bodyBytes;
const totalOffset = diagnosticOffset + diagnosticFrames * diagnosticWords * 4;
const read = device.createBuffer({
    size: totalOffset + totals.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
env.reset(42);
for (let step = 0; step < frames; step++) {
    const encoder = device.createCommandEncoder();
    const capture = (e: GPUCommandEncoder) =>
        e.copyBufferToBuffer(env.physics.bodies, 0, read, step * bodyBytes, bodyBytes);
    if (!step) capture(encoder);
    else {
        for (const [gather, scatter] of shards) {
            gather(encoder);
            inference.encode(encoder);
            scatter(encoder);
        }
        if (step <= diagnosticFrames) {
            const offset = diagnosticOffset + (step - 1) * diagnosticWords * 4;
            encoder.copyBufferToBuffer(env.results, 0, read, offset, 363 * 4);
            encoder.copyBufferToBuffer(env.actions, 0, read, offset + 363 * 4, 12 * 4);
        }
        env.encode(encoder, capture);
        if (step <= diagnosticFrames) {
            const offset = diagnosticOffset + (step - 1) * diagnosticWords * 4;
            captureTargets(encoder);
            encoder.copyBufferToBuffer(targets, 0, read, offset + 375 * 4, 12 * 4);
        }
        tally(encoder);
    }
    if (step === frames - 1) encoder.copyBufferToBuffer(totals, 0, read, totalOffset, totals.size);
    device.queue.submit([encoder.finish()]);
    if (step % 30 === 0) await device.queue.onSubmittedWorkDone();
}
await read.mapAsync(GPUMapMode.READ);
const rows = read.getMappedRange();
const f = new Float32Array(rows);
const words = new Uint32Array(rows);
let steps = 0;
let reward = 0;
let falls = 0;
for (let i = totalOffset / 4; i < words.length; i += 4) {
    if (!words[i + 3]) throw new Error("An episode exceeded the cutoff");
    reward += f[i];
    steps += words[i + 1];
    falls += words[i + 2];
}
const length = words[totalOffset / 4 + 1];
const model = go1Model();
const poses = Array.from({ length: length + 1 }, (_, t) =>
    model.map((_, body) => {
        const i = (t * bodyBytes) / 4 + (body + 1) * BODY_LAYOUT.stride;
        return [...f.slice(i, i + 3), ...f.slice(i + 4, i + 7), f[i + 7]];
    }),
);
const diagnostics = Array.from({ length: Math.min(length, diagnosticFrames) }, (_, t) => {
    const i = diagnosticOffset / 4 + t * diagnosticWords;
    const root = (t * bodyBytes) / 4 + BODY_LAYOUT.stride;
    return {
        obs: Array.from(f.slice(i, i + 48)),
        critic: Array.from(f.slice(i + 101, i + 224)),
        actions: Array.from(f.slice(i + 363, i + 375)),
        targets: Array.from(f.slice(i + 375, i + 387)),
        linearVelocity: Array.from(f.slice(root + 8, root + 11)),
        angularVelocity: Array.from(f.slice(root + 12, root + 15)),
    };
});
const gpuError = diagnostics.reduce(
    (error, { obs, actions }) =>
        Math.max(error, ...policy.actions(obs).map((a, i) => Math.abs(a - actions[i]))),
    0,
);
if (!(gpuError <= 1e-5)) throw new Error(`GPU deterministic inference mismatch: ${gpuError}`);
await Bun.write(trace, JSON.stringify({ poses, diagnostics, model }));
console.log(
    JSON.stringify({
        worlds: count,
        gpuError,
        falls,
        steps,
        terminationRate: falls / count,
        rewardPerStep: reward / steps,
    }),
);
read.unmap();
device.destroy();
