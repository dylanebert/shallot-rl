import { execFileSync } from "node:child_process";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { PPO_RANDOM_WGSL } from "../src/iteration";
import type { LearnerFactory } from "../src/learner";
import { PPO, ppoLayout, GO1_PPO_SHAPE as shape } from "../src/ppo";
import { hash } from "../src/ppo-reference";
import { ValueRollout } from "../src/value-rollout";
import { BatchReadback, DeviceRolloutBatch, WebGPULearner } from "../src/webgpu-learner";
import { hostLoad } from "./load";

const {
    observations: o,
    valueObservations: v,
    actions: a,
    trajectories: worlds,
    steps,
    epochs,
} = shape;
const samples = worlds * steps;
const load = (label: string) => {
    const snapshot = hostLoad();
    console.log(JSON.stringify({ label, ...snapshot }));
    if (snapshot.competingCpu > 100) throw new Error(`Load gate failed: ${label}`);
};
load("start");
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
// PPO's training scratch is larger than the rollout at this shape.
const bytes = 4 * Math.max(ppoLayout(shape).size, worlds * (steps + 1) * v);
const device = await adapter.requestDevice({
    requiredLimits: { maxBufferSize: bytes, maxStorageBufferBindingSize: bytes },
});
device.addEventListener("uncapturederror", (event) => {
    throw new Error(event.error.message);
});
const buffer = (size: number, usage: number) => device.createBuffer({ size, usage });
const results = buffer(worlds * (2 * v + 2) * 4, GPUBufferUsage.STORAGE);
const values = new ValueRollout(
    device,
    results,
    worlds,
    steps,
    1,
    { size: v, offset: 0, final: v },
    2 * v,
);
const ppo = new PPO(device, shape, true, values);
const webgpu = new WebGPULearner(ppo);
const key = buffer(8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
const readback = new BatchReadback(ppo, key);
const nativePath = process.argv[2];
const create: LearnerFactory | undefined = nativePath && (await import(nativePath)).createLearner;

// Seeded nonconstant resident input; preparation is not part of an update-only interval.
let state = 42;
const uniform = () => hash(state++) / 2 ** 32;
const signed = () => 2 * uniform() - 1;
const weights = new Float32Array(ppo.layout.parameters);
for (const net of [ppo.layout.p, ppo.layout.v])
    for (const l of net.layers)
        for (let i = 0; i < l.input * l.width; i++)
            weights[l.weight + i] = signed() * Math.sqrt(3 / l.input);
device.queue.writeBuffer(ppo.memory, 0, weights);
const rollout = new Float32Array(ppo.rollout.size / 4);
const row = o + a + 4;
for (let i = 0; i < samples; i++) {
    const start = i * row;
    let logProb = 0;
    for (let j = 0; j < o; j++) rollout[start + j] = signed();
    for (let j = 0; j < a; j++) {
        const raw = (rollout[start + o + j] = signed() * 0.7);
        logProb +=
            -0.5 * (raw / 0.694) ** 2 -
            Math.log(0.694 * Math.sqrt(2 * Math.PI)) -
            Math.log(1 - Math.tanh(raw) ** 2);
    }
    rollout[start + o + a] = logProb;
    rollout[start + o + a + 1] = signed() * 0.1;
    rollout[start + o + a + 2] = 1;
}
for (let i = ppo.layout.terminal; i < ppo.layout.oldDistribution; i++) rollout[i] = signed();
device.queue.writeBuffer(ppo.rollout, 0, rollout);
device.queue.writeBuffer(
    values.buffer,
    0,
    Float32Array.from({ length: worlds * (steps + 1) * v }, signed),
);
const noiseCount = create ? 0 : ppo.noise.size / 4;
const draws = device.createComputePipeline({
    layout: "auto",
    compute: {
        module: device.createShaderModule({
            code: /* wgsl */ `
${PPO_RANDOM_WGSL}
@group(0) @binding(0) var<storage,read> key:vec2u;
@group(0) @binding(1) var<storage,read_write> order:array<u32>;
${create ? "" : "@group(0) @binding(2) var<storage,read_write> noise:array<f32>;"}
@compute @workgroup_size(128) fn draws(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if (i < ${epochs}u) {
        let base = i*${worlds}u;
        for (var j=0u; j<${worlds}u; j++) { order[base+j]=j; }
        for (var j=${worlds - 1}u; j>0u; j--) {
            let k = min(u32(uniform(hash(key.x^key.y)^hash(i)^j)*f32(j+1u)), j);
            let x = order[base+j]; order[base+j]=order[base+k]; order[base+k]=x;
        }
    }
    ${create ? "" : `if (i < ${noiseCount}u) { noise[i]=gaussian(i^hash(key.x+key.y*0x9e3779b9u)); }`}
}`,
        }),
        entryPoint: "draws",
    },
});
const drawBindings = device.createBindGroup({
    layout: draws.getBindGroupLayout(0),
    entries: (create ? [key, ppo.permutation] : [key, ppo.permutation, ppo.noise]).map(
        (buffer, binding) => ({ binding, resource: { buffer } }),
    ),
});
await device.queue.onSubmittedWorkDone();
const learner = create ? await create(shape, webgpu.parameters) : webgpu;
let counter = 0;
async function update() {
    const batch = new DeviceRolloutBatch(ppo, readback, values);
    const start = performance.now();
    device.queue.writeBuffer(key, 0, new Uint32Array([42, counter++]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(draws);
    pass.setBindGroup(0, drawBindings);
    pass.dispatchWorkgroups(Math.ceil(Math.max(epochs, noiseCount) / 128));
    pass.end();
    device.queue.submit([encoder.finish()]);
    const output = await learner.update(batch);
    const learned = performance.now();
    if (create) {
        await webgpu.apply(output);
        await device.queue.onSubmittedWorkDone();
    }
    await batch.release();
    const end = performance.now();
    return { ms: end - start, learnMs: learned - start, applyMs: end - learned };
}
// BENCH_UPDATES timed updates after one warmup, each its own synchronized interval.
const timed = Number(process.env.BENCH_UPDATES ?? 5);
try {
    console.log(
        JSON.stringify({
            learner: nativePath ?? "webgpu",
            shape,
            bun: Bun.version,
            adapter: adapter.info.description,
        }),
    );
    console.log(
        execFileSync("nvidia-smi", ["--query-gpu=name,driver_version", "--format=csv"], {
            encoding: "utf8",
        }).trim(),
    );
    console.log(JSON.stringify({ warmup: await update() }));
    load("before timing");
    const parts = learner as { time?: unknown; profile?: () => unknown };
    const samples: number[] = [];
    for (let i = 0; i < timed; i++) {
        const time = await update();
        samples.push(time.ms);
        console.log(
            JSON.stringify({
                updateOnly: true,
                ...time,
                crossing: parts.time,
                ...(process.env.SHALLOT_RL_CUDA_PROFILE && parts.profile
                    ? { profile: parts.profile() }
                    : {}),
            }),
        );
    }
    const sorted = samples.toSorted((x, y) => x - y);
    console.log(
        JSON.stringify({ updateOnly: true, medianMs: sorted[sorted.length >> 1], samples }),
    );
    load("end");
} finally {
    learner.dispose();
    readback.dispose();
    ppo.dispose();
    values.dispose();
    device.destroy();
}
