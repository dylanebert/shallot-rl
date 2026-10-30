import { mkdirSync } from "node:fs";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { ITERATION_SHAPE, Iteration } from "../src/iteration";
import { ppoLayout } from "../src/ppo";

// Diagnostic only: one seeded continuation, inspecting after each Adam update.
const checkpoint = process.argv[2];
const out = process.argv[3];
if (!checkpoint || !out) throw new Error("Use checkpoint.json output-directory");
mkdirSync(out, { recursive: true });
const meta = await Bun.file(checkpoint).json();
const bytes = new Uint8Array(await Bun.file(checkpoint.replace(/\.json$/, ".bin")).arrayBuffer());
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
const layout = ppoLayout(ITERATION_SHAPE);
const device = await adapter.requestDevice({
    requiredLimits: {
        maxBufferSize: layout.size * 4,
        maxStorageBufferBindingSize: layout.size * 4,
    },
});
device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
});
const iteration = new Iteration(device, meta.seed);
const p = iteration.ppo;
const firstIteration = meta.evaluation.steps / 983040;
iteration.reset(firstIteration);
device.queue.writeBuffer(p.memory, 0, bytes, 0, meta.bytes);
device.queue.writeBuffer(p.counters, 0, bytes, meta.countersOffset, 12);
const before = device.createBuffer({
    size: p.memory.size,
    usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
});
const beforeCounters = device.createBuffer({
    size: 12,
    usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
});
const flag = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
});
const read = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
const module = device.createShaderModule({
    code: `
@group(0) @binding(0) var<storage,read> memory:array<u32>;
@group(0) @binding(1) var<storage,read_write> flag:array<atomic<u32>>;
fn inspect(i:u32){if((memory[i]&0x7f800000u)==0x7f800000u){atomicMin(&flag[0],i);}}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x;
if(i<${layout.parameters}u){inspect(i);inspect(${layout.firstMoment}u+i);inspect(${layout.secondMoment}u+i);}
if(i<5u){inspect(${layout.mean}u+i);inspect(${layout.variance}u+i);inspect(${layout.deviation}u+i);}}`,
});
const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "main" },
});
const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [p.memory, flag].map((buffer, binding) => ({ binding, resource: { buffer } })),
});
async function snapshot(buffer: GPUBuffer) {
    const r = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(buffer, 0, r, 0, buffer.size);
    device.queue.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ);
    const data = r.getMappedRange().slice(0);
    r.unmap();
    r.destroy();
    return data;
}
let found = false;
try {
    for (let index = firstIteration; index < 90 && !found; index++) {
        for (let first = 0; first < 480; first += 30) {
            const e = device.createCommandEncoder();
            iteration.encodeRollout(e, first, first + 30);
            device.queue.submit([e.finish()]);
        }
        for (let batch = 0; batch < 512; batch++) {
            device.queue.writeBuffer(flag, 0, new Uint32Array([0xffffffff]));
            const e = device.createCommandEncoder();
            e.copyBufferToBuffer(p.memory, 0, before, 0, p.memory.size);
            e.copyBufferToBuffer(p.counters, 0, beforeCounters, 0, 12);
            iteration.encodeUpdate(e, batch, batch + 1);
            const pass = e.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(Math.ceil(layout.parameters / 64));
            pass.end();
            e.copyBufferToBuffer(flag, 0, read, 0, 4);
            device.queue.submit([e.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const bad = new Uint32Array(read.getMappedRange())[0];
            read.unmap();
            if (bad !== 0xffffffff) {
                const capture = {
                    seed: meta.seed,
                    iteration: index,
                    batch,
                    adamStep: index * 512 + batch + 1,
                    firstNonFiniteOffset: bad,
                    shape: ITERATION_SHAPE,
                    layout,
                    sourceCheckpoint: checkpoint,
                };
                console.log(JSON.stringify({ capture }));
                await Bun.write(`${out}/capture.json`, JSON.stringify(capture, null, 2));
                for (const [name, buffer] of Object.entries({
                    before,
                    after: p.memory,
                    counters: beforeCounters,
                    rollout: p.rollout,
                    noise: p.noise,
                    permutation: p.permutation,
                })) {
                    console.log(`Capturing ${name}: ${buffer.size} bytes`);
                    await Bun.write(`${out}/${name}.bin`, await snapshot(buffer));
                }
                found = true;
                break;
            }
        }
        console.log(JSON.stringify({ completedIteration: index + 1, found }));
        iteration.env.reset((meta.seed + Math.imul(index + 1, 0x9e3779b9)) >>> 0);
    }
    if (!found)
        throw new Error(
            "One continuation completed without reproducing non-finite state; stop and report",
        );
} finally {
    before.destroy();
    beforeCounters.destroy();
    flag.destroy();
    read.destroy();
    iteration.dispose();
    device.destroy();
}
