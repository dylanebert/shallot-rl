import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { PPO } from "../src/ppo";

// One replay of the captured failing minibatch, with device-side scans after
// each kernel. Only NaNs/Infs newly written relative to its exact input memory
// are flagged, so old unused scratch values cannot misidentify the first kernel.
const dir = process.argv[2];
if (!dir) throw new Error("Use capture-directory");
const meta = await Bun.file(`${dir}/capture.json`).json();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
const size = meta.layout.size * 4;
const device = await adapter.requestDevice({
    requiredLimits: { maxBufferSize: size, maxStorageBufferBindingSize: size },
});
device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
});
const p = new PPO(device, meta.shape);
const before = device.createBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
});
const flags = device.createBuffer({
    size: 512,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
});
const read = device.createBuffer({
    size: 512,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
const baseline = await Bun.file(`${dir}/before.bin`).arrayBuffer();
device.queue.writeBuffer(before, 0, baseline);
device.queue.writeBuffer(p.memory, 0, baseline);
for (const [name, buffer] of Object.entries({
    counters: p.counters,
    rollout: p.rollout,
    noise: p.noise,
    permutation: p.permutation,
}))
    device.queue.writeBuffer(buffer, 0, await Bun.file(`${dir}/${name}.bin`).arrayBuffer());
device.queue.writeBuffer(flags, 0, new Uint32Array(128).fill(0xffffffff));
const module = device.createShaderModule({
    code: `
@group(0) @binding(0) var<storage,read> memory:array<u32>;
@group(0) @binding(1) var<storage,read> before:array<u32>;
@group(0) @binding(2) var<storage,read_write> flags:array<atomic<u32>>;
@group(0) @binding(3) var<uniform> slot:vec4u;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x+id.y*4194240u;
if(i<${meta.layout.size}u && (memory[i]&0x7f800000u)==0x7f800000u && (before[i]&0x7f800000u)!=0x7f800000u){atomicMin(&flags[slot.x],i);}}`,
});
const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "main" },
});
const uniforms: GPUBuffer[] = [];
const names: string[] = [];
try {
    const e = device.createCommandEncoder();
    p.encodeUpdate(e, meta.batch, meta.batch + 1, undefined, (name) => {
        const slot = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        uniforms.push(slot);
        device.queue.writeBuffer(slot, 0, new Uint32Array([names.length, 0, 0, 0]));
        names.push(name);
        const group = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [p.memory, before, flags, slot].map((buffer, binding) => ({
                binding,
                resource: { buffer },
            })),
        });
        const pass = e.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        const groups = Math.ceil(meta.layout.size / 64);
        pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
        pass.end();
    });
    e.copyBufferToBuffer(flags, 0, read, 0, 512);
    device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const indices = new Uint32Array(read.getMappedRange());
    const result = names.map((stage, i) => ({
        stage,
        firstNewNonFiniteOffset: indices[i] === 0xffffffff ? null : indices[i],
    }));
    console.log(JSON.stringify(result));
    await Bun.write(`${dir}/localization.json`, JSON.stringify(result, null, 2));
    read.unmap();
    const output = device.createBuffer({
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(p.memory, 0, output, 0, size);
    device.queue.submit([copy.finish()]);
    await output.mapAsync(GPUMapMode.READ);
    const data = output.getMappedRange();
    const original = await Bun.file(`${dir}/after.bin`).arrayBuffer();
    const identical = Buffer.compare(Buffer.from(data), Buffer.from(original)) === 0;
    console.log(JSON.stringify({ replayAfterIdentical: identical }));
    await Bun.write(`${dir}/localization-after.bin`, new Uint8Array(data).slice());
    output.unmap();
    output.destroy();
    if (!identical)
        throw new Error("Localization replay differs from captured output; stop and report");
} finally {
    for (const b of uniforms) b.destroy();
    read.destroy();
    flags.destroy();
    before.destroy();
    p.dispose();
    device.destroy();
}
