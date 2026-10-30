import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { PPO } from "../src/ppo";

// Fixed-kernel verification of the captured update, not a new localization pass.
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
for (const [name, buffer] of Object.entries({
    before: p.memory,
    counters: p.counters,
    rollout: p.rollout,
    noise: p.noise,
    permutation: p.permutation,
}))
    device.queue.writeBuffer(buffer, 0, await Bun.file(`${dir}/${name}.bin`).arrayBuffer());
const read = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
try {
    const e = device.createCommandEncoder();
    p.encodeUpdate(e, meta.batch, meta.batch + 1);
    e.copyBufferToBuffer(p.memory, 0, read, 0, size);
    device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    const l = p.layout;
    const offsets = {
        parameters: 0,
        firstMoment: l.firstMoment,
        secondMoment: l.secondMoment,
        gradients: l.gradient,
        terms: l.terms,
        targets: l.returns,
        advantages: l.advantage,
        logits: l.p.layers.at(-1)!.activation,
        baselines: l.v.layers.at(-1)!.activation,
    };
    const reports = [];
    for (const [name, offset] of Object.entries(offsets)) {
        const expected = new Float64Array(
            await Bun.file(`${dir}/oracle-${name}.bin`).arrayBuffer(),
        );
        let nonFinite = 0,
            maxAbs = 0,
            maxError = 0;
        for (let i = 0; i < expected.length; i++) {
            if (!Number.isFinite(values[offset + i])) nonFinite++;
            maxAbs = Math.max(maxAbs, Math.abs(expected[i]));
            maxError = Math.max(maxError, Math.abs(values[offset + i] - expected[i]));
        }
        reports.push({
            name,
            count: expected.length,
            nonFinite,
            maxAbs,
            maxError,
            relativeError: maxError / Math.max(maxAbs, 1e-30),
        });
    }
    read.unmap();
    console.log(JSON.stringify(reports));
    await Bun.write(`${dir}/fixed-verification.json`, JSON.stringify(reports, null, 2));
    if (reports.some((r) => r.nonFinite || !(r.relativeError < 1e-4)))
        throw new Error("Captured update fails float64 parity");
} finally {
    read.destroy();
    p.dispose();
    device.destroy();
}
