import tgpu from "typegpu";
import * as d from "typegpu/data";
import { gaeMean } from "../src/ppo-advantage";
import { reduction } from "../src/ppo-kernels";

export function advantageFixture(device: GPUDevice, fused: boolean, b = 1024, t = 30) {
    const n = b * t,
        shape = { trajectories: b, steps: t, observations: 5, actions: 1, minibatches: 1 },
        l = { n, b, row: 10, value: 0, returns: n + b, advantage: 2 * n + b, scratch: 3 * n + b },
        chunks = Math.ceil(n / 1024),
        meanChunks = fused ? Math.ceil(b / 128) : chunks,
        terms = l.scratch + Math.max(chunks, meanChunks);
    const initial = new Float32Array(terms + 2),
        rollout = new Float32Array(n * l.row),
        permutation = new Uint32Array(b);
    for (let i = 0; i < n + b; i++) initial[i] = 0.2 + 0.1 * Math.sin(i * 0.19);
    for (let i = 0; i < n; i++) {
        rollout[i * 10 + 7] = 0.1 + 0.01 * Math.sin(i * 0.31);
        rollout[i * 10 + 8] = i % 37 === 0 ? 0 : 1;
        rollout[i * 10 + 9] = i % 47 === 0 ? 1 : 0;
    }
    for (let i = 0; i < b; i++) permutation[i] = (i * 17 + 7) % b;
    const expectedReturns = new Float64Array(n),
        expectedAdvantages = new Float64Array(n);
    for (let s = 0; s < b; s++) {
        let carry = 0,
            nextValue = initial[n + s],
            nextReturn = nextValue;
        for (let time = t - 1; time >= 0; time--) {
            const sample = s * t + time,
                offset = (permutation[s] * t + time) * 10 + 6,
                reward = 10 * rollout[offset + 1],
                mask = 1 - rollout[offset + 3],
                continuation = 1 - (1 - rollout[offset + 2]) * mask,
                value = initial[sample];
            const delta = (reward + 0.995 * continuation * nextValue - value) * mask;
            carry = delta + 0.995 * continuation * mask * 0.95 * carry;
            const target = carry + value;
            expectedReturns[sample] = target;
            expectedAdvantages[sample] =
                (reward + 0.995 * continuation * nextReturn - value) * mask;
            nextValue = value;
            nextReturn = target;
        }
    }
    const mean = expectedAdvantages.reduce((a, v) => a + v, 0) / n,
        deviation =
            Math.sqrt(expectedAdvantages.reduce((a, v) => a + (v - mean) ** 2, 0) / n) + 1e-8;
    const root = tgpu.initFromDevice({ device }),
        bindings = tgpu.bindGroupLayout({
            memory: { storage: d.arrayOf(d.f32), access: "mutable" },
            rollout: { storage: d.arrayOf(d.f32) },
            permutation: { storage: d.arrayOf(d.u32) },
            batch: { uniform: d.vec4u },
        });
    const buffer = (size: number) =>
        device.createBuffer({
            size: Math.max(16, size),
            usage:
                GPUBufferUsage.STORAGE |
                GPUBufferUsage.UNIFORM |
                GPUBufferUsage.COPY_DST |
                GPUBufferUsage.COPY_SRC,
        });
    const memory = buffer(initial.byteLength),
        ro = buffer(rollout.byteLength),
        pe = buffer(permutation.byteLength),
        batch = buffer(16);
    device.queue.writeBuffer(memory, 0, initial);
    device.queue.writeBuffer(ro, 0, rollout);
    device.queue.writeBuffer(pe, 0, permutation);
    device.queue.writeBuffer(batch, 0, new Uint32Array(4));
    const group = root.createBindGroup(bindings, { memory, rollout: ro, permutation: pe, batch });
    const gae = gaeMean(shape, l, bindings.$, fused);
    const kernels = [{ kernel: gae.kernel, count: gae.count }];
    if (!fused)
        kernels.push({
            kernel: reduction(
                1,
                chunks,
                1024,
                `if(index<${n}u){sum+=bound.memory[${l.advantage}u+index];}`,
                `bound.memory[${l.scratch}u+chunk]=value;`,
                bindings.$,
            ),
            count: chunks * 128,
        });
    kernels.push({
        kernel: reduction(
            1,
            1,
            meanChunks,
            `sum+=bound.memory[${l.scratch}u+index];`,
            `bound.memory[${terms}u]=value/${n}.0;`,
            bindings.$,
        ),
        count: 128,
    });
    kernels.push({
        kernel: reduction(
            1,
            chunks,
            1024,
            `if(index<${n}u){let x=bound.memory[${l.advantage}u+index]-bound.memory[${terms}u];sum+=x*x;}`,
            `bound.memory[${l.scratch}u+chunk]=value;`,
            bindings.$,
        ),
        count: chunks * 128,
    });
    kernels.push({
        kernel: reduction(
            1,
            1,
            chunks,
            `sum+=bound.memory[${l.scratch}u+index];`,
            `bound.memory[${terms + 1}u]=sqrt(value/${n}.0)+1e-8;`,
            bindings.$,
        ),
        count: 128,
    });
    const stages = kernels.map((s) => ({
        ...s,
        pipeline: root.createComputePipeline({ compute: s.kernel }),
    }));
    function encode(encoder: GPUCommandEncoder) {
        for (const s of stages)
            s.pipeline
                .with(bindings, group)
                .with(encoder)
                .dispatchWorkgroups(Math.ceil(s.count / 128));
    }
    async function parity() {
        const e = device.createCommandEncoder();
        encode(e);
        const read = device.createBuffer({
            size: initial.byteLength,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        e.copyBufferToBuffer(memory, 0, read, 0, initial.byteLength);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const actual = new Float32Array(read.getMappedRange());
        let error = 0,
            largest = 0;
        for (let i = 0; i < n; i++) {
            for (const [offset, expected] of [
                [l.returns, expectedReturns[i]],
                [l.advantage, expectedAdvantages[i]],
            ] as const) {
                error = Math.max(error, Math.abs(actual[offset + i] - expected));
                largest = Math.max(largest, Math.abs(expected));
            }
        }
        const errors = [
            error / largest,
            Math.abs(actual[terms] - mean) / Math.max(1, Math.abs(mean)),
            Math.abs(actual[terms + 1] - deviation) / Math.max(1, Math.abs(deviation)),
        ];
        read.unmap();
        read.destroy();
        return errors;
    }
    return {
        encode,
        parity,
        destroy() {
            for (const buf of [memory, ro, pe, batch]) buf.destroy();
            root.destroy();
        },
    };
}
