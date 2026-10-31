import tgpu from "typegpu";
import * as d from "typegpu/data";
import { ppoLayout } from "../src/ppo";
import { adamOnly, finishAdam, type GradientPart, gradientFinish } from "../src/ppo-optimizer";
import { ITERATION_SHAPE } from "./iteration";

export function optimizerFixture(device: GPUDevice, fused: boolean, training = true) {
    const shape = training
        ? ITERATION_SHAPE
        : { ...ITERATION_SHAPE, policy: [36, 40], value: [36, 40] };
    const ppo = ppoLayout(shape),
        parameters = ppo.parameters,
        splits = training ? 60 : 3;
    const layout = {
        parameters,
        gradient: parameters,
        firstMoment: parameters * 2,
        secondMoment: parameters * 3,
    };
    let size = Math.ceil((parameters * 4) / 4) * 4;
    const parts: GradientPart[] = [...ppo.p.layers, ...ppo.v.layers].map((layer) => {
        const part = { weight: layer.weight, size: (layer.input + 1) * layer.width, partial: size };
        size = Math.ceil((size + part.size * splits) / 4) * 4;
        return part;
    });
    const initial = new Float32Array(size);
    for (let i = 0; i < parameters; i++) {
        initial[i] = ((i % 17) - 8) / 32;
        initial[layout.firstMoment + i] = ((i % 11) - 5) / 1000;
        initial[layout.secondMoment + i] = 0.01 + (i % 7) / 1000;
    }
    const gradients = new Float64Array(parameters);
    for (const part of parts)
        for (let s = 0; s < splits; s++)
            for (let i = 0; i < part.size; i++) {
                const g = (((i + part.weight) % 13) - 6) / 32 + ((s % 7) - 3) / 128;
                initial[part.partial + s * part.size + i] = g;
                gradients[part.weight + i] += g;
            }
    const root = tgpu.initFromDevice({ device });
    const bindings = tgpu.bindGroupLayout({
        memory: { storage: d.arrayOf(d.f32), access: "mutable" },
        counters: { storage: d.arrayOf(d.u32), access: "mutable" },
    });
    const memory = device.createBuffer({
        size: size * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(memory, 0, initial);
    const counters = device.createBuffer({
        size: 12,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(counters, 0, new Uint32Array([0, 0, 5]));
    const group = root.createBindGroup(bindings, { memory, counters });
    const stages: { pipeline: ReturnType<typeof root.createComputePipeline>; count: number }[] = [];
    if (fused) {
        const finish = finishAdam(layout, parts, splits, bindings.$);
        stages.push({
            pipeline: root.createComputePipeline({ compute: finish.kernel }),
            count: finish.count,
        });
    } else {
        for (const part of parts)
            stages.push({
                pipeline: root.createComputePipeline({
                    compute: gradientFinish(part, layout.gradient, splits, bindings.$),
                }),
                count: Math.ceil(part.size / 16) * 128,
            });
        stages.push({
            pipeline: root.createComputePipeline({ compute: adamOnly(layout, bindings.$) }),
            count: parameters,
        });
    }
    function encode(encoder: GPUCommandEncoder) {
        for (const stage of stages)
            stage.pipeline
                .with(bindings, group)
                .with(encoder)
                .dispatchWorkgroups(Math.ceil(stage.count / 128));
    }
    async function parity() {
        const encoder = device.createCommandEncoder();
        encode(encoder);
        const read = device.createBuffer({
            size: parameters * 4 * 4,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        encoder.copyBufferToBuffer(memory, 0, read, 0, parameters * 4 * 4);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const actual = new Float32Array(read.getMappedRange());
        const error = [0, 0, 0, 0],
            largest = [0, 0, 0, 0];
        for (let i = 0; i < parameters; i++) {
            const g = gradients[i],
                m = 0.9 * initial[layout.firstMoment + i] + 0.1 * g,
                v = 0.999 * initial[layout.secondMoment + i] + 0.001 * g * g;
            const p =
                initial[i] -
                (0.001 * (m / (1 - 0.9 ** 6))) / (Math.sqrt(v / (1 - 0.999 ** 6)) + 1e-8);
            for (const [index, expected] of [p, g, m, v].entries()) {
                error[index] = Math.max(
                    error[index],
                    Math.abs(actual[index * parameters + i] - expected),
                );
                largest[index] = Math.max(largest[index], Math.abs(expected));
            }
        }
        read.unmap();
        read.destroy();
        return error.map((value, i) => value / Math.max(largest[i], 1e-20));
    }
    return {
        encode,
        parity,
        parameters,
        splits,
        destroy() {
            memory.destroy();
            counters.destroy();
            root.destroy();
        },
    };
}
