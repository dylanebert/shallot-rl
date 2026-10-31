import tgpu from "typegpu";
import * as d from "typegpu/data";
import { rawCompute, reduction } from "../src/ppo-kernels";
import { lossFinish } from "../src/ppo-loss";

export function lossFixture(device: GPUDevice, fused: boolean, chunks: number) {
    const terms = chunks * 3,
        initial = new Float32Array(terms + 4),
        expected = [0, 0, 0, 0];
    for (let i = 0; i < chunks; i++)
        for (let c = 0; c < 3; c++) {
            const value = ((i % 13) - 6) / 32 + c / 8;
            initial[i * 3 + c] = value;
            expected[c + 1] += value;
        }
    expected[0] = expected[1] + expected[2] + expected[3];
    const root = tgpu.initFromDevice({ device });
    const bindings = tgpu.bindGroupLayout({
        memory: { storage: d.arrayOf(d.f32), access: "mutable" },
        counters: { storage: d.arrayOf(d.u32), access: "mutable" },
    });
    const memory = device.createBuffer({
        size: initial.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(memory, 0, initial);
    const counters = device.createBuffer({
        size: 12,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(counters, 0, new Uint32Array([0, 0, 5]));
    const group = root.createBindGroup(bindings, { memory, counters });
    const kernels = fused
        ? [{ kernel: lossFinish(chunks, 0, terms, bindings.$), groups: 1 }]
        : [
              {
                  kernel: reduction(
                      3,
                      1,
                      chunks,
                      "sum+=bound.memory[index*3u+channel];",
                      `bound.memory[${terms + 1}u+channel]=value;`,
                      bindings.$,
                  ),
                  groups: 3,
              },
              {
                  kernel: rawCompute(
                      `{if(id.x==0u){bound.memory[${terms}u]=bound.memory[${terms + 1}u]+bound.memory[${terms + 2}u]+bound.memory[${terms + 3}u];}}`,
                  ).$uses({ bound: bindings.$ }),
                  groups: 1,
              },
              {
                  kernel: rawCompute(
                      "{if(id.x==0u){bound.counters[2]=min(bound.counters[2]+1u,2147483647u);}}",
                  ).$uses({ bound: bindings.$ }),
                  groups: 1,
              },
          ];
    const stages = kernels.map((s) => ({
        ...s,
        pipeline: root.createComputePipeline({ compute: s.kernel }),
    }));
    function encode(encoder: GPUCommandEncoder) {
        for (const s of stages)
            s.pipeline.with(bindings, group).with(encoder).dispatchWorkgroups(s.groups);
    }
    async function parity() {
        const e = device.createCommandEncoder();
        encode(e);
        const read = device.createBuffer({
            size: 20,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        e.copyBufferToBuffer(memory, terms * 4, read, 0, 16);
        e.copyBufferToBuffer(counters, 8, read, 16, 4);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const range = read.getMappedRange();
        const actual = new Float32Array(range, 0, 4),
            step = new Uint32Array(range, 16, 1)[0];
        const errors = expected.map((v, i) => Math.abs(actual[i] - v) / Math.max(1, Math.abs(v)));
        errors.push(Math.abs(step - 6));
        read.unmap();
        read.destroy();
        return errors;
    }
    return {
        encode,
        parity,
        destroy() {
            memory.destroy();
            counters.destroy();
            root.destroy();
        },
    };
}
