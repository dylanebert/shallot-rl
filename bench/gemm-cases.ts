import tgpu from "typegpu";
import * as d from "typegpu/data";
import { matmul, rawCompute, reduction } from "../src/ppo-kernels";
import { packedMatmul } from "../src/ppo-packed";
import type { PackedTile } from "../src/ppo-tiles";

export const gemmCases = [
    ...[256, 32].flatMap((width) => [
        { name: `${width}/forward/hidden`, m: 30720, n: width, k: width },
        { name: `${width}/forward/first`, m: 30720, n: width, k: 5 },
        { name: `${width}/forward/last`, m: 30720, n: width === 256 ? 1 : 2, k: width },
        { name: `${width}/delta/hidden`, m: 30720, n: width, k: width, transposeRight: true },
        {
            name: `${width}/delta/last`,
            m: 30720,
            n: width,
            k: width === 256 ? 1 : 2,
            transposeRight: true,
        },
        { name: `${width}/weight/hidden`, m: width, n: width, k: 30720, transposeLeft: true },
        { name: `${width}/weight/first`, m: 5, n: width, k: 30720, transposeLeft: true },
        {
            name: `${width}/weight/last`,
            m: width,
            n: width === 256 ? 1 : 2,
            k: 30720,
            transposeLeft: true,
        },
    ]),
    { name: "256/forward/bootstrap", m: 31744, n: 256, k: 256 },
    { name: "ragged/weight", m: 36, n: 40, k: 20, transposeLeft: true },
];
export type GemmCase = (typeof gemmCases)[number] & {
    transposeLeft?: boolean;
    transposeRight?: boolean;
};

/** Exact binary-fraction inputs give an independent float64 separable oracle. */
export function gemmFixture(device: GPUDevice, shape: GemmCase, fused: boolean, tile?: PackedTile) {
    const { m, n, k, transposeLeft: tl, transposeRight: tr } = shape;
    const root = tgpu.initFromDevice({ device });
    const scalar = tgpu.bindGroupLayout({
        memory: { storage: d.arrayOf(d.f32), access: "mutable" },
    });
    const packed = tgpu.bindGroupLayout({
        memory: { storage: d.arrayOf(d.vec4f), access: "mutable" },
    });
    let size = 0;
    const reserve = (length: number) => {
        const offset = size;
        size += Math.ceil(length / 4) * 4;
        return offset;
    };
    const a = reserve(m * k),
        b = reserve(k * n),
        c = reserve(m * n),
        bias = reserve(n);
    const split = tl ? 512 : k,
        splits = Math.ceil(k / split);
    const stride = m * n + (tl && fused ? n : 0);
    const scratch = reserve(splits * stride),
        chunks = Math.ceil(k / 1024),
        partial = reserve(chunks * n);
    const input = new Float32Array(size);
    for (let row = 0; row < m; row++)
        for (let inner = 0; inner < k; inner++)
            input[a + (tl ? inner * m + row : row * k + inner)] =
                ((row % 7) - 3) / 16 + ((inner % 5) - 2) / 32;
    for (let inner = 0; inner < k; inner++)
        for (let col = 0; col < n; col++)
            input[b + (tr ? col * k + inner : inner * n + col)] =
                ((inner % 3) - 1) / 32 + ((col % 11) - 5) / 16;
    const memory = device.createBuffer({
        size: size * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(memory, 0, input);
    const sg = root.createBindGroup(scalar, { memory }),
        pg = root.createBindGroup(packed, { memory });
    const stages: {
        pipeline: ReturnType<typeof root.createComputePipeline>;
        packed: boolean;
        groups: number;
    }[] = [];
    const add = (kernel: ReturnType<typeof rawCompute>, count: number, isPacked = false) =>
        stages.push({
            pipeline: root.createComputePipeline({ compute: kernel }),
            packed: isPacked,
            groups: count,
        });
    const target = tl ? scratch : c;
    const biasStore =
        tl && fused ? `bound.memory[${scratch}u+part*${stride}u+${m * n}u+col]=value;` : undefined;
    if (m % 4 === 0 && n % 4 === 0 && k % 4 === 0) {
        const mm = packedMatmul({
            tile,
            m,
            n,
            k,
            split,
            bound: packed.$,
            leftOffset: a,
            leftStride: tl ? m : k,
            rightOffset: b,
            rightStride: tr ? k : n,
            transposeLeft: tl,
            transposeRight: tr,
            store: `bound.memory[(${target}u+part*${stride}u+row*${n}u+col)/4u]=value;`,
            biasStore: biasStore
                ? `bound.memory[(${scratch}u+part*${stride}u+${m * n}u+col)/4u]=value;`
                : undefined,
        });
        add(mm.kernel, mm.count / 128, true);
    } else {
        const mm = matmul({
            m,
            n,
            k,
            split,
            bound: scalar.$,
            transposeLeft: tl,
            transposeRight: tr,
            left: (row, inner) =>
                `bound.memory[${a}u+${tl ? `${inner}*${m}u+${row}` : `${row}*${k}u+${inner}`}]`,
            right: (inner, col) =>
                `bound.memory[${b}u+${tr ? `${col}*${k}u+${inner}` : `${inner}*${n}u+${col}`}]`,
            store: `bound.memory[${target}u+part*${stride}u+row*${n}u+col]=value;`,
            biasStore,
        });
        add(mm.kernel, mm.count / 128);
    }
    if (tl) {
        const outputs = m * n + (fused ? n : 0);
        const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
        add(
            rawCompute(`{let local=id.x%128u;let lane=local%8u;let output=(id.x/128u)*16u+local/8u;var sum=0.0;
            if(output<${outputs}u){for(var s=lane;s<${splits}u;s+=8u){sum+=bound.memory[${scratch}u+s*${stride}u+output];}}
            tree[local]=sum;workgroupBarrier();for(var s=4u;s>0u;s/=2u){if(lane<s){tree[local]+=tree[local+s];}workgroupBarrier();}
            if(lane==0u&&output<${outputs}u){if(output<${m * n}u){bound.memory[${c}u+output]=tree[local];}else{bound.memory[${bias}u+output-${m * n}u]=tree[local];}}}`).$uses(
                { tree, bound: scalar.$ },
            ),
            Math.ceil(outputs / 16),
        );
        if (!fused) {
            add(
                reduction(
                    n,
                    chunks,
                    1024,
                    `if(index<${k}u){sum+=bound.memory[${b}u+index*${n}u+channel];}`,
                    `bound.memory[${partial}u+chunk*${n}u+channel]=value;`,
                    scalar.$,
                ),
                n * chunks,
            );
            add(
                reduction(
                    n,
                    1,
                    chunks,
                    `sum+=bound.memory[${partial}u+index*${n}u+channel];`,
                    `bound.memory[${bias}u+channel]=value;`,
                    scalar.$,
                ),
                n,
            );
        }
    }
    function encode(encoder: GPUCommandEncoder) {
        for (const stage of stages)
            (stage.packed ? stage.pipeline.with(packed, pg) : stage.pipeline.with(scalar, sg))
                .with(encoder)
                .dispatchWorkgroups(stage.groups);
    }
    async function parity() {
        const encoder = device.createCommandEncoder();
        encode(encoder);
        const read = device.createBuffer({
            size: (m * n + n) * 4,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        encoder.copyBufferToBuffer(memory, c * 4, read, 0, m * n * 4);
        encoder.copyBufferToBuffer(memory, bias * 4, read, m * n * 4, n * 4);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const result = new Float32Array(read.getMappedRange());
        let sumY = 0,
            sumZ = 0,
            sumYZ = 0;
        for (let inner = 0; inner < k; inner++) {
            const y = ((inner % 5) - 2) / 32,
                z = ((inner % 3) - 1) / 32;
            sumY += y;
            sumZ += z;
            sumYZ += y * z;
        }
        let error = 0,
            largest = 0,
            biasError = 0;
        for (let row = 0; row < m; row++)
            for (let col = 0; col < n; col++) {
                const x = ((row % 7) - 3) / 16,
                    w = ((col % 11) - 5) / 16;
                const expected = x * sumZ + k * x * w + sumYZ + w * sumY;
                error = Math.max(error, Math.abs(result[row * n + col] - expected));
                largest = Math.max(largest, Math.abs(expected));
            }
        if (tl)
            for (let col = 0; col < n; col++)
                biasError = Math.max(
                    biasError,
                    Math.abs(result[m * n + col] - (sumZ + (k * ((col % 11) - 5)) / 16)),
                );
        read.unmap();
        read.destroy();
        return { relative: error / Math.max(largest, 1e-20), biasError };
    }
    return {
        encode,
        parity,
        destroy() {
            memory.destroy();
            root.destroy();
        },
    };
}
