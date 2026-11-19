import type { Task } from "./task";

/** One shard contains one unroll's [world, time, value observation], followed by
 * each world's bootstrap observation. Sharding keeps the binding size bounded. */
export class ValueRollout {
    readonly buffer: GPUBuffer;
    private readonly shardBytes: number;
    private readonly shardStride: number;
    private readonly step: GPUBuffer;
    private readonly pipeline: GPUComputePipeline;
    private readonly groups: GPUBindGroup[];

    constructor(
        private readonly device: GPUDevice,
        results: GPUBuffer,
        readonly worlds: number,
        readonly steps: number,
        readonly unrolls: number,
        readonly space: NonNullable<Task["valueObservation"]>,
        terminatedOffset: number,
    ) {
        const stride = results.size / (4 * worlds);
        const { size, offset, final } = space;
        const module = device.createShaderModule({
            code: /* wgsl */ `
@group(0) @binding(0) var<storage, read> result:array<u32>;
@group(0) @binding(1) var<storage, read_write> output:array<u32>;
@group(0) @binding(2) var<uniform> time:u32;
@compute @workgroup_size(64) fn capture(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;if(i>=${worlds * size}u){return;}
    let world=i/${size}u;let lane=i%${size}u;let row=world*${stride}u;
    if(time<${steps}u){output[(world*${steps}u+time)*${size}u+lane]=result[row+${offset}u+lane];}
    else {
        let timeout=result[row+${terminatedOffset + 1}u]!=0u&&result[row+${terminatedOffset}u]==0u;
        output[${worlds * steps * size}u+i]=result[row+select(${offset}u,${final}u,timeout)+lane];
    }
}`,
        });
        this.pipeline = device.createComputePipeline({
            layout: "auto",
            compute: { module, entryPoint: "capture" },
        });
        // Dynamic time index cannot use the default 256-byte uniform offset for a
        // packed u32 table. A small immutable uniform per time keeps replayable passes.
        const alignment = device.limits.minUniformBufferOffsetAlignment;
        this.step = device.createBuffer({
            size: alignment * (steps + 1),
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const times = new Uint32Array((alignment / 4) * (steps + 1));
        for (let t = 0; t <= steps; t++) times[(t * alignment) / 4] = t;
        device.queue.writeBuffer(this.step, 0, times);
        const bytes = (this.shardBytes = worlds * (steps + 1) * size * 4);
        const storageAlignment = device.limits.minStorageBufferOffsetAlignment;
        const strideBytes = (this.shardStride =
            Math.ceil(bytes / storageAlignment) * storageAlignment);
        this.buffer = device.createBuffer({
            size: (unrolls - 1) * strideBytes + bytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.groups = Array.from({ length: unrolls }, (_, i) => i).flatMap((unroll) =>
            Array.from({ length: steps + 1 }, (_, t) =>
                device.createBindGroup({
                    layout: this.pipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: results } },
                        {
                            binding: 1,
                            resource: {
                                buffer: this.buffer,
                                offset: unroll * strideBytes,
                                size: bytes,
                            },
                        },
                        {
                            binding: 2,
                            resource: { buffer: this.step, offset: t * alignment, size: 4 },
                        },
                    ],
                }),
            ),
        );
    }

    get strideFloats() {
        return this.shardStride / 4;
    }

    encode(e: GPUCommandEncoder, unroll: number, time: number) {
        const pass = e.beginComputePass({ label: "capture value observation" });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.groups[unroll * (this.steps + 1) + time]);
        pass.dispatchWorkgroups(Math.ceil((this.worlds * this.space.size) / 64));
        pass.end();
    }

    private staging?: GPUBuffer;
    private mapped?: Promise<Float32Array[]>;
    /** Views of one persistent staging buffer holding every shard, cached until release().
     * A fresh mappable buffer per read cost 30-60 ms of Go1's 85 MB crossing on the A10G. */
    read(): Promise<Float32Array[]> {
        this.mapped ??= (async () => {
            const size = this.buffer.size;
            this.staging ??= this.device.createBuffer({
                size,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
            const staging = this.staging;
            const e = this.device.createCommandEncoder();
            e.copyBufferToBuffer(this.buffer, 0, staging, 0, size);
            this.device.queue.submit([e.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const data = staging.getMappedRange();
            return Array.from(
                { length: this.unrolls },
                (_, unroll) =>
                    new Float32Array(data, unroll * this.shardStride, this.shardBytes / 4),
            );
        })();
        return this.mapped;
    }

    /** Unmaps a read, detaching its views. */
    async release() {
        if (!this.mapped) return;
        await this.mapped;
        this.staging?.unmap();
        this.mapped = undefined;
    }

    dispose() {
        this.staging?.destroy();
        this.step.destroy();
        this.buffer.destroy();
    }
}
