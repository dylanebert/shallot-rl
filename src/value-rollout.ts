import type { Task } from "./task";

/** One shard contains one unroll's [world, time, value observation], followed by
 * each world's bootstrap observation. Sharding keeps the binding size bounded. */
export class ValueRollout {
    readonly shards: GPUBuffer[];
    private readonly step: GPUBuffer;
    private readonly pipeline: GPUComputePipeline;
    private readonly groups: GPUBindGroup[];

    constructor(
        private readonly device: GPUDevice,
        results: GPUBuffer,
        readonly worlds: number,
        readonly steps: number,
        unrolls: number,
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
        const bytes = worlds * (steps + 1) * size * 4;
        this.shards = Array.from({ length: unrolls }, () =>
            device.createBuffer({
                size: bytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            }),
        );
        this.groups = this.shards.flatMap((buffer) =>
            Array.from({ length: steps + 1 }, (_, t) =>
                device.createBindGroup({
                    layout: this.pipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: results } },
                        { binding: 1, resource: { buffer } },
                        {
                            binding: 2,
                            resource: { buffer: this.step, offset: t * alignment, size: 4 },
                        },
                    ],
                }),
            ),
        );
    }

    encode(e: GPUCommandEncoder, unroll: number, time: number) {
        const pass = e.beginComputePass({ label: "capture value observation" });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.groups[unroll * (this.steps + 1) + time]);
        pass.dispatchWorkgroups(Math.ceil((this.worlds * this.space.size) / 64));
        pass.end();
    }

    async read(): Promise<Float32Array[]> {
        const staging = this.device.createBuffer({
            size: this.shards[0].size,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        try {
            const values: Float32Array[] = [];
            for (const shard of this.shards) {
                const e = this.device.createCommandEncoder();
                e.copyBufferToBuffer(shard, 0, staging, 0, shard.size);
                this.device.queue.submit([e.finish()]);
                await staging.mapAsync(GPUMapMode.READ);
                values.push(new Float32Array(staging.getMappedRange().slice(0)));
                staging.unmap();
            }
            return values;
        } finally {
            staging.destroy();
        }
    }

    dispose() {
        this.step.destroy();
        for (const b of this.shards) b.destroy();
    }
}
