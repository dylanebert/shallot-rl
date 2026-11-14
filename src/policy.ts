import type { Environment } from "./task";

/** Stateless seeded random actions, or a sinusoidal force schedule, on the device. */
export class RunPolicy {
    private readonly pipeline: GPUComputePipeline;
    private readonly group: GPUBindGroup;
    private readonly params: GPUBuffer;
    constructor(
        private readonly env: Environment,
        readonly name: string,
        seed: number,
    ) {
        if (name !== "random" && name !== "scripted")
            throw new Error("Policy must be random or scripted");
        this.params = env.device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        env.device.queue.writeBuffer(
            this.params,
            0,
            new Uint32Array([0, seed, env.actions.size / 4, 0]),
        );
        this.pipeline = env.device.createComputePipeline({
            layout: "auto",
            compute: {
                entryPoint: "main",
                module: env.device.createShaderModule({
                    code: `
            @group(0) @binding(0) var<storage, read_write> actions: array<f32>;
            @group(0) @binding(1) var<uniform> params: vec4u;
            fn hash(input: u32) -> u32 {
                var x = input;
                x = (x ^ (x >> 16u)) * 0x7feb352du;
                x = (x ^ (x >> 15u)) * 0x846ca68bu;
                return x ^ (x >> 16u);
            }
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
                if (id.x >= params.z) { return; }
                actions[id.x] = ${name === "random" ? "f32(hash(params.y ^ hash(id.x + 1u) ^ hash(params.x)) >> 8u) / 8388608.0 - 1.0" : "sin(f32(params.x) * 0.03)"};
            }`,
                }),
            },
        });
        this.group = env.device.createBindGroup({
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: env.actions } },
                { binding: 1, resource: { buffer: this.params } },
            ],
        });
    }
    encode(encoder: GPUCommandEncoder, step: number): void {
        this.env.device.queue.writeBuffer(this.params, 0, new Uint32Array([step]));
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.group);
        pass.dispatchWorkgroups(Math.ceil(this.env.actions.size / 4 / 64));
        pass.end();
    }
    dispose(): void {
        this.params.destroy();
    }
}
