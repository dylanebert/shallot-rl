import * as d from "typegpu/data";
import type { PPO } from "./ppo";
import { LOSS_METRICS, trainingLosses } from "./ppo-metrics";
import { CARTPOLE, type Environment, type Task } from "./task";

export function kernel(device: GPUDevice, buffers: GPUBuffer[], code: string, count: number) {
    const module = device.createShaderModule({
        code: `${buffers.map((_, i) => `@group(0) @binding(${i}) var<storage,read_write> b${i}:array<u32>;`).join("\n")}
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let i=id.x; ${code} }`,
    });
    const pipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module, entryPoint: "main" },
    });
    const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return (e: GPUCommandEncoder) => {
        const pass = e.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(count / 64));
        pass.end();
    };
}

/** Brax's stochastic evaluator: 128 independent worlds, one full episode each.
 * Episode returns, lengths and the learner's loss metrics share one readback
 * after the task's episode length.
 */
export class Evaluator {
    readonly env: Environment;
    private readonly buffers: GPUBuffer[] = [];
    private readonly prepare;
    private readonly act;
    private readonly sum;
    private readonly advance;
    private readonly inference;
    private readonly read: GPUBuffer;
    private readonly returns: GPUBuffer;
    private readonly state: GPUBuffer;
    private readonly active: GPUBuffer;
    private readonly resetActive;
    constructor(
        private readonly ppo: PPO,
        readonly seed: number,
        readonly task: Task = CARTPOLE,
        readonly rewardHorizon?: number,
    ) {
        const device = ppo.device;
        const o = task.observations,
            a = task.actions,
            f = 4 * a + 1;
        if (ppo.shape.observations !== o || ppo.shape.actions !== a)
            throw new Error("Evaluator task does not match policy");
        this.env = task.create(device, 128);
        const r = d.sizeOf(this.env.resultSchema) / 4;
        const buffer = (size: number) => {
            const b = device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            });
            this.buffers.push(b);
            return b;
        };
        const obs = buffer(128 * o * 4),
            noise = buffer(128 * a * 4),
            out = buffer(128 * f * 4);
        this.returns = buffer(256 * 4);
        this.state = buffer(4);
        this.active = buffer(128 * 4);
        this.resetActive = kernel(device, [this.active], "if(i<128u){b0[i]=1u;}", 128);
        this.inference = ppo.createInference(128, obs, noise, out);
        this.prepare = kernel(
            device,
            [this.env.results, obs, noise, this.state],
            `
        if(i>=128u){return;} for(var j=0u;j<${o}u;j++){b1[i*${o}u+j]=b0[i*${r}u+j];}
        for(var j=0u;j<${a}u;j++){
        var x=((i*${a}u+j+1u)*0x9e3779b9u) ^ b3[0] ^ ${seed >>> 0}u;
        x=(x^(x>>16u))*0x7feb352du; x=(x^(x>>15u))*0x846ca68bu; x=x^(x>>16u);
        let u=(f32(x>>8u)+0.5)/16777216.0;
        x=(x^(x>>16u))*0x7feb352du; x=(x^(x>>15u))*0x846ca68bu; x=x^(x>>16u);
        let v=(f32(x>>8u)+0.5)/16777216.0;
        b2[i*${a}u+j]=bitcast<u32>(sqrt(-2.0*log(u))*cos(6.28318530718*v));}`,
            128,
        );
        this.act = kernel(
            device,
            [out, this.env.actions],
            `if(i<128u){for(var j=0u;j<${a}u;j++){b1[i*${a}u+j]=b0[i*${f}u+j];}}`,
            128,
        );
        this.sum = kernel(
            device,
            [this.env.results, this.returns, this.active],
            `if(i<128u && b2[i]!=0u){b1[i]=bitcast<u32>(bitcast<f32>(b1[i])+bitcast<f32>(b0[i*${r}u+${2 * o}u])); b1[128u+i]++; if(b0[i*${r}u+${2 * o + 1}u]!=0u || b0[i*${r}u+${2 * o + 2}u]!=0u){b2[i]=0u;}}`,
            128,
        );
        this.advance = kernel(device, [this.state], "b0[0]++;", 1);
        this.read = device.createBuffer({
            size: 1024 + LOSS_METRICS.length * 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
    }
    async run(index: number, record?: (encoder: GPUCommandEncoder) => void) {
        const device = this.ppo.device;
        this.env.reset((this.seed + index * 0x9e3779b9) >>> 0);
        device.queue.writeBuffer(this.state, 0, new Uint32Array([index * this.task.episodeLength]));
        const e = device.createCommandEncoder();
        e.clearBuffer(this.returns);
        this.resetActive(e);
        for (let step = 0; step < this.task.episodeLength; step++) {
            this.prepare(e);
            this.inference.encode(e);
            this.act(e);
            this.env.encode(e);
            record?.(e);
            this.sum(e);
            this.advance(e);
        }
        e.copyBufferToBuffer(this.returns, 0, this.read, 0, 1024);
        e.copyBufferToBuffer(
            this.ppo.memory,
            this.ppo.layout.metrics * 4,
            this.read,
            1024,
            LOSS_METRICS.length * 4,
        );
        device.queue.submit([e.finish()]);
        await this.read.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(this.read.getMappedRange());
        const reward = values.subarray(0, 128).reduce((a, b) => a + b, 0) / 128;
        const lengths = new Uint32Array(values.buffer, 512, 128);
        const rewardPerStep = this.rewardHorizon
            ? reward / this.rewardHorizon
            : values
                  .subarray(0, 128)
                  .reduce((sum, value, i) => sum + value / Math.max(lengths[i], 1), 0) / 128;
        const losses = trainingLosses(values.subarray(256));
        this.read.unmap();
        return { episodeReward: reward, rewardPerStep, losses };
    }
    dispose() {
        this.env.dispose();
        this.read.destroy();
        for (const b of this.buffers) b.destroy();
    }
}
