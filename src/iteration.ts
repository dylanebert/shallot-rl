import * as d from "typegpu/data";
import type { Learner, Parameters } from "./learner";
import { PPO, PPO_DEFAULTS, type PPOShape } from "./ppo";
import { CARTPOLE, type Environment, encodeStep, type Task } from "./task";
import { ValueRollout } from "./value-rollout";
import { BatchReadback, DeviceRolloutBatch, WebGPULearner } from "./webgpu-learner";

export const ITERATION_SHAPE = { ...PPO_DEFAULTS, observations: 5, actions: 1 };
export function iterationShape(task: Task) {
    return {
        ...ITERATION_SHAPE,
        observations: task.observations,
        actions: task.actions,
        ...(task.valueObservation ? { valueObservations: task.valueObservation.size } : {}),
    };
}

// Policy/environment coupling and seeded device draws.
// Integer hash streams are reproducible on one device, not JAX-key compatible.
export const PPO_RANDOM_WGSL = `
fn hash(x0:u32)->u32 { var x=x0; x=(x^(x>>16u))*0x7feb352du; x=(x^(x>>15u))*0x846ca68bu; return x^(x>>16u); }
fn uniform(x:u32)->f32 { return (f32(hash(x)>>8u)+0.5)/16777216.0; }
fn gaussian(x:u32)->f32 { return sqrt(-2.0*log(uniform(x)))*cos(6.28318530718*uniform(x^0xa511e9b3u)); }
`;
export class Iteration {
    readonly ppo: PPO;
    readonly env: Environment;
    private readonly buffers: GPUBuffer[] = [];
    private readonly steps: ((
        e: GPUCommandEncoder,
        record?: (e: GPUCommandEncoder) => void,
    ) => void)[] = [];
    private readonly draws;
    private readonly initialize;
    private readonly state: GPUBuffer;
    readonly valueRollout?: ValueRollout;
    constructor(
        readonly device: GPUDevice,
        readonly seed = 42,
        metrics = true,
        readonly task: Task = CARTPOLE,
        worlds = 2048,
        shape: PPOShape = iterationShape(task),
    ) {
        const unroll = shape.steps;
        const chunks = shape.trajectories / worlds;
        if (!Number.isInteger(chunks)) throw new Error("Rollout requires whole world batches");
        const o = task.observations,
            a = task.actions,
            s = o + a + 4,
            f = 4 * a + 1;
        this.env = task.create(device, worlds);
        const r = d.sizeOf(this.env.resultSchema) / 4;
        if (task.valueObservation) {
            this.valueRollout = new ValueRollout(
                device,
                this.env.results,
                worlds,
                unroll,
                chunks,
                task.valueObservation,
                2 * o + 1,
            );
        }
        const p = (this.ppo = new PPO(device, shape, metrics, this.valueRollout));
        this.webgpu = new WebGPULearner(p);
        const buffer = (size: number) => {
            const b = device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.buffers.push(b);
            return b;
        };
        const observations = buffer(worlds * o * 4);
        const actionNoise = buffer(worlds * a * 4);
        const results = buffer(worlds * f * 4);
        const state = (this.state = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        }));
        this.buffers.push(state);
        const key = device.createBuffer({
            size: 8,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.buffers.push(key);
        this.readback = new BatchReadback(this.ppo, key);
        device.queue.writeBuffer(state, 0, new Uint32Array([seed, 0, 0, 0]));
        const kernel = (buffers: GPUBuffer[], code: string, count: number) => {
            const module = device.createShaderModule({
                code: `${PPO_RANDOM_WGSL}\n${buffers.map((_, i) => `@group(0) @binding(${i}) var<storage,read_write> b${i}:array<u32>;`).join("\n")}\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let i=id.x+id.y*4194240u; ${code} }`,
            });
            const pipeline = device.createComputePipeline({
                layout: "auto",
                compute: { module, entryPoint: "main" },
            });
            const group = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: buffers.map((b, binding) => ({ binding, resource: { buffer: b } })),
            });
            return (
                encoder: GPUCommandEncoder,
                timestampWrites?: GPUComputePassTimestampWrites,
            ) => {
                const pass = encoder.beginComputePass({ timestampWrites });
                pass.setPipeline(pipeline);
                pass.setBindGroup(0, group);
                const groups = Math.ceil(count / 64);
                pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
                pass.end();
            };
        };
        // Layout cache layers retain each parameter's Flax [input, output] span.
        const layers = [...p.layout.p.layers, ...p.layout.v.layers];
        this.initialize = kernel(
            [p.memory],
            `if(i>=${p.layout.parameters}u){return;} var value=0.0; ${layers.map((l) => `if(i>=${l.weight}u && i<${l.weight + l.input * l.width}u){value=(2.0*uniform(i^${seed}u)-1.0)*${Math.sqrt(3 / l.input)};}`).join("\n")} b0[i]=bitcast<u32>(value);`,
            p.layout.parameters,
        );
        const noiseCount = shape.epochs * shape.trajectories * unroll * a;
        const noise = kernel(
            [p.noise, state],
            `if(i>=${noiseCount}u){return;} b0[i]=bitcast<u32>(gaussian(i^hash(b1[0]+b1[1]*0x9e3779b9u)));`,
            noiseCount,
        );
        const permutation = kernel(
            [p.permutation, state],
            `if(i>=${shape.epochs}u){return;} let base=i*${shape.trajectories}u; for(var j=0u;j<${shape.trajectories}u;j++){b0[base+j]=j;} for(var j=${shape.trajectories - 1}u;j>0u;j--){let k=min(u32(uniform(hash(b1[0]^b1[1])^hash(i)^j)*f32(j+1u)),j);let x=b0[base+j];b0[base+j]=b0[base+k];b0[base+k]=x;}`,
            shape.epochs,
        );
        const advance = kernel([state], "if(i==0u){b0[1]++;}", 1);
        this.draws = (
            e: GPUCommandEncoder,
            timestamps?: (
                stage: string,
                batch: number,
            ) => GPUComputePassTimestampWrites | undefined,
        ) => {
            noise(e, timestamps?.("random/entropy", 0));
            permutation(e, timestamps?.("random/permutation", 0));
            // A native learner draws its own entropy noise from the same state.
            e.copyBufferToBuffer(state, 0, key, 0, 8);
            advance(e, timestamps?.("random/advance", 0));
        };
        const infer = p.createInference(worlds, observations, actionNoise, results);
        for (let step = 0; step < chunks * unroll; step++) {
            const outer = Math.floor(step / unroll),
                time = step % unroll;
            const prepare = kernel(
                [this.env.results, observations, actionNoise, state],
                `if(i>=${worlds}u){return;} for(var j=0u;j<${o}u;j++){b1[i*${o}u+j]=b0[i*${r}u+j];} for(var j=0u;j<${a}u;j++){b2[i*${a}u+j]=bitcast<u32>(gaussian(hash(b3[0]^b3[1])^hash(i*${a}u+j)^${step}u));}`,
                worlds,
            );
            const before = kernel(
                [observations, results, this.env.actions, p.rollout, state],
                `if(i>=${worlds}u){return;} let sample=((${outer}u*${worlds}u+i)*${unroll}u+${time}u); let row=sample*${s}u;for(var j=0u;j<${o}u;j++){b3[row+j]=b0[i*${o}u+j];} for(var j=0u;j<${a}u;j++){b3[row+${o}u+j]=b1[i*${f}u+${a}u+j]; b2[i*${a}u+j]=b1[i*${f}u+j]; if(b4[2]!=0u){b3[${p.layout.oldDistribution}u+sample*${2 * a}u+j]=b1[i*${f}u+${2 * a + 1}u+j];b3[${p.layout.oldDistribution}u+sample*${2 * a}u+${a}u+j]=b1[i*${f}u+${3 * a + 1}u+j];}} b3[row+${o + a}u]=b1[i*${f}u+${2 * a}u];`,
                worlds,
            );
            const after = kernel(
                [this.env.results, p.rollout],
                `if(i>=${worlds}u){return;} let row=((${outer}u*${worlds}u+i)*${unroll}u+${time}u)*${s}u;b1[row+${o + a + 1}u]=b0[i*${r}u+${2 * o}u];b1[row+${o + a + 2}u]=bitcast<u32>(1.0-f32(b0[i*${r}u+${2 * o + 1}u]));b1[row+${o + a + 3}u]=bitcast<u32>(f32(b0[i*${r}u+${2 * o + 2}u])); ${time === unroll - 1 ? `for(var j=0u;j<${o}u;j++){b1[${p.layout.terminal}u+(${outer}u*${worlds}u+i)*${o}u+j]=b0[i*${r}u+j];}` : ""}`,
                worlds,
            );
            this.steps.push((e, record) => {
                this.valueRollout?.encode(e, outer, time);
                prepare(e);
                infer.encode(e);
                before(e);
                encodeStep(this.env, e, record);
                after(e);
                if (time === unroll - 1) this.valueRollout?.encode(e, outer, unroll);
            });
        }
    }
    // A nonzero iteration reconstructs RNG/reset streams for diagnostic
    // checkpoint continuation; the caller restores learner buffers separately.
    reset(iteration = 0) {
        this.env.reset((this.seed + Math.imul(iteration, 0x9e3779b9)) >>> 0);
        this.device.queue.writeBuffer(
            this.state,
            0,
            new Uint32Array([this.seed, iteration, Number(this.ppo.metrics), 0]),
        );
        const e = this.device.createCommandEncoder();
        this.initialize(e);
        this.device.queue.submit([e.finish()]);
    }
    encodeRollout(
        e: GPUCommandEncoder,
        first = 0,
        end = this.steps.length,
        record?: (e: GPUCommandEncoder) => void,
    ) {
        for (const step of this.steps.slice(first, end)) step(e, record);
    }
    encodeUpdate(
        e: GPUCommandEncoder,
        first = 0,
        end = 512,
        timestamps?: (stage: string, batch: number) => GPUComputePassTimestampWrites | undefined,
    ) {
        if (first === 0) this.draws(e, timestamps);
        this.ppo.encodeUpdate(e, first, end, timestamps);
    }
    readonly webgpu: WebGPULearner;
    async learn(learner: Learner = this.webgpu) {
        const e = this.device.createCommandEncoder();
        this.draws(e);
        this.device.queue.submit([e.finish()]);
        const batch = new DeviceRolloutBatch(this.ppo, this.readback, this.valueRollout);
        let parameters: Parameters;
        try {
            parameters = await learner.update(batch);
        } finally {
            await batch.release();
        }
        await this.webgpu.apply(parameters);
    }
    private readonly readback: BatchReadback;
    dispose() {
        this.valueRollout?.dispose();
        this.readback.dispose();
        this.ppo.dispose();
        this.env.dispose();
        for (const b of this.buffers) b.destroy();
    }
}
