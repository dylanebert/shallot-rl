import { CartpoleBalance } from "./cartpole";
import { PPO, PPO_DEFAULTS } from "./ppo";

export const ITERATION_SHAPE = { ...PPO_DEFAULTS, observations: 5, actions: 1 };

// Policy/environment coupling and seeded device draws.
// Integer hash streams are reproducible on one device, not JAX-key compatible.
const random = `
fn hash(x0:u32)->u32 { var x=x0; x=(x^(x>>16u))*0x7feb352du; x=(x^(x>>15u))*0x846ca68bu; return x^(x>>16u); }
fn uniform(x:u32)->f32 { return (f32(hash(x)>>8u)+0.5)/16777216.0; }
fn gaussian(x:u32)->f32 { return sqrt(-2.0*log(uniform(x)))*cos(6.28318530718*uniform(x^0xa511e9b3u)); }
`;
export class Iteration {
    readonly ppo: PPO;
    readonly env: CartpoleBalance;
    private readonly buffers: GPUBuffer[] = [];
    private readonly steps: ((e: GPUCommandEncoder) => void)[] = [];
    private readonly draws;
    private readonly initialize;
    private readonly state: GPUBuffer;
    constructor(
        readonly device: GPUDevice,
        readonly seed = 42,
        metrics = true,
    ) {
        this.ppo = new PPO(device, ITERATION_SHAPE, metrics);
        this.env = new CartpoleBalance(device, 2048);
        const p = this.ppo;
        const buffer = (size: number) => {
            const b = device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.buffers.push(b);
            return b;
        };
        const observations = buffer(2048 * 5 * 4);
        const actionNoise = buffer(2048 * 4);
        const results = buffer(2048 * 5 * 4);
        const state = (this.state = buffer(16));
        device.queue.writeBuffer(state, 0, new Uint32Array([seed, 0, 0, 0]));
        const kernel = (buffers: GPUBuffer[], code: string, count: number) => {
            const module = device.createShaderModule({
                code: `${random}\n${buffers.map((_, i) => `@group(0) @binding(${i}) var<storage,read_write> b${i}:array<u32>;`).join("\n")}\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let i=id.x+id.y*4194240u; ${code} }`,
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
        const noiseCount = PPO_DEFAULTS.epochs * PPO_DEFAULTS.trajectories * PPO_DEFAULTS.steps;
        const noise = kernel(
            [p.noise, state],
            `if(i>=${noiseCount}u){return;} b0[i]=bitcast<u32>(gaussian(i^hash(b1[0]+b1[1]*0x9e3779b9u)));`,
            noiseCount,
        );
        const permutation = kernel(
            [p.permutation, state],
            `if(i>=16u){return;} let base=i*32768u; for(var j=0u;j<32768u;j++){b0[base+j]=j;} for(var j=32767u;j>0u;j--){let k=min(u32(uniform(hash(b1[0]^b1[1])^hash(i)^j)*f32(j+1u)),j);let x=b0[base+j];b0[base+j]=b0[base+k];b0[base+k]=x;}`,
            16,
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
            advance(e, timestamps?.("random/advance", 0));
        };
        const infer = p.createInference(2048, observations, actionNoise, results);
        for (let step = 0; step < 480; step++) {
            const outer = Math.floor(step / 30),
                time = step % 30;
            const prepare = kernel(
                [this.env.results, observations, actionNoise, state],
                `if(i>=2048u){return;} for(var j=0u;j<5u;j++){b1[i*5u+j]=b0[i*15u+j];} b2[i]=bitcast<u32>(gaussian(hash(b3[0]^b3[1])^hash(i)^${step}u));`,
                2048,
            );
            const before = kernel(
                [observations, results, this.env.actions, p.rollout, state],
                `if(i>=2048u){return;} let row=((${outer}u*2048u+i)*30u+${time}u)*10u;for(var j=0u;j<5u;j++){b3[row+j]=b0[i*5u+j];} b3[row+5u]=b1[i*5u+1u];b3[row+6u]=b1[i*5u+2u];b2[i]=b1[i*5u]; if(b4[2]!=0u){b3[${p.layout.oldDistribution}u+((${outer}u*2048u+i)*30u+${time}u)*2u]=b1[i*5u+3u];b3[${p.layout.oldDistribution}u+((${outer}u*2048u+i)*30u+${time}u)*2u+1u]=b1[i*5u+4u];}`,
                2048,
            );
            const after = kernel(
                [this.env.results, p.rollout],
                `if(i>=2048u){return;} let row=((${outer}u*2048u+i)*30u+${time}u)*10u;b1[row+7u]=b0[i*15u+10u];b1[row+8u]=bitcast<u32>(1.0-f32(b0[i*15u+11u]));b1[row+9u]=bitcast<u32>(f32(b0[i*15u+12u])); ${time === 29 ? `for(var j=0u;j<5u;j++){b1[${p.layout.terminal}u+(${outer}u*2048u+i)*5u+j]=b0[i*15u+j];}` : ""}`,
                2048,
            );
            this.steps.push((e) => {
                prepare(e);
                infer.encode(e);
                before(e);
                this.env.encode(e);
                after(e);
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
        end = 480,
        record?: (e: GPUCommandEncoder) => void,
    ) {
        for (const step of this.steps.slice(first, end)) {
            step(e);
            record?.(e);
        }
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
    dispose() {
        this.ppo.dispose();
        this.env.dispose();
        for (const b of this.buffers) b.destroy();
    }
}
