import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";
import { matmul, rawCompute, reduction } from "./ppo-kernels";
import { packedMatmul, packedRead } from "./ppo-packed";

/** Brax 0.14.2 CartpoleBalance settings. Batch size counts trajectories, not steps. */
export const PPO_DEFAULTS = {
    policy: [32, 32, 32, 32],
    value: [256, 256, 256, 256, 256],
    trajectories: 32768,
    minibatches: 32,
    epochs: 16,
    steps: 30,
} as const;
export interface PPOShape {
    observations: number;
    actions: number;
    trajectories: number;
    minibatches: number;
    epochs: number;
    steps: number;
    policy: readonly number[];
    value: readonly number[];
}

const bindings = tgpu.bindGroupLayout({
    memory: { storage: d.arrayOf(d.f32), access: "mutable" },
    rollout: { storage: d.arrayOf(d.f32), access: "readonly" },
    noise: { storage: d.arrayOf(d.f32), access: "readonly" },
    permutation: { storage: d.arrayOf(d.u32), access: "readonly" },
    counters: { storage: d.arrayOf(d.u32), access: "mutable" },
    batch: { uniform: d.vec4u },
});
const packedBindings = tgpu.bindGroupLayout({
    memory: { storage: d.arrayOf(d.vec4f), access: "mutable" },
});
const inferenceBindings = tgpu.bindGroupLayout({
    memory: { storage: d.arrayOf(d.f32), access: "mutable" },
    observations: { storage: d.arrayOf(d.f32), access: "readonly" },
    noise: { storage: d.arrayOf(d.f32), access: "readonly" },
    results: { storage: d.arrayOf(d.f32), access: "mutable" },
});
const softplus = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.max(x, 0) + std.log(1 + std.exp(-std.abs(x)));
});
const sigmoid = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return 1 / (1 + std.exp(-x));
});
// Dawn/Metal here returns NaN from tanh for large positive finite inputs.
// Float32 tanh has already rounded to +/-1 at |x|=10; bounding only the
// transcendental's argument preserves that saturation without bounding scale.
const saturatedTanh = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.tanh(std.clamp(x, -10, 10));
});
const jacobian = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return 2 * (Math.LN2 - x - softplus(-2 * x));
});
const compute = (fn: (input: { id: d.v3u }) => undefined) =>
    tgpu.computeFn({
        workgroupSize: [128],
        in: {
            id: d.builtin.globalInvocationId,
            groupId: d.builtin.workgroupId,
            localId: d.builtin.localInvocationIndex,
        },
    })(fn);

/** All offsets are floats. Dense kernels use Flax's [input, output] ordering. */
export function ppoLayout(shape: PPOShape) {
    const o = shape.observations,
        a = shape.actions;
    const n = (shape.steps * shape.trajectories) / shape.minibatches;
    const b = shape.trajectories / shape.minibatches;
    let cursor = 0,
        alignment = 1;
    const reserve = (size: number) => {
        const offset = Math.ceil(cursor / alignment) * alignment;
        cursor = offset + size;
        return offset;
    };
    const network = (hidden: readonly number[], output: number, samples: number) => {
        const sizes = [o, ...hidden, output];
        return sizes.slice(1).map((width, i) => {
            const input = sizes[i];
            return { input, width, weight: reserve(input * width), bias: reserve(width), samples };
        });
    };
    const policy = network(shape.policy, 2 * a, n);
    const value = network(shape.value, 1, n + b);
    const parameters = cursor;
    alignment = 4;
    const gradient = reserve(parameters),
        firstMoment = reserve(parameters),
        secondMoment = reserve(parameters);
    const mean = reserve(o),
        variance = reserve(o),
        deviation = reserve(o);
    const cache = (layers: typeof policy, samples: number) => {
        const input = reserve(samples * o);
        const result = layers.map((layer) => ({
            ...layer,
            pre: reserve(samples * layer.width),
            activation: reserve(samples * layer.width),
            delta: reserve(samples * layer.width),
        }));
        return { input, layers: result };
    };
    const p = cache(policy, n),
        v = cache(value, n + b);
    const returns = reserve(n),
        advantage = reserve(n),
        terms = reserve(4);
    const maxMatrix = Math.max(...[...policy, ...value].map((layer) => layer.input * layer.width));
    const sampleTerms = reserve(n * 3);
    const scratch = reserve(
        Math.max(
            maxMatrix * Math.ceil(n / 512),
            n * 3,
            Math.ceil((shape.trajectories * shape.steps) / 1024) * o,
        ),
    );
    // Rollout: sequence-major [observation..., raw_action..., old_log_prob, reward, discount, truncation].
    const row = o + a + 4;
    return {
        parameters,
        gradient,
        firstMoment,
        secondMoment,
        mean,
        variance,
        deviation,
        p,
        v,
        returns,
        advantage,
        terms,
        scratch,
        sampleTerms,
        size: Math.ceil(cursor / 4) * 4,
        n,
        b,
        row,
        terminal: shape.trajectories * shape.steps * row,
    };
}

/** Device-only learner. Caller supplies Gaussian draws and trajectory permutations.
 * encodeUpdate records a whole normalizer update and epochs*minibatches Adam steps.
 * It neither submits nor maps buffers. No environment or physics dependency.
 */
export class PPO {
    readonly layout;
    readonly memory: GPUBuffer;
    readonly rollout: GPUBuffer;
    readonly noise: GPUBuffer;
    readonly permutation: GPUBuffer;
    /** [normalizer count low, high, Adam step]. */
    readonly counters: GPUBuffer;
    private readonly root;
    private readonly groups;
    private readonly uniforms: GPUBuffer[] = [];
    private readonly dispatches: {
        pipeline: ReturnType<ReturnType<typeof tgpu.initFromDevice>["createComputePipeline"]>;
        count: number;
        name: string;
        group?: GPUBindGroup;
    }[] = [];
    private readonly normalizers: typeof this.dispatches = [];
    constructor(
        readonly device: GPUDevice,
        readonly shape: PPOShape,
    ) {
        for (const size of [
            shape.observations,
            shape.actions,
            shape.trajectories,
            shape.steps,
            shape.epochs,
            shape.minibatches,
            ...shape.policy,
            ...shape.value,
        ])
            if (!Number.isSafeInteger(size) || size <= 0)
                throw new Error("PPO dimensions must be positive integers");
        if (shape.trajectories % shape.minibatches !== 0)
            throw new Error("Minibatches must divide trajectories");
        const l = (this.layout = ppoLayout(shape));
        const { n, b, row } = l;
        const { observations: o, actions: a, steps: t, trajectories } = shape;
        this.root = tgpu.initFromDevice({ device });
        const buffer = (size: number) =>
            device.createBuffer({
                size: Math.max(4, size * 4),
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
        this.memory = buffer(l.size);
        this.rollout = buffer(l.terminal + trajectories * o);
        this.noise = buffer(shape.epochs * shape.minibatches * n * a);
        this.permutation = buffer(shape.epochs * trajectories);
        this.counters = buffer(3);
        device.queue.writeBuffer(this.memory, l.deviation * 4, new Float32Array(o).fill(1));
        this.groups = Array.from({ length: shape.epochs * shape.minibatches }, (_, batch) => {
            const uniform = device.createBuffer({
                size: 16,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            this.uniforms.push(uniform);
            device.queue.writeBuffer(
                uniform,
                0,
                new Uint32Array([
                    batch,
                    Math.floor(batch / shape.minibatches),
                    batch % shape.minibatches,
                    0,
                ]),
            );
            return this.root.createBindGroup(bindings, {
                memory: this.memory,
                rollout: this.rollout,
                noise: this.noise,
                permutation: this.permutation,
                counters: this.counters,
                batch: uniform,
            });
        });
        const addTo = (
            list: typeof this.dispatches,
            kernel: ReturnType<typeof compute> | ReturnType<typeof rawCompute>,
            count: number,
            name: string,
            group?: GPUBindGroup,
        ) => {
            const pipeline = this.root.createComputePipeline({ compute: kernel });
            this.root.unwrap(pipeline);
            list.push({ pipeline, count, name, group });
        };
        const add = (
            kernel: ReturnType<typeof compute> | ReturnType<typeof rawCompute>,
            count: number,
            name = `stage-${this.dispatches.length}`,
        ) => addTo(this.dispatches, kernel, count, name);
        const packedGroup = this.root.unwrap(
            this.root.createBindGroup(packedBindings, { memory: this.memory }),
        );
        const addPacked = (mm: ReturnType<typeof packedMatmul>, name: string) =>
            addTo(this.dispatches, mm.kernel, mm.count, name, packedGroup);
        const raw = (source: string) => rawCompute(source).$uses({ bound: bindings.$ });
        const reduce = (
            list: typeof this.dispatches,
            name: string,
            channels: number,
            length: number,
            load: string,
            store: string,
        ) => {
            const chunks = Math.ceil(length / 1024);
            addTo(
                list,
                reduction(
                    channels,
                    chunks,
                    1024,
                    `if(index < ${length}u) { ${load} }`,
                    `bound.memory[${l.scratch}u + chunk*${channels}u+channel] = value;`,
                    bindings.$,
                ),
                chunks * channels * 128,
                `${name}/partial`,
            );
            addTo(
                list,
                reduction(
                    channels,
                    1,
                    chunks,
                    `sum += bound.memory[${l.scratch}u+index*${channels}u+channel];`,
                    store,
                    bindings.$,
                ),
                channels * 128,
                `${name}/finish`,
            );
        };
        // Center both passes on the old mean; retain the old mean until M2 is merged.
        const countCode = `let oldCount=f32(bound.counters[0])+f32(bound.counters[1])*4294967296.0; let count=oldCount+${trajectories * t}.0;`;
        reduce(
            this.normalizers,
            "normalizer/mean",
            o,
            trajectories * t,
            `sum += bound.rollout[index*${row}u+channel]-bound.memory[${l.mean}u+channel];`,
            `${countCode} bound.memory[${l.deviation}u+channel]=bound.memory[${l.mean}u+channel]+value/count;`,
        );
        reduce(
            this.normalizers,
            "normalizer/variance",
            o,
            trajectories * t,
            `let x=bound.rollout[index*${row}u+channel]; sum += (x-bound.memory[${l.mean}u+channel])*(x-bound.memory[${l.deviation}u+channel]);`,
            `${countCode} let variance=bound.memory[${l.variance}u+channel]+value; bound.memory[${l.variance}u+channel]=variance; bound.memory[${l.mean}u+channel]=bound.memory[${l.deviation}u+channel]; bound.memory[${l.deviation}u+channel]=clamp(sqrt(max(variance,0.0)/count),1e-6,1e6);`,
        );
        add(
            compute(({ id }) => {
                "use gpu";
                if (id.x !== 0) return;
                const before = bindings.$.counters[0];
                const after = before + d.u32(trajectories * t);
                bindings.$.counters[0] = after;
                if (after < before) bindings.$.counters[1] += 1;
            }),
            1,
        );
        add(
            compute(({ id }) => {
                "use gpu";
                const j = id.x % d.u32(o);
                const sample = std.intdiv(id.x, d.u32(o));
                if (sample >= n + b) return;
                let sequence = std.intdiv(sample, d.u32(t));
                let time = sample % d.u32(t);
                if (sample >= n) {
                    sequence = sample - d.u32(n);
                    time = d.u32(t);
                }
                const index =
                    bindings.$.permutation[
                        bindings.$.batch.y * d.u32(trajectories) +
                            bindings.$.batch.z * d.u32(b) +
                            sequence
                    ];
                let offset = (index * d.u32(t) + time) * d.u32(row) + j;
                if (time === t) offset = d.u32(l.terminal) + index * d.u32(o) + j;
                const x =
                    (bindings.$.rollout[offset] - bindings.$.memory[d.u32(l.mean) + j]) /
                    bindings.$.memory[d.u32(l.deviation) + j];
                bindings.$.memory[d.u32(l.v.input) + id.x] = x;
                if (sample < n) bindings.$.memory[d.u32(l.p.input) + id.x] = x;
            }),
            (n + b) * o,
        );
        for (const network of [l.p, l.v]) {
            network.layers.forEach((layer, i) => {
                const inputOffset = i === 0 ? network.input : network.layers[i - 1].activation;
                const last = i === network.layers.length - 1;
                const mm = matmul({
                    bound: bindings.$,
                    m: layer.samples,
                    n: layer.width,
                    k: layer.input,
                    left: (row, k) => `bound.memory[${inputOffset}u+${row}*${layer.input}u+${k}]`,
                    right: (k, col) => `bound.memory[${layer.weight}u+${k}*${layer.width}u+${col}]`,
                    store: `let z=value+bound.memory[${layer.bias}u+col]; let index=row*${layer.width}u+col; bound.memory[${layer.pre}u+index]=z; bound.memory[${layer.activation}u+index]=${last ? "z" : "z/(1.0+exp(-z))"};`,
                });
                const name = `${network === l.p ? "policy" : "value"}/forward/${i}`;
                if (layer.samples % 4 === 0 && layer.width % 4 === 0 && layer.input % 4 === 0) {
                    addPacked(
                        packedMatmul({
                            bound: packedBindings.$,
                            m: layer.samples,
                            n: layer.width,
                            k: layer.input,
                            leftOffset: inputOffset,
                            leftStride: layer.input,
                            rightOffset: layer.weight,
                            rightStride: layer.width,
                            store: `let index=row*${layer.width}u+col;let z=value+${packedRead(layer.bias, "col")};bound.memory[(${layer.pre}u+index)/4u]=z;bound.memory[(${layer.activation}u+index)/4u]=${last ? "z" : "z/(vec4f(1.0)+exp(-z))"};`,
                        }),
                        name,
                    );
                } else add(mm.kernel, mm.count, name);
            });
        }
        const policyOut = l.p.layers[l.p.layers.length - 1];
        const valueOut = l.v.layers[l.v.layers.length - 1];
        add(
            compute(({ id }) => {
                "use gpu";
                const sequence = id.x;
                if (sequence >= b) return;
                const index =
                    bindings.$.permutation[
                        bindings.$.batch.y * d.u32(trajectories) +
                            bindings.$.batch.z * d.u32(b) +
                            sequence
                    ];
                let carry = d.f32(0);
                let nextValue = bindings.$.memory[d.u32(valueOut.activation + n) + sequence];
                let nextReturn = nextValue;
                for (let reverse = d.u32(0); reverse < t; reverse++) {
                    const time = d.u32(t - 1) - reverse;
                    const sample = sequence * d.u32(t) + time;
                    const offset = (index * d.u32(t) + time) * d.u32(row) + d.u32(o + a);
                    const reward = 10 * bindings.$.rollout[offset + 1];
                    const mask = 1 - bindings.$.rollout[offset + 3];
                    const continuation = 1 - (1 - bindings.$.rollout[offset + 2]) * mask;
                    const value = bindings.$.memory[d.u32(valueOut.activation) + sample];
                    const delta = (reward + 0.995 * continuation * nextValue - value) * mask;
                    carry = delta + 0.995 * continuation * mask * 0.95 * carry;
                    const target = carry + value;
                    bindings.$.memory[d.u32(l.returns) + sample] = target;
                    bindings.$.memory[d.u32(l.advantage) + sample] =
                        (reward + 0.995 * continuation * nextReturn - value) * mask;
                    nextValue = value;
                    nextReturn = target;
                }
            }),
            b,
        );
        reduce(
            this.dispatches,
            "advantage/mean",
            1,
            n,
            `sum += bound.memory[${l.advantage}u+index];`,
            `bound.memory[${l.terms}u]=value/${n}.0;`,
        );
        reduce(
            this.dispatches,
            "advantage/variance",
            1,
            n,
            `let x=bound.memory[${l.advantage}u+index]-bound.memory[${l.terms}u]; sum += x*x;`,
            `bound.memory[${l.terms + 1}u]=sqrt(value/${n}.0)+1e-8;`,
        );
        add(
            compute(({ id }) => {
                "use gpu";
                const i = id.x;
                if (i >= n) return;
                const mean = bindings.$.memory[l.terms];
                const deviation = bindings.$.memory[l.terms + 1];
                let policyLoss = d.f32(0);
                let valueLoss = d.f32(0);
                let entropyLoss = d.f32(0);
                {
                    const advantage =
                        (bindings.$.memory[d.u32(l.advantage) + i] - mean) / deviation;
                    bindings.$.memory[d.u32(l.advantage) + i] = advantage;
                    const sequence = std.intdiv(i, d.u32(t));
                    const time = i % d.u32(t);
                    const index =
                        bindings.$.permutation[
                            bindings.$.batch.y * d.u32(trajectories) +
                                bindings.$.batch.z * d.u32(b) +
                                sequence
                        ];
                    const offset = (index * d.u32(t) + time) * d.u32(row);
                    let logProb = d.f32(0);
                    let entropy = d.f32(0);
                    for (let j = d.u32(0); j < a; j++) {
                        const mu =
                            bindings.$.memory[d.u32(policyOut.activation) + i * d.u32(2 * a) + j];
                        const rawScale =
                            bindings.$.memory[
                                d.u32(policyOut.activation) + i * d.u32(2 * a) + d.u32(a) + j
                            ];
                        const scale = softplus(rawScale) + 0.001;
                        const raw = bindings.$.rollout[offset + d.u32(o) + j];
                        const z = raw / scale - mu / scale;
                        logProb +=
                            -0.5 * z * z - 0.9189385332046727 - std.log(scale) - jacobian(raw);
                        const noise =
                            bindings.$.noise[bindings.$.batch.x * d.u32(n * a) + i * d.u32(a) + j];
                        entropy +=
                            1.4189385332046727 + std.log(scale) + jacobian(mu + scale * noise);
                    }
                    const ratio = std.exp(logProb - bindings.$.rollout[offset + d.u32(o + a)]);
                    policyLoss -=
                        std.min(ratio * advantage, std.clamp(ratio, 0.7, 1.3) * advantage) / n;
                    const error =
                        bindings.$.memory[d.u32(valueOut.activation) + i] -
                        bindings.$.memory[d.u32(l.returns) + i];
                    valueLoss += (0.25 * error * error) / n;
                    entropyLoss -= (0.01 * entropy) / n;
                    const active =
                        (advantage >= 0 && ratio <= 1.3) || (advantage < 0 && ratio >= 0.7);
                    const coefficient = std.select(0, (-advantage * ratio) / n, active);
                    for (let j = d.u32(0); j < a; j++) {
                        const mu =
                            bindings.$.memory[d.u32(policyOut.activation) + i * d.u32(2 * a) + j];
                        const rawScale =
                            bindings.$.memory[
                                d.u32(policyOut.activation) + i * d.u32(2 * a) + d.u32(a) + j
                            ];
                        const scale = softplus(rawScale) + 0.001;
                        const diff = bindings.$.rollout[offset + d.u32(o) + j] - mu;
                        const noise =
                            bindings.$.noise[bindings.$.batch.x * d.u32(n * a) + i * d.u32(a) + j];
                        const tanh = saturatedTanh(mu + scale * noise);
                        bindings.$.memory[d.u32(policyOut.delta) + i * d.u32(2 * a) + j] =
                            (coefficient * diff) / (scale * scale) + (0.02 * tanh) / n;
                        bindings.$.memory[
                            d.u32(policyOut.delta) + i * d.u32(2 * a) + d.u32(a) + j
                        ] =
                            (coefficient * ((diff * diff) / (scale * scale * scale) - 1 / scale) +
                                (0.01 * (2 * tanh * noise - 1 / scale)) / n) *
                            sigmoid(rawScale);
                    }
                    bindings.$.memory[d.u32(valueOut.delta) + i] = (0.5 * error) / n;
                }
                bindings.$.memory[d.u32(l.sampleTerms) + i * 3] = policyLoss;
                bindings.$.memory[d.u32(l.sampleTerms) + i * 3 + 1] = valueLoss;
                bindings.$.memory[d.u32(l.sampleTerms) + i * 3 + 2] = entropyLoss;
            }),
            n,
            "loss/elements",
        );
        reduce(
            this.dispatches,
            "loss/sum",
            3,
            n,
            `sum += bound.memory[${l.sampleTerms}u+index*3u+channel];`,
            `bound.memory[${l.terms + 1}u+channel]=value;`,
        );
        add(
            raw(
                `{ if(id.x==0u) { bound.memory[${l.terms}u]=bound.memory[${l.terms + 1}u]+bound.memory[${l.terms + 2}u]+bound.memory[${l.terms + 3}u]; } }`,
            ),
            1,
            "loss/total",
        );
        for (const network of [l.p, l.v]) {
            for (let i = network.layers.length - 1; i >= 0; i--) {
                const layer = network.layers[i];
                const inputOffset = i === 0 ? network.input : network.layers[i - 1].activation;
                const samples = n; // Bootstrap has no gradient (GAE stop_gradient).
                const name = `${network === l.p ? "policy" : "value"}/backward/${i}`;
                reduce(
                    this.dispatches,
                    `${name}/bias`,
                    layer.width,
                    samples,
                    `sum += bound.memory[${layer.delta}u+index*${layer.width}u+channel];`,
                    `bound.memory[${l.gradient + layer.bias}u+channel]=value;`,
                );
                const matrix = layer.input * layer.width;
                const splits = Math.ceil(samples / 512);
                const gradient = matmul({
                    bound: bindings.$,
                    m: layer.input,
                    n: layer.width,
                    k: samples,
                    split: 512,
                    transposeLeft: true,
                    left: (row, k) => `bound.memory[${inputOffset}u+${k}*${layer.input}u+${row}]`,
                    right: (k, col) => `bound.memory[${layer.delta}u+${k}*${layer.width}u+${col}]`,
                    store: `bound.memory[${l.scratch}u+part*${matrix}u+row*${layer.width}u+col]=value;`,
                });
                if (layer.input % 4 === 0 && layer.width % 4 === 0 && samples % 4 === 0) {
                    addPacked(
                        packedMatmul({
                            bound: packedBindings.$,
                            m: layer.input,
                            n: layer.width,
                            k: samples,
                            split: 512,
                            transposeLeft: true,
                            leftOffset: inputOffset,
                            leftStride: layer.input,
                            rightOffset: layer.delta,
                            rightStride: layer.width,
                            store: `bound.memory[(${l.scratch}u+part*${matrix}u+row*${layer.width}u+col)/4u]=value;`,
                        }),
                        `${name}/weight/matmul`,
                    );
                } else add(gradient.kernel, gradient.count, `${name}/weight/matmul`);
                // Eight lanes cooperate on each weight, reducing split-K partials.
                const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
                add(
                    rawCompute(`{
                    let local=id.x%128u; let lane=local%8u; let output=(id.x/128u)*16u+local/8u;
                    var sum=0.0;
                    if(output<${matrix}u) { for(var split=lane; split<${splits}u; split+=8u) { sum+=bound.memory[${l.scratch}u+split*${matrix}u+output]; } }
                    tree[local]=sum; workgroupBarrier();
                    for(var stride=4u; stride>0u; stride/=2u) { if(lane<stride) { tree[local]+=tree[local+stride]; } workgroupBarrier(); }
                    if(lane==0u && output<${matrix}u) { bound.memory[${l.gradient + layer.weight}u+output]=tree[local]; }
                }`).$uses({ bound: bindings.$, tree }),
                    Math.ceil(matrix / 16) * 128,
                    `${name}/weight/finish`,
                );
                if (i > 0) {
                    const previous = network.layers[i - 1];
                    const delta = matmul({
                        bound: bindings.$,
                        m: samples,
                        n: layer.input,
                        k: layer.width,
                        transposeRight: true,
                        left: (row, k) =>
                            `bound.memory[${layer.delta}u+${row}*${layer.width}u+${k}]`,
                        right: (k, col) =>
                            `bound.memory[${layer.weight}u+${col}*${layer.width}u+${k}]`,
                        store: `let index=row*${layer.input}u+col; let z=bound.memory[${previous.pre}u+index]; let s=1.0/(1.0+exp(-z)); bound.memory[${previous.delta}u+index]=value*(s+z*s*(1.0-s));`,
                    });
                    if (samples % 4 === 0 && layer.input % 4 === 0 && layer.width % 4 === 0) {
                        addPacked(
                            packedMatmul({
                                bound: packedBindings.$,
                                m: samples,
                                n: layer.input,
                                k: layer.width,
                                transposeRight: true,
                                leftOffset: layer.delta,
                                leftStride: layer.width,
                                rightOffset: layer.weight,
                                rightStride: layer.width,
                                store: `let index=row*${layer.input}u+col;let z=bound.memory[(${previous.pre}u+index)/4u];let s=vec4f(1.0)/(vec4f(1.0)+exp(-z));bound.memory[(${previous.delta}u+index)/4u]=value*(s+z*s*(vec4f(1.0)-s));`,
                            }),
                            `${name}/delta`,
                        );
                    } else add(delta.kernel, delta.count, `${name}/delta`);
                }
            }
        }
        add(
            compute(({ id }) => {
                "use gpu";
                const i = id.x;
                if (i >= l.parameters) return;
                const gradient = bindings.$.memory[d.u32(l.gradient) + i];
                const m = 0.9 * bindings.$.memory[d.u32(l.firstMoment) + i] + 0.1 * gradient;
                const v =
                    0.999 * bindings.$.memory[d.u32(l.secondMoment) + i] +
                    0.001 * gradient * gradient;
                const step = d.f32(std.min(bindings.$.counters[2] + 1, d.u32(2147483647)));
                const correctedM = m / (1 - std.pow(0.9, step));
                const correctedV = v / (1 - std.pow(0.999, step));
                bindings.$.memory[i] -= (0.001 * correctedM) / (std.sqrt(correctedV) + 1e-8);
                bindings.$.memory[d.u32(l.firstMoment) + i] = m;
                bindings.$.memory[d.u32(l.secondMoment) + i] = v;
            }),
            l.parameters,
        );
        add(
            compute(({ id }) => {
                "use gpu";
                if (id.x === 0)
                    bindings.$.counters[2] = std.min(bindings.$.counters[2] + 1, d.u32(2147483647));
            }),
            1,
        );
    }
    /** Results rows: [action..., raw_action..., log_prob, logits...].
     * Inference shares the learner's scratch; encode calls sequentially.
     * Gaussian noise is standard normal; zero noise gives deterministic actions.
     */
    createInference(count: number, observations: GPUBuffer, noise: GPUBuffer, results: GPUBuffer) {
        const l = this.layout;
        if (!Number.isSafeInteger(count) || count <= 0 || count > l.n)
            throw new Error("Inference count must fit the minibatch scratch");
        const o = this.shape.observations,
            a = this.shape.actions;
        const group = this.root.createBindGroup(inferenceBindings, {
            memory: this.memory,
            observations,
            noise,
            results,
        });
        const kernels: {
            pipeline: ReturnType<ReturnType<typeof tgpu.initFromDevice>["createComputePipeline"]>;
            count: number;
        }[] = [];
        const add = (kernel: ReturnType<typeof compute>, count: number) => {
            const pipeline = this.root.createComputePipeline({ compute: kernel });
            this.root.unwrap(pipeline);
            kernels.push({ pipeline, count });
        };
        add(
            compute(({ id }) => {
                "use gpu";
                if (id.x >= count * o) return;
                const j = id.x % d.u32(o);
                inferenceBindings.$.memory[d.u32(l.p.input) + id.x] =
                    (inferenceBindings.$.observations[id.x] -
                        inferenceBindings.$.memory[d.u32(l.mean) + j]) /
                    inferenceBindings.$.memory[d.u32(l.deviation) + j];
            }),
            count * o,
        );
        l.p.layers.forEach((layer, i) => {
            const input = i === 0 ? l.p.input : l.p.layers[i - 1].activation;
            const last = i === l.p.layers.length - 1;
            add(
                compute(({ id }) => {
                    "use gpu";
                    if (id.x >= count * layer.width) return;
                    const sample = std.intdiv(id.x, d.u32(layer.width));
                    const neuron = id.x % d.u32(layer.width);
                    let z = inferenceBindings.$.memory[d.u32(layer.bias) + neuron];
                    for (let k = d.u32(0); k < layer.input; k++)
                        z +=
                            inferenceBindings.$.memory[
                                d.u32(input) + sample * d.u32(layer.input) + k
                            ] *
                            inferenceBindings.$.memory[
                                d.u32(layer.weight) + k * d.u32(layer.width) + neuron
                            ];
                    inferenceBindings.$.memory[d.u32(layer.activation) + id.x] = last
                        ? z
                        : z * sigmoid(z);
                }),
                count * layer.width,
            );
        });
        const out = l.p.layers[l.p.layers.length - 1].activation;
        add(
            compute(({ id }) => {
                "use gpu";
                const sample = id.x;
                if (sample >= count) return;
                const row = sample * d.u32(4 * a + 1);
                let probability = d.f32(0);
                for (let j = d.u32(0); j < a; j++) {
                    const mu = inferenceBindings.$.memory[d.u32(out) + sample * d.u32(2 * a) + j];
                    const logit =
                        inferenceBindings.$.memory[
                            d.u32(out) + sample * d.u32(2 * a) + d.u32(a) + j
                        ];
                    const scale = softplus(logit) + 0.001;
                    const raw = mu + scale * inferenceBindings.$.noise[sample * d.u32(a) + j];
                    const z = raw / scale - mu / scale;
                    probability +=
                        -0.5 * z * z - 0.9189385332046727 - std.log(scale) - jacobian(raw);
                    inferenceBindings.$.results[row + j] = saturatedTanh(raw);
                    inferenceBindings.$.results[row + d.u32(a) + j] = raw;
                    inferenceBindings.$.results[row + d.u32(2 * a + 1) + j] = mu;
                    inferenceBindings.$.results[row + d.u32(3 * a + 1) + j] = logit;
                }
                inferenceBindings.$.results[row + d.u32(2 * a)] = probability;
            }),
            count,
        );
        return {
            encode: (encoder: GPUCommandEncoder) => {
                for (const { pipeline, count } of kernels)
                    pipeline
                        .with(inferenceBindings, group)
                        .with(encoder)
                        .dispatchWorkgroups(Math.ceil(count / 128));
            },
        };
    }
    /** Encode [first, end) minibatches. Start at zero once per rollout to update
     * normalization; subsequent ranges continue the same update in order.
     * Optional timestamps observe individual kernels without adding readbacks.
     */
    encodeUpdate(
        encoder: GPUCommandEncoder,
        first = 0,
        end = this.groups.length,
        timestamps?: (stage: string, batch: number) => GPUComputePassTimestampWrites | undefined,
        observe?: (stage: string, batch: number) => void,
    ): void {
        if (
            !Number.isInteger(first) ||
            !Number.isInteger(end) ||
            first < 0 ||
            end <= first ||
            end > this.groups.length
        )
            throw new Error("Invalid minibatch range");
        const dispatch = (
            pipeline: (typeof this.dispatches)[number]["pipeline"],
            count: number,
            stage: string,
            batch: number,
            group?: GPUBindGroup,
        ) => {
            let bound = (
                group
                    ? pipeline.with(packedBindings, group)
                    : pipeline.with(bindings, this.groups[batch])
            ).with(encoder);
            const writes = timestamps?.(stage, batch);
            if (writes) bound = bound.withTimestampWrites(writes);
            bound.dispatchWorkgroups(Math.ceil(count / 128));
            observe?.(stage, batch);
        };
        if (first === 0) {
            for (const { pipeline, count, name } of this.normalizers)
                dispatch(pipeline, count, name, 0);
            // Count update occurs only once; all other dispatches repeat per minibatch.
            const { pipeline, count, name } = this.dispatches[0];
            dispatch(pipeline, count, name, 0);
        }
        for (let batch = first; batch < end; batch++)
            for (let stage = 1; stage < this.dispatches.length; stage++) {
                const { pipeline, count, name, group } = this.dispatches[stage];
                dispatch(pipeline, count, name, batch, group);
            }
    }
    dispose(): void {
        for (const buffer of [
            this.memory,
            this.rollout,
            this.noise,
            this.permutation,
            this.counters,
            ...this.uniforms,
        ])
            buffer.destroy();
        this.root.destroy();
    }
}
