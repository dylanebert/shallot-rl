import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";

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
const jacobian = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return 2 * (Math.LN2 - x - softplus(-2 * x));
});
const compute = (fn: (input: { id: d.v3u }) => undefined) =>
    tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(fn);

/** All offsets are floats. Dense kernels use Flax's [input, output] ordering. */
export function ppoLayout(shape: PPOShape) {
    const o = shape.observations,
        a = shape.actions;
    const n = (shape.steps * shape.trajectories) / shape.minibatches;
    const b = shape.trajectories / shape.minibatches;
    let cursor = 0;
    const reserve = (size: number) => {
        const offset = cursor;
        cursor += size;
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
        size: cursor,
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
    }[] = [];
    private readonly normalizePipeline;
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
        const normalizer = compute(({ id }) => {
            "use gpu";
            const j = id.x;
            if (j >= o) return;
            const oldCount =
                d.f32(bindings.$.counters[0]) + d.f32(bindings.$.counters[1]) * 4294967296;
            const count = oldCount + trajectories * t;
            const oldMean = bindings.$.memory[d.u32(l.mean) + j];
            let sum = d.f32(0);
            for (let i = d.u32(0); i < trajectories * t; i++)
                sum += bindings.$.rollout[i * d.u32(row) + j] - oldMean;
            const mean = oldMean + sum / count;
            let variance = bindings.$.memory[d.u32(l.variance) + j];
            for (let i = d.u32(0); i < trajectories * t; i++) {
                const x = bindings.$.rollout[i * d.u32(row) + j];
                variance += (x - oldMean) * (x - mean);
            }
            bindings.$.memory[d.u32(l.mean) + j] = mean;
            bindings.$.memory[d.u32(l.variance) + j] = variance;
            bindings.$.memory[d.u32(l.deviation) + j] = std.clamp(
                std.sqrt(std.max(variance, 0) / count),
                1e-6,
                1e6,
            );
        });
        this.normalizePipeline = this.root.createComputePipeline({ compute: normalizer });
        this.root.unwrap(this.normalizePipeline);
        const add = (kernel: ReturnType<typeof compute>, count: number) => {
            const pipeline = this.root.createComputePipeline({ compute: kernel });
            this.root.unwrap(pipeline);
            this.dispatches.push({ pipeline, count });
        };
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
                add(
                    compute(({ id }) => {
                        "use gpu";
                        if (id.x >= layer.samples * layer.width) return;
                        const sample = std.intdiv(id.x, d.u32(layer.width));
                        const neuron = id.x % d.u32(layer.width);
                        let z = bindings.$.memory[d.u32(layer.bias) + neuron];
                        for (let k = d.u32(0); k < layer.input; k++)
                            z +=
                                bindings.$.memory[
                                    d.u32(inputOffset) + sample * d.u32(layer.input) + k
                                ] *
                                bindings.$.memory[
                                    d.u32(layer.weight) + k * d.u32(layer.width) + neuron
                                ];
                        bindings.$.memory[d.u32(layer.pre) + id.x] = z;
                        bindings.$.memory[d.u32(layer.activation) + id.x] = last
                            ? z
                            : z * sigmoid(z);
                    }),
                    layer.samples * layer.width,
                );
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
        add(
            compute(({ id }) => {
                "use gpu";
                if (id.x !== 0) return;
                let mean = d.f32(0);
                for (let i = d.u32(0); i < n; i++)
                    mean += bindings.$.memory[d.u32(l.advantage) + i];
                mean /= n;
                let variance = d.f32(0);
                for (let i = d.u32(0); i < n; i++) {
                    const delta = bindings.$.memory[d.u32(l.advantage) + i] - mean;
                    variance += delta * delta;
                }
                const deviation = std.sqrt(variance / n) + 1e-8;
                let policyLoss = d.f32(0);
                let valueLoss = d.f32(0);
                let entropyLoss = d.f32(0);
                for (let i = d.u32(0); i < n; i++) {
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
                        const tanh = std.tanh(mu + scale * noise);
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
                bindings.$.memory[l.terms] = policyLoss + valueLoss + entropyLoss;
                bindings.$.memory[l.terms + 1] = policyLoss;
                bindings.$.memory[l.terms + 2] = valueLoss;
                bindings.$.memory[l.terms + 3] = entropyLoss;
            }),
            1,
        );
        for (const network of [l.p, l.v]) {
            for (let i = network.layers.length - 1; i >= 0; i--) {
                const layer = network.layers[i];
                const inputOffset = i === 0 ? network.input : network.layers[i - 1].activation;
                const samples = n; // Bootstrap has no gradient (GAE stop_gradient).
                add(
                    compute(({ id }) => {
                        "use gpu";
                        const k = std.intdiv(id.x, d.u32(layer.width));
                        const j = id.x % d.u32(layer.width);
                        if (k > layer.input) return;
                        let gradient = d.f32(0);
                        for (let sample = d.u32(0); sample < samples; sample++) {
                            let x = d.f32(1);
                            if (k < layer.input)
                                x =
                                    bindings.$.memory[
                                        d.u32(inputOffset) + sample * d.u32(layer.input) + k
                                    ];
                            gradient +=
                                x *
                                bindings.$.memory[
                                    d.u32(layer.delta) + sample * d.u32(layer.width) + j
                                ];
                        }
                        let offset = d.u32(layer.weight) + id.x;
                        if (k === layer.input) offset = d.u32(layer.bias) + j;
                        bindings.$.memory[d.u32(l.gradient) + offset] = gradient;
                    }),
                    (layer.input + 1) * layer.width,
                );
                if (i > 0) {
                    const previous = network.layers[i - 1];
                    add(
                        compute(({ id }) => {
                            "use gpu";
                            if (id.x >= samples * layer.input) return;
                            const sample = std.intdiv(id.x, d.u32(layer.input));
                            const k = id.x % d.u32(layer.input);
                            let delta = d.f32(0);
                            for (let j = d.u32(0); j < layer.width; j++)
                                delta +=
                                    bindings.$.memory[
                                        d.u32(layer.weight) + k * d.u32(layer.width) + j
                                    ] *
                                    bindings.$.memory[
                                        d.u32(layer.delta) + sample * d.u32(layer.width) + j
                                    ];
                            const z = bindings.$.memory[d.u32(previous.pre) + id.x];
                            const s = sigmoid(z);
                            bindings.$.memory[d.u32(previous.delta) + id.x] =
                                delta * (s + z * s * (1 - s));
                        }),
                        samples * layer.input,
                    );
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
                    inferenceBindings.$.results[row + j] = std.tanh(raw);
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
                        .dispatchWorkgroups(Math.ceil(count / 64));
            },
        };
    }
    encodeUpdate(encoder: GPUCommandEncoder): void {
        this.normalizePipeline
            .with(bindings, this.groups[0])
            .with(encoder)
            .dispatchWorkgroups(Math.ceil(this.shape.observations / 64));
        // Count update occurs only once; all other dispatches repeat per minibatch.
        const { pipeline, count } = this.dispatches[0];
        pipeline
            .with(bindings, this.groups[0])
            .with(encoder)
            .dispatchWorkgroups(Math.ceil(count / 64));
        for (const group of this.groups)
            for (const { pipeline, count } of this.dispatches.slice(1))
                pipeline
                    .with(bindings, group)
                    .with(encoder)
                    .dispatchWorkgroups(Math.ceil(count / 64));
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
