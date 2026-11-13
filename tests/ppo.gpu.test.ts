import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { PPO, PPO_DEFAULTS, type PPOShape } from "../src/ppo";
import {
    type Dense,
    type LearnerState,
    networkState,
    referenceAction,
    referenceMinibatch,
    type Trajectory,
    updateStatistics,
} from "./ppo-reference";

setDefaultTimeout(120000);
const f = Math.fround;
async function snapshot(device: GPUDevice, buffer: GPUBuffer) {
    const staging = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return staging.getMappedRange().slice(0);
    } finally {
        staging.unmap();
        staging.destroy();
    }
}
function fixture(shape: PPOShape, continued: boolean, observationShift = 0) {
    let k = 1;
    const network = (hidden: readonly number[], out: number) => {
        const sizes = [shape.observations, ...hidden, out];
        return sizes.slice(1).map(
            (width, layer): Dense => ({
                weights: Array.from({ length: width }, () =>
                    Array.from({ length: sizes[layer] }, () =>
                        f((Math.sin(k++ * 1.71) * 0.7) / Math.sqrt(sizes[layer])),
                    ),
                ),
                bias: Array.from({ length: width }, () => f(Math.cos(k++ * 0.47) * 0.13)),
            }),
        );
    };
    const state: LearnerState = {
        policy: networkState(network(shape.policy, 2 * shape.actions)),
        value: networkState(network(shape.value, 1)),
        statistics: {
            count: continued ? 19 : 0,
            mean: Array.from({ length: shape.observations }, (_, i) =>
                f(continued ? 0.1 * Math.cos(i) : 0),
            ),
            variance: Array.from({ length: shape.observations }, (_, i) =>
                f(continued ? 8 + i : 0),
            ),
            deviation: Array.from({ length: shape.observations }, (_, i) =>
                f(continued ? Math.sqrt((8 + i) / 19) : 1),
            ),
        },
        step: continued ? 7 : 0,
    };
    if (continued)
        for (const network of [state.policy, state.value])
            for (let l = 0; l < network.parameters.length; l++) {
                network.first[l].weights = network.first[l].weights.map((row) =>
                    row.map(() => f(0.003 * Math.sin(k++))),
                );
                network.first[l].bias = network.first[l].bias.map(() => f(0.002 * Math.cos(k++)));
                network.second[l].weights = network.second[l].weights.map((row) =>
                    row.map(() => f(0.0001 + 0.0002 * Math.abs(Math.cos(k++)))),
                );
                network.second[l].bias = network.second[l].bias.map(() =>
                    f(0.0001 + 0.0002 * Math.abs(Math.sin(k++))),
                );
            }
    const data: Trajectory[] = Array.from({ length: shape.trajectories }, (_, s) => ({
        transitions: Array.from({ length: shape.steps }, (_, t) => ({
            observation: Array.from({ length: shape.observations }, (_, j) =>
                f(observationShift + Math.sin((s * shape.steps + t + 1) * (j + 1) * 0.73) * 1.7),
            ),
            raw: Array.from({ length: shape.actions }, (_, j) =>
                f(0.9 * Math.cos((s + 1) * (t + 2) + j)),
            ),
            logProbability: f([-0.2, -1.8, -0.7, -2.5][(s + t) % 4]),
            reward: f(Math.sin(s * 1.7 + t * 0.9) * 0.3 + 0.05),
            discount: (s + t) % 5 === 2 ? 0 : 1,
            truncation: (s + t) % 7 === 3 ? 1 : 0,
        })),
        terminal: Array.from({ length: shape.observations }, (_, j) =>
            f(0.8 * Math.cos(s + j * 0.4)),
        ),
    }));
    const permutations = Array.from({ length: shape.epochs }, (_, epoch) =>
        Array.from(
            { length: shape.trajectories },
            (_, i) => (shape.trajectories - 1 - i + epoch) % shape.trajectories,
        ),
    );
    const noise = Array.from({ length: shape.epochs * shape.trajectories * shape.steps }, (_, i) =>
        Array.from({ length: shape.actions }, (_, j) => f(1.2 * Math.sin(i * 2.21 + j + 0.1))),
    );
    return { state, data, permutations, noise };
}
function flatten(layer: Dense) {
    const result: number[] = [];
    for (let i = 0; i < layer.weights[0].length; i++)
        for (const row of layer.weights) result.push(row[i]);
    return [...result, ...layer.bias];
}
for (const [name, shape, continued, observationShift = 0] of [
    [
        "humanoid fresh",
        {
            observations: 67,
            actions: 21,
            trajectories: 4,
            steps: 3,
            minibatches: 1,
            epochs: 1,
            policy: PPO_DEFAULTS.policy,
            value: PPO_DEFAULTS.value,
        },
        false,
    ],
    [
        "humanoid continued shuffled",
        {
            observations: 67,
            actions: 21,
            trajectories: 6,
            steps: 5,
            minibatches: 3,
            epochs: 2,
            policy: [32, 32],
            value: [32, 32],
        },
        true,
    ],
    [
        "small fresh",
        {
            observations: 5,
            actions: 2,
            trajectories: 6,
            steps: 5,
            minibatches: 1,
            epochs: 1,
            policy: [4, 3],
            value: [6, 4],
        },
        false,
    ],
    [
        "small shuffled multi-epoch",
        {
            observations: 5,
            actions: 2,
            trajectories: 6,
            steps: 5,
            minibatches: 3,
            epochs: 2,
            policy: [4, 3],
            value: [6, 4],
        },
        true,
    ],
    // Training's 30720 samples/minibatch: 60 split-K partials in both the
    // scalar first-layer and packed hidden-layer weight gradients; 30 chunks
    // in advantage/loss/bias reductions. 32-wide hidden layers and sample
    // dimensions divisible by 32 take the unguarded packed tile loads.
    [
        "training minibatch tiles and accumulations",
        {
            observations: 5,
            actions: 1,
            trajectories: 1024,
            steps: 30,
            minibatches: 1,
            epochs: 1,
            policy: [32, 32],
            value: [32, 32],
        },
        true,
        0.2, // Keep the normalizer mean away from cancellation to near zero.
    ],
    [
        "transposed shared ragged tiles",
        {
            observations: 5,
            actions: 1,
            trajectories: 4,
            steps: 5,
            minibatches: 1,
            epochs: 1,
            policy: [36, 40],
            value: [36, 40],
        },
        true,
    ],
    [
        "real networks",
        {
            observations: 5,
            actions: 1,
            trajectories: 4,
            steps: 3,
            minibatches: 1,
            epochs: 1,
            policy: PPO_DEFAULTS.policy,
            value: PPO_DEFAULTS.value,
        },
        false,
    ],
] as const)
    test(`PPO float64 parity: ${name}`, async () => {
        let learner!: PPO;
        const app = await openGpuApp({
            defaults: false,
            plugins: [
                {
                    name: "PPO",
                    gpu: {},
                    initialize(world) {
                        learner = new PPO(world.gpu.device, shape);
                    },
                },
            ],
        });
        const device = learner.device;
        device.pushErrorScope("validation");
        const inferenceBuffers: GPUBuffer[] = [];
        try {
            const { state, data, noise, permutations } = fixture(
                shape,
                continued,
                observationShift,
            );
            const l = learner.layout;
            const initial = new Float32Array(l.size);
            let offset = 0;
            for (const network of [state.policy, state.value])
                for (const layer of network.parameters) {
                    initial.set(flatten(layer), offset);
                    offset += flatten(layer).length;
                }
            for (const [network, layers] of [
                [state.policy, l.p.layers],
                [state.value, l.v.layers],
            ] as const)
                for (let i = 0; i < layers.length; i++) {
                    initial.set(flatten(network.first[i]), l.firstMoment + layers[i].weight);
                    initial.set(flatten(network.second[i]), l.secondMoment + layers[i].weight);
                }
            initial.set(state.statistics.mean, l.mean);
            initial.set(state.statistics.variance, l.variance);
            initial.set(state.statistics.deviation, l.deviation);
            device.queue.writeBuffer(learner.memory, 0, initial);
            device.queue.writeBuffer(
                learner.counters,
                0,
                new Uint32Array([state.statistics.count, 0, state.step]),
            );
            const rollout = data.flatMap((seq) =>
                seq.transitions.flatMap((x) => [
                    ...x.observation,
                    ...x.raw,
                    x.logProbability,
                    x.reward,
                    x.discount,
                    x.truncation,
                ]),
            );
            rollout.push(...data.flatMap((seq) => seq.terminal));
            // Nonuniform old distributions exercise the shuffled trajectory lookup.
            rollout.push(
                ...data.flatMap((seq) =>
                    seq.transitions.flatMap((x) => [...x.raw, ...x.raw.map((v) => f(v * 0.3))]),
                ),
            );
            device.queue.writeBuffer(learner.rollout, 0, new Float32Array(rollout));
            device.queue.writeBuffer(learner.noise, 0, new Float32Array(noise.flat()));
            device.queue.writeBuffer(learner.permutation, 0, new Uint32Array(permutations.flat()));
            const inputs = data
                .flatMap((seq) => seq.transitions.map((x) => x.observation))
                .slice(0, l.n);
            // Include saturated draws to exercise Brax's stable pre-tanh Jacobian.
            const actionNoise = noise
                .slice(0, l.n)
                .map((row, i) => row.map((x) => f(i % 3 === 0 ? 12 * x : x)));
            const expectedActions = inputs.flatMap((input, i) =>
                referenceAction(state, input, actionNoise[i]),
            );
            const make = (size: number) => {
                const buffer = device.createBuffer({
                    size: size * 4,
                    usage:
                        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
                });
                inferenceBuffers.push(buffer);
                return buffer;
            };
            const obs = make(l.n * shape.observations),
                draws = make(l.n * shape.actions),
                actions = make(l.n * (4 * shape.actions + 1));
            device.queue.writeBuffer(obs, 0, new Float32Array(inputs.flat()));
            device.queue.writeBuffer(draws, 0, new Float32Array(actionNoise.flat()));
            const inference = learner.createInference(l.n, obs, draws, actions);
            // Readbacks occur only in this test, after encodeUpdate returns.
            const encoder = device.createCommandEncoder();
            inference.encode(encoder);
            learner.encodeUpdate(encoder);
            device.queue.submit([encoder.finish()]);
            const actual = new Float32Array(await snapshot(device, learner.memory));
            const actualActions = new Float32Array(await snapshot(device, actions));
            const counters = new Uint32Array(await snapshot(device, learner.counters));
            updateStatistics(state.statistics, data);
            let expected!: ReturnType<typeof referenceMinibatch>;
            let noiseOffset = 0;
            const metricMean = new Array<number>(11).fill(0);
            for (const permutation of permutations)
                for (let batch = 0; batch < shape.minibatches; batch++) {
                    const size = shape.trajectories / shape.minibatches;
                    const selected = permutation
                        .slice(batch * size, (batch + 1) * size)
                        .map((i) => data[i]);
                    expected = referenceMinibatch(
                        state,
                        selected,
                        noise.slice(noiseOffset, noiseOffset + size * shape.steps),
                    );
                    expected.metrics.forEach((value, i) => {
                        metricMean[i] += value / (shape.epochs * shape.minibatches);
                    });
                    noiseOffset += size * shape.steps;
                }
            const failures: string[] = [];
            const errors: Record<string, { error: number; largest: number; relative: number }> = {};
            const tensor = (label: string, start: number, reference: number[], values = actual) => {
                const largest = Math.max(...reference.map(Math.abs));
                let error = 0;
                for (let i = 0; i < reference.length; i++)
                    error = Math.max(error, Math.abs(values[start + i] - reference[i]));
                errors[label] = { error, largest, relative: error / largest };
                if (!(error <= 1e-4 * largest))
                    failures.push(`${label}: ${error} > ${1e-4 * largest}`);
            };
            for (let i = 0; i < metricMean.length; i++)
                tensor(`iteration.metric.${i}`, l.metrics + i, [metricMean[i]]);
            for (let i = 0; i < 4; i++)
                tensor(
                    ["loss.total", "loss.policy", "loss.value", "loss.entropy"][i],
                    l.terms + i,
                    [expected.terms[i]],
                );
            for (const [label, network, layers, gradients] of [
                ["policy", state.policy, l.p.layers, expected.pg],
                ["value", state.value, l.v.layers, expected.vg],
            ] as const)
                for (let i = 0; i < layers.length; i++) {
                    const layer = layers[i];
                    for (const [kind, base, values] of [
                        ["parameter", 0, network.parameters[i]],
                        ["gradient", l.gradient, gradients[i]],
                        ["adam.m", l.firstMoment, network.first[i]],
                        ["adam.v", l.secondMoment, network.second[i]],
                    ] as const) {
                        const packed = flatten(values);
                        tensor(
                            `${label}.${i}.${kind}.weight`,
                            base + layer.weight,
                            packed.slice(0, -layer.width),
                        );
                        tensor(`${label}.${i}.${kind}.bias`, base + layer.bias, values.bias);
                    }
                }
            for (const [label, index, width] of [
                ["action", 0, shape.actions],
                ["raw", shape.actions, shape.actions],
                ["logProbability", 2 * shape.actions, 1],
                ["logits", 2 * shape.actions + 1, 2 * shape.actions],
            ] as const) {
                const selected = (values: ArrayLike<number>) =>
                    inputs.flatMap((_, i) =>
                        Array.from(
                            { length: width },
                            (_, j) => values[i * (4 * shape.actions + 1) + index + j],
                        ),
                    );
                tensor(
                    `inference.${label}`,
                    0,
                    selected(expectedActions),
                    new Float32Array(selected(actualActions)),
                );
            }
            tensor("normalizer.mean", l.mean, state.statistics.mean);
            tensor("normalizer.variance", l.variance, state.statistics.variance);
            tensor("normalizer.deviation", l.deviation, state.statistics.deviation);
            tensor("gae.targets", l.returns, expected.targets);
            tensor("gae.advantages", l.advantage, expected.advantages);
            tensor("forward.policy", l.p.layers.at(-1)!.activation, expected.logits.flat());
            tensor("forward.value", l.v.layers.at(-1)!.activation, expected.baselines);
            if (counters[0] !== state.statistics.count || counters[1] !== 0)
                failures.push("normalizer.count");
            if (counters[2] !== state.step) failures.push("adam.step");
            console.log(`PPO ${name} errors ${JSON.stringify(errors)}`);
            expect(failures).toEqual([]);
            expect(await device.popErrorScope()).toBeNull();
        } finally {
            for (const buffer of inferenceBuffers) buffer.destroy();
            learner.dispose();
            await app.dispose();
        }
    });

// Training's full 983040-observation normalizer: 960 partial chunks, then a
// 960-element finish reduction (multiple values per lane). Keep widths tiny;
// only the first minibatch is needed to observe the merged statistics.
test("PPO float64 parity: training normalizer chunks", async () => {
    const shape: PPOShape = {
        ...PPO_DEFAULTS,
        observations: 5,
        actions: 1,
        epochs: 1,
        policy: [4],
        value: [4],
    };
    let learner!: PPO;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "PPO",
                gpu: {},
                initialize(world) {
                    learner = new PPO(world.gpu.device, shape);
                },
            },
        ],
    });
    const device = learner.device;
    device.pushErrorScope("validation");
    try {
        const l = learner.layout;
        const count = shape.trajectories * shape.steps;
        const rollout = new Float32Array(l.terminal + shape.trajectories * shape.observations);
        const oldMean = [0.1, -0.2, 0.3, -0.4, 0.5].map(f);
        const oldVariance = [8, 9, 10, 11, 12];
        const sums = new Float64Array(5);
        for (let i = 0; i < count; i++)
            for (let j = 0; j < 5; j++) {
                // Chunk-dependent drift makes dropped/repeated chunks visible.
                const x = f(0.2 + Math.floor(i / 1024) * 0.001 * (j + 1) + Math.sin(i * 0.73 + j));
                rollout[i * l.row + j] = x;
                sums[j] += x - oldMean[j];
            }
        const mean = oldMean.map((x, j) => x + sums[j] / (19 + count));
        const variance = [...oldVariance];
        for (let i = 0; i < count; i++)
            for (let j = 0; j < 5; j++) {
                const x = rollout[i * l.row + j];
                variance[j] += (x - oldMean[j]) * (x - mean[j]);
            }
        const deviation = variance.map((x) => Math.sqrt(x / (19 + count)));
        device.queue.writeBuffer(learner.rollout, 0, rollout);
        device.queue.writeBuffer(learner.memory, l.mean * 4, new Float32Array(oldMean));
        device.queue.writeBuffer(learner.memory, l.variance * 4, new Float32Array(oldVariance));
        device.queue.writeBuffer(learner.counters, 0, new Uint32Array([19, 0, 0]));
        device.queue.writeBuffer(
            learner.permutation,
            0,
            Uint32Array.from({ length: shape.trajectories }, (_, i) => i),
        );
        const encoder = device.createCommandEncoder();
        learner.encodeUpdate(encoder, 0, 1);
        device.queue.submit([encoder.finish()]);
        const actual = new Float32Array(await snapshot(device, learner.memory));
        const errors: Record<string, number> = {};
        for (const [name, offset, expected] of [
            ["mean", l.mean, mean],
            ["variance", l.variance, variance],
            ["deviation", l.deviation, deviation],
        ] as const) {
            const largest = Math.max(...expected.map(Math.abs));
            errors[name] =
                Math.max(...expected.map((x, j) => Math.abs(actual[offset + j] - x))) / largest;
        }
        const counters = new Uint32Array(await snapshot(device, learner.counters));
        console.log(`PPO training normalizer relative errors ${JSON.stringify(errors)}`);
        expect(Object.values(errors).every((error) => error <= 1e-4)).toBe(true);
        expect([...counters]).toEqual([19 + count, 0, 1]);
        expect(await device.popErrorScope()).toBeNull();
    } finally {
        learner.dispose();
        await app.dispose();
    }
});
