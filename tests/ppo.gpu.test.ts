import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { GO1_PPO_SHAPE, PPO, PPO_DEFAULTS, type PPOShape } from "../src/ppo";
import {
    flatten,
    ppoFixture,
    referenceAction,
    referenceBatch,
    referenceUpdate,
} from "../src/ppo-reference";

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
for (const [name, shape, continued, observationShift = 0] of [
    [
        "separate critic small",
        {
            observations: 5,
            valueObservations: 5,
            actions: 2,
            trajectories: 4,
            steps: 3,
            minibatches: 1,
            epochs: 1,
            policy: [8, 8],
            value: [8, 8],
        },
        true,
    ],
    [
        "separate critic Go1",
        {
            observations: 48,
            valueObservations: 123,
            actions: 12,
            trajectories: 4,
            steps: 3,
            minibatches: 1,
            epochs: 1,
            policy: [512, 256, 128],
            value: [512, 256, 128],
        },
        true,
    ],
    [
        "separate critic Go1 configured",
        {
            ...GO1_PPO_SHAPE,
            trajectories: 4,
            steps: 3,
            minibatches: 1,
            epochs: 1,
            maxGradNorm: 0.01,
        },
        true,
    ],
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
        let criticBuffer: GPUBuffer | undefined;
        const v = (shape as PPOShape).valueObservations;
        const worlds = shape.trajectories / 2;
        const shardFloats = worlds * (shape.steps + 1) * (v ?? 0);
        const strideFloats = shardFloats + 12; // exercise the padding between shards
        const app = await openGpuApp({
            defaults: false,
            plugins: [
                {
                    name: "PPO",
                    gpu: {},
                    initialize(world) {
                        const device = world.gpu.device;
                        if (v !== undefined)
                            criticBuffer = device.createBuffer({
                                size: (strideFloats + shardFloats) * 4,
                                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                            });
                        learner = new PPO(
                            device,
                            shape,
                            true,
                            criticBuffer && {
                                buffer: criticBuffer,
                                worlds,
                                strideFloats,
                            },
                        );
                    },
                },
            ],
        });
        const device = learner.device;
        device.pushErrorScope("validation");
        const inferenceBuffers: GPUBuffer[] = [];
        try {
            const fixture = ppoFixture(
                shape,
                continued,
                observationShift,
                v === undefined ? undefined : [0.73, 0.98, 1.1, 1.31],
            );
            const { state, data, noise } = fixture;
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
            if (l.valueNormalizer && state.valueStatistics && criticBuffer) {
                for (const key of ["mean", "variance", "deviation"] as const)
                    initial.set(state.valueStatistics[key], l.valueNormalizer[key]);
                for (let shard = 0; shard < 2; shard++) {
                    const rows = data.slice(shard * worlds, (shard + 1) * worlds);
                    device.queue.writeBuffer(
                        criticBuffer,
                        shard * strideFloats * 4,
                        new Float32Array([
                            ...rows.flatMap((seq) =>
                                seq.transitions.flatMap((row) => row.valueObservation!),
                            ),
                            ...rows.flatMap((seq) => seq.valueTerminal!),
                        ]),
                    );
                }
            }
            device.queue.writeBuffer(learner.memory, 0, initial);
            device.queue.writeBuffer(
                learner.counters,
                0,
                new Uint32Array([state.statistics.count, 0, state.step]),
            );
            const batch = referenceBatch(fixture);
            device.queue.writeBuffer(learner.rollout, 0, batch.rollout);
            device.queue.writeBuffer(learner.noise, 0, batch.noise);
            device.queue.writeBuffer(learner.permutation, 0, batch.permutation);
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
            const { last: expected, metrics: metricMean } = referenceUpdate(shape, fixture);
            const failures: string[] = [];
            const errors: Record<string, { error: number; largest: number; relative: number }> = {};
            const tensor = (label: string, start: number, reference: number[], values = actual) => {
                const largest = reference.reduce((max, x) => Math.max(max, Math.abs(x)), 0);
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
            if (l.valueNormalizer && state.valueStatistics)
                for (const key of ["mean", "variance", "deviation"] as const)
                    tensor(
                        `value-normalizer.${key}`,
                        l.valueNormalizer[key],
                        state.valueStatistics[key],
                    );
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
            criticBuffer?.destroy();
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
