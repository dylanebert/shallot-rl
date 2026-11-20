import { test as bunTest, expect } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { GO1_PPO_SHAPE, PPO_DEFAULTS, type PPOShape, ppoLayout } from "@dylanebert/shallot-rl";
import {
    entropyNoise,
    flatten,
    type LearnerState,
    networkState,
    ppoFixture,
    referenceAction,
    referenceBatch,
    referenceMinibatch,
    referenceUpdate,
    updateStatistics,
} from "@dylanebert/shallot-rl/reference";

import { inferFixture } from "./inference-fixture";

const test = bunTest.skipIf(!cudaAvailable());

// Each tensor must be within 1e-4 of its largest reference magnitude.
const networks = { policy: PPO_DEFAULTS.policy, value: PPO_DEFAULTS.value };
const cartpole = { observations: 5, actions: 1, ...networks };
const humanoid = { observations: 67, actions: 21, ...networks };
const small = { trajectories: 4, steps: 3, minibatches: 1, epochs: 1 };
const shuffled = { trajectories: 6, steps: 5, minibatches: 3, epochs: 2 };
// Training's minibatch: 1024 trajectories of 30 steps, 30720 samples in each GEMM's k.
const minibatch = { trajectories: 1024, steps: 30, minibatches: 1, epochs: 1 };
// First-update ratios just below, inside and just above Brax's clipping interval [0.7, 1.3],
// so moving either bound past them, or dropping the clip, changes the update; the test
// asserts every side meets advantages of both signs in the minibatch it compares.
const clipped = [0.6, 1.1, 1.4];
const twoAction = { observations: 5, actions: 2, policy: [4, 3], value: [6, 4] };
// These original corners are deliberately not widened: CUDA rejects hidden widths
// that do not divide 256 (except 512). Run the retained fixtures with bun test --todo.
for (const [name, shape, continued, observationShift = 0, ratios] of [
    [
        "separate critic small",
        {
            ...small,
            observations: 5,
            valueObservations: 5,
            actions: 2,
            policy: [8, 8],
            value: [8, 8],
        },
        true,
        0,
        [0.73, 0.98, 1.1, 1.31],
    ],
    [
        "separate critic Go1",
        {
            ...small,
            observations: 48,
            valueObservations: 123,
            actions: 12,
            policy: [512, 256, 128],
            value: [512, 256, 128],
        },
        true,
        0,
        [0.73, 0.98, 1.1, 1.31],
    ],
    [
        "Go1 training minibatch",
        { ...GO1_PPO_SHAPE, trajectories: 256, minibatches: 1, epochs: 1 },
        true,
        0.2,
    ],
    ["Go1 configured", { ...GO1_PPO_SHAPE, ...small }, true, 0, [0.73, 0.98, 1.1, 1.31]],
    [
        "Go1 configured with active clipping",
        { ...GO1_PPO_SHAPE, ...small, maxGradNorm: 0.01 },
        true,
        0,
        [0.73, 0.98, 1.1, 1.31],
    ],
    ["small fresh", { ...shuffled, ...twoAction, minibatches: 1, epochs: 1 }, false],
    ["small shuffled multi-epoch", { ...shuffled, ...twoAction }, true],
    ["ragged 36/40", { ...cartpole, ...small, steps: 5, policy: [36, 40], value: [36, 40] }, true],
    ["cartpole fresh", { ...cartpole, ...small }, false],
    ["cartpole continued shuffled", { ...cartpole, ...shuffled }, true],
    ["cartpole training minibatch", { ...cartpole, ...minibatch }, true, 0.2],
    ["humanoid fresh", { ...humanoid, ...small }, false],
    ["humanoid continued shuffled", { ...humanoid, ...shuffled }, true],
    ["humanoid clipped ratios", { ...humanoid, ...shuffled }, true, 0, clipped],
    ["humanoid training minibatch", { ...humanoid, ...minibatch }, true, 0.2],
] as [string, PPOShape, boolean, number?, number[]?][])
    (name.startsWith("small ") || name === "ragged 36/40" ? test.todo : test)(
        `CUDA PPO float64 parity: ${name}`,
        async () => {
            const { CUDALearner } = await import("../src");
            const { native } = await import("../src/native");
            // The learner draws its entropy noise from the batch's key; the reference takes the
            // draws it read back.
            const noiseKey = 0x9e3779b9 + name.length;
            const fixture = ppoFixture(shape, continued, observationShift, ratios);
            const { state } = fixture;
            const pack = (key: "parameters" | "first" | "second") =>
                new Float32Array(
                    [state.policy, state.value].flatMap((network) => network[key].flatMap(flatten)),
                );
            const initial = {
                weights: pack("parameters"),
                first: pack("first"),
                second: pack("second"),
                mean: new Float32Array(state.statistics.mean),
                variance: new Float32Array(state.statistics.variance),
                deviation: new Float32Array(state.statistics.deviation),
                valueNormalizer: state.valueStatistics && {
                    mean: new Float32Array(state.valueStatistics.mean),
                    variance: new Float32Array(state.valueStatistics.variance),
                    deviation: new Float32Array(state.valueStatistics.deviation),
                },
                counters: new Uint32Array([state.statistics.count, 0, state.step]),
            };
            const inputs = fixture.data.flatMap((seq) =>
                seq.transitions.map((row) => row.observation),
            );
            const n = (shape.trajectories * shape.steps) / shape.minibatches;
            const inference =
                n <= 30
                    ? await (async () => {
                          const rows = inputs.slice(0, n);
                          const noise = fixture.noise
                              .slice(0, n)
                              .map((row, i) =>
                                  row.map((x) => Math.fround(i % 3 === 0 ? 12 * x : x)),
                              );
                          return {
                              actual: await inferFixture(
                                  shape,
                                  initial,
                                  new Float32Array(rows.flat()),
                                  new Float32Array(noise.flat()),
                              ),
                              expected: rows.map((row, i) => referenceAction(state, row, noise[i])),
                          };
                      })()
                    : undefined;
            const batch = referenceBatch(fixture, noiseKey);
            const worlds = shape.trajectories / 2;
            const values =
                shape.valueObservations === undefined
                    ? undefined
                    : [0, 1].map((shard) => {
                          const rows = fixture.data.slice(shard * worlds, (shard + 1) * worlds);
                          return new Float32Array([
                              ...rows.flatMap((seq) =>
                                  seq.transitions.flatMap((row) => row.valueObservation!),
                              ),
                              ...rows.flatMap((seq) => seq.valueTerminal!),
                          ]);
                      });
            const learner = new CUDALearner(shape, initial);
            const actual = (() => {
                try {
                    const critic = values && new Float32Array(values[0].length * values.length);
                    values?.forEach((shard, i) => {
                        critic!.set(shard, i * shard.length);
                    });
                    learner.writeRolloutForTest(batch.rollout, batch.permutation, critic);
                    learner.updateDevice(worlds, noiseKey);
                    return learner.read();
                } finally {
                    learner.dispose();
                }
            })();
            const draws = native.noise(
                noiseKey,
                0,
                shape.epochs * shape.trajectories * shape.steps * shape.actions,
            );
            fixture.noise = Array.from({ length: fixture.noise.length }, (_, i) =>
                Array.from(draws.subarray(i * shape.actions, (i + 1) * shape.actions)),
            );
            const { last, metrics } = referenceUpdate(shape, fixture);
            if (ratios && !shape.valueObservations) {
                const sides = new Set(
                    last.ratios.map(
                        (r, i) =>
                            `${r < 0.7 ? "below" : r > 1.3 ? "above" : "inside"}${last.advantages[i] < 0 ? "-" : "+"}`,
                    ),
                );
                expect([...sides].sort()).toEqual([
                    "above+",
                    "above-",
                    "below+",
                    "below-",
                    "inside+",
                    "inside-",
                ]);
            }
            const gradients = [last.pg, last.vg].flatMap((network) => network.flatMap(flatten));
            {
                const failures: string[] = [];
                const errors: Record<string, number> = {};
                const tensor = (label: string, values: Float32Array, reference: number[]) => {
                    expect(values.length).toBe(reference.length);
                    const largest = reference.reduce((x, y) => Math.max(x, Math.abs(y)), 0);
                    let error = 0;
                    for (let i = 0; i < reference.length; i++)
                        error = Math.max(error, Math.abs(values[i] - reference[i]));
                    errors[label] = error / largest;
                    if (!(error <= 1e-4 * largest))
                        failures.push(`${label}: ${error} > ${1e-4 * largest}`);
                };
                if (inference) {
                    const a = shape.actions;
                    for (const [label, start, width] of [
                        ["actions", 0, a],
                        ["raw", a, a],
                        ["logProbability", 2 * a, 1],
                        ["logits", 2 * a + 1, 2 * a],
                    ] as const) {
                        const field = (rows: number[][]) =>
                            rows.flatMap((row) => row.slice(start, start + width));
                        tensor(
                            `inference.${label}`,
                            new Float32Array(field(inference.actual)),
                            field(inference.expected),
                        );
                    }
                }
                // Per layer, so a small layer's error is not hidden by a large one's magnitude.
                let offset = 0;
                for (const [label, network, gradient] of [
                    ["policy", state.policy, last.pg],
                    ["value", state.value, last.vg],
                ] as const)
                    network.parameters.forEach((layer, i) => {
                        const size = flatten(layer).length;
                        const weights = size - layer.bias.length;
                        for (const [kind, values, reference] of [
                            ["parameter", actual.weights, layer],
                            ["gradient", actual.gradient, gradient[i]],
                            ["adam.m", actual.first, network.first[i]],
                            ["adam.v", actual.second, network.second[i]],
                        ] as const) {
                            const packed = flatten(reference);
                            const slice = values.subarray(offset, offset + size);
                            tensor(
                                `${label}.${i}.${kind}.weight`,
                                slice.subarray(0, weights),
                                packed.slice(0, weights),
                            );
                            tensor(
                                `${label}.${i}.${kind}.bias`,
                                slice.subarray(weights),
                                packed.slice(weights),
                            );
                        }
                        offset += size;
                    });
                expect(offset).toBe(gradients.length);
                metrics.forEach((value, i) => {
                    tensor(`iteration.metric.${i}`, actual.metrics.subarray(i, i + 1), [value]);
                });
                ["loss.total", "loss.policy", "loss.value", "loss.entropy"].forEach((label, i) => {
                    tensor(label, actual.terms.subarray(i, i + 1), [last.terms[i]]);
                });
                tensor("normalizer.mean", actual.mean, state.statistics.mean);
                tensor("normalizer.variance", actual.variance, state.statistics.variance);
                tensor("normalizer.deviation", actual.deviation, state.statistics.deviation);
                if (state.valueStatistics)
                    for (const key of ["mean", "variance", "deviation"] as const)
                        tensor(
                            `critic.${key}`,
                            actual.valueNormalizer![key],
                            state.valueStatistics[key],
                        );
                tensor("gae.targets", actual.returns, last.targets);
                tensor("gae.advantages", actual.advantages, last.advantages);
                tensor("forward.policy", actual.logits, last.logits.flat());
                tensor(
                    "forward.value",
                    actual.baselines.subarray(0, last.baselines.length),
                    last.baselines,
                );
                expect([...actual.counters]).toEqual([state.statistics.count, 0, state.step]);
                const worst = Object.entries(errors).sort((x, y) => y[1] - x[1]);
                console.log(
                    `CUDA PPO ${name} worst relative errors ${JSON.stringify(worst.slice(0, 3))}`,
                );
                if (state.valueStatistics) {
                    const largest = Math.max(...last.baselines.map(Math.abs));
                    console.log(
                        `CUDA PPO ${name} critic forward absolute error ${errors["forward.value"] * largest}; limit ${1e-4 * largest}`,
                    );
                }
                expect(failures).toEqual([]);
            }
        },
        600000,
    );

test("CUDA PPO full 983040-sample Cartpole normalizer", async () => {
    const { CUDALearner } = await import("../src");
    const shape = {
        ...PPO_DEFAULTS,
        observations: 5,
        actions: 1,
        epochs: 1,
        minibatches: 1,
        policy: [4],
        value: [4],
    };
    const l = ppoLayout(shape);
    const count = shape.trajectories * shape.steps;
    expect(count).toBe(983040);
    const rollout = new Float32Array(l.oldDistribution + count * 2);
    const oldMean = Float32Array.of(0.1, -0.2, 0.3, -0.4, 0.5);
    const oldVariance = Float32Array.of(8, 9, 10, 11, 12);
    const sums = new Float64Array(5);
    for (let i = 0; i < count; i++)
        for (let j = 0; j < 5; j++) {
            const x = Math.fround(
                0.2 + Math.floor(i / 1024) * 0.001 * (j + 1) + Math.sin(i * 0.73 + j),
            );
            rollout[i * l.row + j] = x;
            sums[j] += x - oldMean[j];
        }
    const mean = Array.from(oldMean, (x, j) => x + sums[j] / (19 + count));
    const variance = Array.from(oldVariance);
    for (let i = 0; i < count; i++)
        for (let j = 0; j < 5; j++) {
            const x = rollout[i * l.row + j];
            variance[j] += (x - oldMean[j]) * (x - mean[j]);
        }
    const deviation = variance.map((x) => Math.sqrt(x / (19 + count)));
    const learner = new CUDALearner(shape, {
        weights: new Float32Array(l.parameters),
        mean: oldMean,
        variance: oldVariance,
        deviation: new Float32Array(5).fill(1),
        counters: Uint32Array.of(19, 0, 0),
    });
    try {
        learner.writeRolloutForTest(
            rollout,
            Uint32Array.from({ length: shape.trajectories }, (_, i) => i),
        );
        learner.updateDevice(shape.trajectories, 0);
        const actual = learner.readCheckpointState();
        for (const [key, wanted] of Object.entries({ mean, variance, deviation }) as [
            "mean" | "variance" | "deviation",
            number[],
        ][]) {
            const error = Math.max(...wanted.map((x, j) => Math.abs(actual[key][j] - x)));
            expect(error / Math.max(...wanted.map(Math.abs)), key).toBeLessThanOrEqual(1e-4);
        }
        expect([...actual.counters]).toEqual([19 + count, 0, 1]);
    } finally {
        learner.dispose();
    }
}, 60_000);

test("CUDA PPO captured saturated actor and entropy sample above 100", async () => {
    const { CUDALearner } = await import("../src");
    const { native } = await import("../src/native");
    const mu = 6.342954158782959,
        rawScale = 50.29890060424805,
        draw = 2.0821533203125;
    const observation = [
        -1.7987415790557861, -0.8402994871139526, -0.5421225428581238, 0.11596958339214325,
        -10.261703491210938,
    ];
    const shape = {
        observations: 5,
        actions: 1,
        policy: [1],
        value: [1],
        trajectories: 1,
        steps: 1,
        minibatches: 1,
        epochs: 1,
    };
    const layout = ppoLayout(shape);
    const state: LearnerState = {
        policy: networkState([
            { weights: [Array(5).fill(0)], bias: [0] },
            { weights: [[0], [0]], bias: [mu, rawScale] },
        ]),
        value: networkState([
            { weights: [Array(5).fill(0)], bias: [0] },
            { weights: [[0]], bias: [0] },
        ]),
        statistics: {
            count: 0,
            mean: Array(5).fill(0),
            variance: Array(5).fill(0),
            deviation: Array(5).fill(1),
        },
        step: 0,
    };
    const pack = (key: "parameters" | "first" | "second") =>
        [state.policy, state.value].flatMap((network) => network[key].flatMap(flatten));
    const initial = {
        weights: new Float32Array(pack("parameters")),
        mean: new Float32Array(5),
        variance: new Float32Array(5),
        deviation: new Float32Array(5).fill(1),
        counters: new Uint32Array(3),
    };
    const close = (name: string, actual: ArrayLike<number>, expected: number[]) => {
        expect(actual.length, name).toBe(expected.length);
        expect(Array.from(actual).every(Number.isFinite), name).toBe(true);
        const scale = Math.max(1e-30, ...expected.map(Math.abs));
        expect(
            Math.max(...expected.map((x, i) => Math.abs(actual[i] - x))) / scale,
            name,
        ).toBeLessThan(1e-4);
    };
    const [inference] = await inferFixture(
        shape,
        initial,
        new Float32Array(observation),
        Float32Array.of(draw),
    );
    expect(inference[1]).toBeGreaterThan(100);
    close("inference", inference, referenceAction(state, observation, [draw]));
    const transition = {
        observation,
        raw: [-28.987403869628906],
        logProbability: 51.47504806518555,
        reward: 0.030183959752321243,
        discount: 1,
        truncation: 0,
    };
    const data = [{ transitions: [transition], terminal: observation }];
    updateStatistics(state.statistics, data);
    const expected = referenceMinibatch(state, data, [[draw]]);
    const rollout = new Float32Array(layout.oldDistribution + 2);
    rollout.set([
        ...observation,
        ...transition.raw,
        transition.logProbability,
        transition.reward,
        1,
        0,
        ...observation,
    ]);
    // This counter key gives the captured draw at index zero through the real entropy generator.
    const key = 1056940250;
    expect(native.noise(key, 0, 1)[0]).toBe(draw);
    const learner = new CUDALearner(shape, initial);
    try {
        learner.writeRolloutForTest(rollout, Uint32Array.of(0));
        learner.updateDevice(1, key);
        const actual = learner.read();
        close("gradients", actual.gradient, [
            ...expected.pg.flatMap(flatten),
            ...expected.vg.flatMap(flatten),
        ]);
        close("parameters", actual.weights, pack("parameters"));
        close("Adam first moment", actual.first, pack("first"));
        close("Adam second moment", actual.second, pack("second"));
        close("loss terms", actual.terms, expected.terms);
    } finally {
        learner.dispose();
    }
});

// The draws are shallot-rl's generator: within 4 float32 ulps of its float64 definition,
// at the start and the end of training's humanoid draws.
test("CUDA entropy draws: shallot-rl's counter-based generator", async () => {
    const { native } = await import("../src/native");
    const count = 16 * 32768 * 30 * humanoid.actions;
    for (const noiseKey of [0, 0x9e3779b9, 12345])
        for (const first of [0, count - 65536]) {
            const drawn = native.noise(noiseKey, first, 65536);
            const expected = entropyNoise(noiseKey, 65536, first);
            let worst = 0;
            for (let i = 0; i < 65536; i++)
                worst = Math.max(
                    worst,
                    Math.abs(drawn[i] - expected[i]) /
                        (2 ** -23 * Math.max(1, Math.abs(expected[i]))),
                );
            expect(worst).toBeLessThanOrEqual(4);
        }
});
