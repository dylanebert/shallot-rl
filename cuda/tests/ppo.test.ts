import { test as bunTest, expect } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    ANT_PPO_SHAPE,
    BERKELEY_PPO_SHAPE,
    GO1_PPO_SHAPE,
    OP3_PPO_SHAPE,
    PPO_DEFAULTS,
    type PPOShape,
    ppoLayout,
} from "@dylanebert/shallot-rl";
import {
    entropyNoise,
    flatten,
    type LearnerState,
    networkState,
    referenceAction,
    referenceMinibatch,
    updateStatistics,
} from "@dylanebert/shallot-rl/reference";

import { inferFixture } from "./inference-fixture";
import { ppoParity } from "./ppo-parity";

const test = bunTest.skipIf(!cudaAvailable());

const networks = { policy: PPO_DEFAULTS.policy, value: PPO_DEFAULTS.value };
const cartpole = { observations: 5, actions: 1, ...networks };
const humanoid = { observations: 67, actions: 21, ...networks };
const small = { trajectories: 4, steps: 3, minibatches: 1, epochs: 1 };
const shuffled = { trajectories: 6, steps: 5, minibatches: 3, epochs: 2 };
// First-update ratios just below, inside and just above Brax's clipping interval [0.7, 1.3],
// so moving either bound past them, or dropping the clip, changes the update; the test
// asserts every side meets advantages of both signs in the minibatch it compares.
const clipped = [0.6, 1.1, 1.4];
// 1,050 samples: the sums run over 17 chunks of rows, the last one short, at every hidden
// width the kernels treat apart. Training's minibatches are in the full tier.
const chunked = { trajectories: 50, steps: 21, minibatches: 1, epochs: 1, maxGradNorm: 0.01 };
for (const [name, shape, continued, observationShift = 0, ratios] of [
    [
        "many chunks",
        {
            ...chunked,
            observations: 9,
            valueObservations: 14,
            actions: 3,
            policy: [512, 32],
            value: [128, 256],
        },
        true,
        0.2,
    ],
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
    ["Go1 configured", { ...GO1_PPO_SHAPE, ...small }, true, 0, [0.73, 0.98, 1.1, 1.31]],
    [
        "Go1 configured with active clipping",
        { ...GO1_PPO_SHAPE, ...small, maxGradNorm: 0.01 },
        true,
        0,
        [0.73, 0.98, 1.1, 1.31],
    ],
    [
        "Berkeley continued shuffled",
        { ...BERKELEY_PPO_SHAPE, ...shuffled },
        true,
        0,
        [0.75, 0.98, 1.1, 1.25],
    ],
    ["OP3 continued shuffled", { ...OP3_PPO_SHAPE, ...shuffled }, true],
    [
        "OP3 race-scale GAE",
        {
            ...OP3_PPO_SHAPE,
            ...shuffled,
            discounting: 0.97 ** (1 / Math.sqrt(1.83)),
            gaeLambda: 0.95 ** (1 / Math.sqrt(1.83)),
        },
        true,
    ],
    ["Ant continued shuffled", { ...ANT_PPO_SHAPE, ...shuffled }, true],
    ["cartpole fresh", { ...cartpole, ...small }, false],
    ["cartpole continued shuffled", { ...cartpole, ...shuffled }, true],
    ["humanoid fresh", { ...humanoid, ...small }, false],
    ["humanoid continued shuffled", { ...humanoid, ...shuffled }, true],
    ["humanoid clipped ratios", { ...humanoid, ...shuffled }, true, 0, clipped],
] as [string, PPOShape, boolean, number?, number[]?][])
    ppoParity(name, shape, continued, observationShift, ratios);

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
