import { test as bunTest, expect } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { GO1_PPO_SHAPE, PPO_DEFAULTS, type PPOShape } from "@dylanebert/shallot-rl";
import {
    entropyNoise,
    flatten,
    ppoFixture,
    referenceBatch,
    referenceUpdate,
} from "@dylanebert/shallot-rl/reference";

const test = bunTest.skipIf(!cudaAvailable());

// Held to shallot-rl's float64 PPO reference at its WebGPU learner's tolerance:
// every tensor within 1e-4 of its largest magnitude.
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
    ["cartpole fresh", { ...cartpole, ...small }, false],
    ["cartpole continued shuffled", { ...cartpole, ...shuffled }, true],
    ["cartpole training minibatch", { ...cartpole, ...minibatch }, true, 0.2],
    ["humanoid fresh", { ...humanoid, ...small }, false],
    ["humanoid continued shuffled", { ...humanoid, ...shuffled }, true],
    ["humanoid clipped ratios", { ...humanoid, ...shuffled }, true, 0, clipped],
    ["humanoid training minibatch", { ...humanoid, ...minibatch }, true, 0.2],
] as [string, PPOShape, boolean, number?, number[]?][])
    test(`CUDA PPO float64 parity: ${name} (host and device)`, async () => {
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
        const run = async (path: "host" | "device") => {
            const learner = new CUDALearner(shape, initial);
            try {
                if (path === "host") {
                    await learner.update({
                        shape,
                        readHost: async () => batch,
                        readValueObservations: async () => values,
                    });
                } else {
                    const critic = values && new Float32Array(values[0].length * values.length);
                    values?.forEach((shard, i) => {
                        critic!.set(shard, i * shard.length);
                    });
                    learner.writeRolloutForTest(batch.rollout, batch.permutation, critic);
                    learner.updateDevice(worlds, noiseKey);
                }
                return [path, learner.read()] as const;
            } finally {
                learner.dispose();
            }
        };
        const actuals = [await run("host"), await run("device")];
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
        for (const [path, actual] of actuals) {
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
                `CUDA PPO ${name} (${path}) worst relative errors ${JSON.stringify(worst.slice(0, 3))}`,
            );
            if (state.valueStatistics) {
                const largest = Math.max(...last.baselines.map(Math.abs));
                console.log(
                    `CUDA PPO ${name} (${path}) critic forward absolute error ${errors["forward.value"] * largest}; limit ${1e-4 * largest}`,
                );
            }
            expect(failures).toEqual([]);
        }
    }, 600000);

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
