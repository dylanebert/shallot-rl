import { test as bunTest, expect } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import type { PPOShape } from "@dylanebert/shallot-rl";
import {
    flatten,
    ppoFixture,
    referenceAction,
    referenceBatch,
    referenceUpdate,
} from "@dylanebert/shallot-rl/reference";
import { inferFixture } from "./inference-fixture";

const test = bunTest.skipIf(!cudaAvailable());

// Each tensor must be within 1e-4 of its largest reference magnitude.
export function ppoParity(
    name: string,
    shape: PPOShape,
    continued: boolean,
    observationShift = 0,
    ratios?: number[],
) {
    test(`CUDA PPO float64 parity: ${name}`, async () => {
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
        const inputs = fixture.data.flatMap((seq) => seq.transitions.map((row) => row.observation));
        const n = (shape.trajectories * shape.steps) / shape.minibatches;
        const inference =
            n <= 30
                ? await (async () => {
                      const rows = inputs.slice(0, n);
                      const noise = fixture.noise
                          .slice(0, n)
                          .map((row, i) => row.map((x) => Math.fround(i % 3 === 0 ? 12 * x : x)));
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
    }, 600000);
}
