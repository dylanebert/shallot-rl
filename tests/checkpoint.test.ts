import { expect, test } from "bun:test";
import { assertFiniteEvaluation, assertFiniteTrainingState } from "../src/checkpoint";
import { CPUPolicy, loadPolicy } from "../src/cpu-policy";
import { encodeCheckpoint, initialPPOState } from "../src/initial-checkpoint";
import { GO1_PPO_SHAPE, ppoLayout } from "../src/ppo";

const shape = { ...GO1_PPO_SHAPE, policy: [2], value: [2] };
const layout = ppoLayout(shape);
const critic = layout.valueNormalizer!;
const fresh = () => new Float32Array(encodeCheckpoint(shape, initialPPOState(shape, 0)));

/** Each tensor a checkpoint holds, in its order. */
const tensors: [name: string, offset: number, size: number][] = [
    ["parameters", 0, layout.parameters],
    ["firstMoment", layout.firstMoment, layout.parameters],
    ["secondMoment", layout.secondMoment, layout.parameters],
    ["mean", layout.mean, 48],
    ["variance", layout.variance, 48],
    ["deviation", layout.deviation, 48],
    ["valueMean", critic.mean, 123],
    ["valueVariance", critic.variance, 123],
    ["valueDeviation", critic.deviation, 123],
];

test("a checkpoint is refused for one bad word at either end of any tensor", () => {
    expect(() => assertFiniteTrainingState(fresh(), layout, 48)).not.toThrow();
    for (const [name, offset, size] of tensors)
        for (const i of [0, size - 1])
            for (const bad of [NaN, Infinity, -Infinity]) {
                const values = fresh();
                values[offset + i] = bad;
                expect(() => assertFiniteTrainingState(values, layout, 48)).toThrow(
                    new Error(`Non-finite ${name}[${i}]; refusing to report evaluation reward`),
                );
            }
});

test("no tensor of a checkpoint overlaps another, and the last ends it", () => {
    let end = 0;
    for (const [, offset, size] of tensors) {
        expect(offset).toBeGreaterThanOrEqual(end);
        end = offset + size;
    }
    expect(layout.checkpointEnd).toBe(end);
    expect([layout.p.layers[0].input, layout.v.layers[0].input]).toEqual([48, 123]);
});

test("an evaluation is refused for either score", () => {
    const reward = { episodeReward: 599, rewardPerStep: 1 };
    expect(() => assertFiniteEvaluation(reward)).not.toThrow();
    for (const name of ["episodeReward", "rewardPerStep"] as const)
        for (const bad of [NaN, Infinity, -Infinity])
            expect(() => assertFiniteEvaluation({ ...reward, [name]: bad })).toThrow(
                new Error(`Non-finite evaluation ${name}; refusing to report evaluation reward`),
            );
});

test("a policy is refused for any checkpoint it could not run", () => {
    const changed = (at: number, value: number) => {
        const values = fresh();
        values[at] = value;
        return values;
    };
    for (const [args, message] of [
        [[shape, fresh(), 0], "Invalid checkpoint scale"],
        [[shape, fresh(), NaN], "Invalid checkpoint scale"],
        [[{ ...shape, observations: 0 }, fresh()], "Invalid policy dimensions"],
        [[{ ...shape, actions: 1.5 }, fresh()], "Invalid policy dimensions"],
        [[{ ...shape, valueObservations: 0 }, fresh()], "Invalid policy dimensions"],
        [[shape, fresh().subarray(0, layout.checkpointEnd - 1)], "Incomplete checkpoint"],
        [[shape, changed(layout.checkpointEnd - 1, NaN)], "Non-finite checkpoint"],
        [[shape, changed(layout.deviation + 47, 0)], "Invalid normalizer deviation"],
        [[shape, changed(critic.deviation + 122, -1)], "Invalid normalizer deviation"],
    ] as [ConstructorParameters<typeof CPUPolicy>, string][])
        expect(() => new CPUPolicy(...args)).toThrow(new Error(message));
    const policy = new CPUPolicy(shape, fresh());
    expect(() => policy.action(new Float32Array(48))).toThrow(
        new Error("Use actions() for a multi-action policy"),
    );
    expect(() => policy.actions(new Float32Array(47))).toThrow(
        new Error("Observation size mismatch"),
    );
});

test.each([
    ["go1/seed-0-final", 48, 12],
    ["humanoid/seed-0-final", 67, 21],
    ["humanoid/cuda-seed-4-final", 67, 21],
] as const)("the trained policy %s still loads", async (name, observations, actions) => {
    const path = `${import.meta.dir}/fixtures/${name}`;
    for (const suffix of ["", ".bin", ".json"]) {
        const policy = await loadPolicy(path + suffix);
        expect([policy.shape.observations, policy.shape.actions]).toEqual([observations, actions]);
        expect(policy.actions(new Float32Array(observations))).toHaveLength(actions);
    }
});
