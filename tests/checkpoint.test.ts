import { expect, test } from "bun:test";
import { assertFiniteTrainingState } from "../src/checkpoint";

const layout = {
    parameters: 2,
    firstMoment: 2,
    secondMoment: 4,
    mean: 6,
    variance: 8,
    deviation: 10,
};
const reward = { episodeReward: 599, rewardPerStep: 599 / 600 };

test("checkpoint guard accepts finite tensors and reward", () => {
    expect(() => assertFiniteTrainingState(new Float32Array(12), layout, 2, reward)).not.toThrow();
});
test("checkpoint guard accepts evaluator reward with its nested loss dictionary", () => {
    const evaluation = { ...reward, losses: { "training/total_loss": 0.1 } };
    expect(() =>
        assertFiniteTrainingState(new Float32Array(12), layout, 2, evaluation),
    ).not.toThrow();
});
for (const [name, offset] of Object.entries({
    parameters: 0,
    firstMoment: 2,
    secondMoment: 4,
    mean: 6,
    variance: 8,
    deviation: 10,
})) {
    for (const bad of [NaN, Infinity, -Infinity]) {
        test(`checkpoint guard rejects ${name} ${bad} before reporting reward`, () => {
            const values = new Float32Array(12);
            values[offset + 1] = bad;
            expect(() => assertFiniteTrainingState(values, layout, 2, reward)).toThrow(
                `Non-finite ${name}[1]`,
            );
        });
    }
}
for (const name of ["episodeReward", "rewardPerStep"] as const) {
    for (const bad of [NaN, Infinity, -Infinity]) {
        test(`checkpoint guard rejects evaluation ${name} ${bad}`, () => {
            expect(() =>
                assertFiniteTrainingState(new Float32Array(12), layout, 2, {
                    ...reward,
                    [name]: bad,
                }),
            ).toThrow(`Non-finite evaluation ${name}`);
        });
    }
}
