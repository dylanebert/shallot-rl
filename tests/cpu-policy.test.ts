import { expect, test } from "bun:test";
import { CPUPolicy } from "../src/cpu-policy";
import { ppoLayout } from "../src/ppo";
import { flatten, ppoFixture, referenceAction } from "../src/ppo-reference";

for (const [observations, actions, tolerance] of [
    [5, 1, 2e-5],
    [67, 21, 5e-6],
]) {
    test(`CPU checkpoint policy agrees with float64 deterministic actions (${observations} by ${actions})`, () => {
        const shape = {
            observations,
            actions,
            policy: [32, 32, 32, 32],
            value: [4],
            trajectories: 2,
            minibatches: 1,
            epochs: 1,
            steps: 1,
        };
        const { state } = ppoFixture(shape, true);
        const layout = ppoLayout(shape);
        const checkpoint = new Float32Array(layout.checkpointEnd);
        state.policy.parameters.forEach((layer, i) => {
            checkpoint.set(flatten(layer), layout.p.layers[i].weight);
        });
        checkpoint.set(state.statistics.mean, layout.mean);
        checkpoint.set(state.statistics.deviation, layout.deviation);
        const policy = new CPUPolicy(shape, checkpoint);
        expect(policy.values.length).toBe(layout.deviation + observations);
        for (let i = 0; i < 128; i++) {
            const input = Float32Array.from(
                { length: observations },
                (_, j) => Math.sin((i * observations + j) * 2.73) * (j % 4 === 0 ? 100 : 2),
            );
            const expected = referenceAction(state, [...input], Array(actions).fill(0));
            const actual = policy.actions(input);
            expect(actual.length).toBe(actions);
            for (let j = 0; j < actions; j++) {
                expect(Math.abs(actual[j] - expected[j])).toBeLessThanOrEqual(tolerance);
            }
        }
        expect(() => policy.actions(new Float32Array(observations - 1))).toThrow(
            "Observation size mismatch",
        );
        checkpoint[layout.deviation + observations - 1] = 0;
        expect(() => new CPUPolicy(shape, checkpoint)).toThrow("Invalid normalizer deviation");
    });
}
