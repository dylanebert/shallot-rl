import { expect, test } from "bun:test";
import { CPUPolicy } from "../src/cpu-policy";
import { ppoLayout } from "../src/ppo";
import { flatten, ppoFixture, referenceAction } from "../src/ppo-reference";

test("seeded CPU actions repeat and match the checkpoint's pre-tanh moments", () => {
    const shape = {
        observations: 1,
        actions: 3,
        policy: [],
        value: [4],
        trajectories: 2,
        minibatches: 1,
        epochs: 1,
        steps: 1,
    };
    const layout = ppoLayout(shape);
    const checkpoint = new Float32Array(layout.checkpointEnd);
    const loc = [0.25, -0.5, 0.125];
    const scaleLogits = [-20, -1, 0.5];
    checkpoint.set([...loc, ...scaleLogits], layout.p.layers[0].bias);
    checkpoint[layout.deviation] = 1;
    const race = { heading: 0.7, race: { target: 2, start: 1 } };
    const policy = new CPUPolicy(shape, checkpoint, 1.83, race);
    // A runner scores the task its policy names.
    expect(policy.sampled(0)).toMatchObject({ scale: 1.83, forwardReward: race });
    const observation = [1];
    const lane = policy.sampled(0);
    const repeat = policy.sampled(0);
    const other = policy.sampled(1);
    const first = lane.actions(observation);
    expect(first).not.toEqual(other.actions(observation));
    expect(first).toEqual(repeat.actions(observation));
    const count = 50_000;
    const sums = loc.map(() => 0);
    const squares = loc.map(() => 0);
    for (let i = 0; i < count; i++) {
        const draw = lane.actions(observation);
        expect(draw).toEqual(repeat.actions(observation));
        for (let j = 0; j < loc.length; j++) {
            const raw = Math.atanh(draw[j]);
            sums[j] += raw;
            squares[j] += raw * raw;
        }
    }
    for (let j = 0; j < loc.length; j++) {
        const mean = sums[j] / count;
        const deviation = Math.sqrt(squares[j] / count - mean * mean);
        const expected = Math.log1p(Math.exp(scaleLogits[j])) + 0.001;
        expect(Math.abs(mean - loc[j]) / expected).toBeLessThan(0.015);
        expect(Math.abs(deviation / expected - 1)).toBeLessThan(0.015);
    }
});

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
