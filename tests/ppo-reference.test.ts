import { expect, test } from "bun:test";
import { ppoFixture, referenceMinibatch, referenceUpdate } from "../src/ppo-reference";

test("reference normalizes and learns from independent critic observations", () => {
    const shape = {
        observations: 2,
        actions: 1,
        trajectories: 2,
        minibatches: 1,
        epochs: 1,
        steps: 2,
        policy: [3],
        value: [3],
    };
    const fixture = ppoFixture(shape, true);
    fixture.state.valueStatistics = structuredClone(fixture.state.statistics);
    for (const [s, trajectory] of fixture.data.entries()) {
        trajectory.valueTerminal = [5 + s, -7];
        for (const [t, transition] of trajectory.transitions.entries())
            transition.valueObservation = [4 + t, -3 - s];
    }
    const shared = structuredClone(fixture);
    for (const trajectory of shared.data) {
        delete trajectory.valueTerminal;
        for (const transition of trajectory.transitions) delete transition.valueObservation;
    }
    referenceUpdate(shape, fixture);
    expect(fixture.state.valueStatistics.mean[0]).toBeCloseTo((19 * Math.fround(0.1) + 18) / 23);
    const state = structuredClone(shared.state);
    referenceMinibatch(state, fixture.data, fixture.noise);
    referenceMinibatch(shared.state, shared.data, shared.noise);
    expect(state.value.first).not.toEqual(shared.state.value.first);
});
