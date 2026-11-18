import { expect, test } from "bun:test";
import { assertFiniteTrainingState } from "../src/checkpoint";
import { CPUPolicy } from "../src/cpu-policy";
import { GO1 } from "../src/go1";
import { iterationShape } from "../src/iteration";
import { ppoLayout } from "../src/ppo";

test("Go1 checkpoint has the separate critic input and normalizer", () => {
    const shape = { ...iterationShape(GO1), policy: [2], value: [2] };
    const l = ppoLayout(shape);
    const critic = l.valueNormalizer;
    const failures = [];
    if (l.p.layers[0].input !== 48 || l.v.layers[0].input !== 123 || critic?.size !== 123)
        failures.push("checkpoint input shapes");
    if (critic) {
        const values = new Float32Array(l.checkpointEnd);
        values.fill(1, l.deviation, l.deviation + 48);
        values.fill(1, critic.deviation, critic.deviation + 123);
        const policy = new CPUPolicy(shape, values);
        if (policy.actions(new Float32Array(48)).some((x) => x !== 0))
            failures.push("policy inference depends on value input");
        if (critic.mean < l.deviation + 48 || critic.deviation + 123 !== values.length)
            failures.push("overlapping or missing checkpoint normalizers");
        values[critic.mean + 122] = NaN;
        try {
            assertFiniteTrainingState(values, l, 48, { episodeReward: 0, rewardPerStep: 0 });
            failures.push("checkpoint validation ignored the critic normalizer");
        } catch (error) {
            if (!(error instanceof Error && error.message.includes("valueMean[122]"))) throw error;
        }
    }
    expect(failures).toEqual([]);
});
