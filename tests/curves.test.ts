import { expect, test } from "bun:test";
import { evaluationPoints, lines } from "../web/curves";

test("a line still being written is left for the next read", () => {
    const text = '{"steps":10}\n\n{"steps":20}\n';
    expect(lines(text)).toEqual([{ steps: 10 }, { steps: 20 }]);
    for (let cut = 1; cut < 13; cut++) expect(lines(text.slice(0, -cut))).toEqual([{ steps: 10 }]);
    expect(lines("")).toEqual([]);
});

test("every evaluation has a point, one the metrics lack included", () => {
    const key = "eval/episode_reward_per_step";
    const metrics = [{ steps: 10 }, { steps: 20, [key]: 0.5 }, { steps: 30, [key]: null }];
    const evaluations = [
        { steps: 0, rewardPerStep: 0.25 },
        { steps: 20, rewardPerStep: 0.5 },
        { steps: 40, rewardPerStep: 0.75 },
    ];
    expect(evaluationPoints(metrics, evaluations)).toEqual([
        [0, 0.25],
        [20, 0.5],
        [40, 0.75],
    ]);
    // A run from before evaluations had a file of their own.
    expect(evaluationPoints(metrics, [])).toEqual([[20, 0.5]]);
    expect(evaluationPoints([], [])).toEqual([]);
});
