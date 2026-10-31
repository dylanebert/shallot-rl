import { expect, test } from "bun:test";
import { plotSeries } from "../web/curves";

test("wide positive series use logarithmic values; narrow, zero and negative stay linear", () => {
    const metrics = [1, 10, 100]
        .map(
            (value, i) =>
                JSON.stringify({
                    steps: (i + 1) * 10,
                    "training/total_loss": value,
                    "training/v_loss": value * 10,
                    "training/policy_loss": value - 10,
                    "training/entropy_loss": i,
                    ...(i === 0 ? { "eval/episode_reward_per_step": 0.5 } : {}),
                }) + "\n",
        )
        .join("");
    const curves = plotSeries(metrics, "");
    expect(curves.map((curve) => curve.scale)).toEqual([
        "Linear",
        "Logarithmic",
        "Linear",
        "Logarithmic",
        "Linear",
    ]);
    expect(curves.map((curve) => curve.end)).toEqual([30, 30, 30, 30, 30]);
    expect(curves[0].coordinates[0][0]).toBe(152);
    const y = curves[1].coordinates.map((point) => point[1]);
    expect(y[0] - y[1]).toBeCloseTo(y[1] - y[2]);
});

test("log axes require positive values spanning at least two decades", () => {
    for (const [values, expected] of [
        [[0.29, 0.994], "Linear"],
        [[1, 99.999], "Linear"],
        [[1, 100], "Logarithmic"],
        [[1, 100.001], "Logarithmic"],
        [[0.01, 1], "Logarithmic"],
        [[0, 100], "Linear"],
        [[-1, 100], "Linear"],
        [[1, 1], "Linear"],
        [[], "Linear"],
    ] as const) {
        const metrics = values
            .map((value, steps) => JSON.stringify({ steps, "training/v_loss": value }) + "\n")
            .join("");
        expect(
            plotSeries(metrics, "").find((curve) => curve.key === "training/v_loss")!.scale,
        ).toBe(expected);
    }
});
