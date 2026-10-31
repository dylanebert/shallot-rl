import { expect, test } from "bun:test";
import { plotSeries } from "../web/curves";

test("positive series use logarithmic values; zero and negative series stay linear", () => {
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
        "Logarithmic",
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
