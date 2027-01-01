/** The records of a file of JSON lines, without the last line while it is still being written. */
export function lines(text: string): any[] {
    return text
        .split("\n")
        .slice(0, -1)
        .filter((line) => line.trim())
        .map((line) => JSON.parse(line));
}

/** Evaluation reward per step at each step evaluated. The metrics lack the initial evaluation and one made at the wall cap. */
export function evaluationPoints(metrics: any[], evaluations: any[]): [number, number][] {
    const points = new Map<number, number>();
    for (const row of metrics) points.set(row.steps, row["eval/episode_reward_per_step"]);
    for (const row of evaluations) points.set(row.steps, row.rewardPerStep);
    return [...points]
        .filter(([steps, reward]) => Number.isFinite(steps) && Number.isFinite(reward))
        .sort(([a], [b]) => a - b);
}
