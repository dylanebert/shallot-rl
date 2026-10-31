export const series = [["eval/episode_reward_per_step", "Evaluation reward per step"]] as const;
export function curvePoints(text: string, key: string): [number, number][] {
    return text
        .split("\n")
        .slice(0, -1)
        .flatMap((line) => {
            if (!line.trim()) return [];
            const record = JSON.parse(line);
            return Number.isFinite(record.steps) && Number.isFinite(record[key])
                ? [[record.steps, record[key]]]
                : [];
        });
}
export function trainingPoints(
    metrics: string,
    evaluations: string,
    key: string,
): [number, number][] {
    const points = curvePoints(metrics, key);
    if (!key.startsWith("eval/")) return points;
    const initial = evaluations
        .split("\n")
        .slice(0, -1)
        .filter(Boolean)
        .map((line) => JSON.parse(line))
        .find((record) => record.steps === 0);
    return initial ? [[0, initial.rewardPerStep], ...points] : points;
}
