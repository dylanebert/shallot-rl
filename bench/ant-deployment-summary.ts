export type Exit = "hop" | "low" | "horizon";

export function antDeploymentSummary(returns: ArrayLike<number>, exits: Exit[], horizon: number) {
    const episodeReturns = Array.from(returns);
    const scores = episodeReturns.map((reward) => reward / horizon);
    const episodes = scores.length;
    const rewardPerStep = scores.reduce((sum, score) => sum + score, 0) / episodes;
    const standardError = Math.sqrt(
        scores.reduce((sum, score) => sum + (score - rewardPerStep) ** 2, 0) /
            (episodes * (episodes - 1)),
    );
    return {
        episodes,
        rewardPerStep,
        standardError,
        hops: exits.filter((exit) => exit === "hop").length,
        lowExits: exits.filter((exit) => exit === "low").length,
        episodeReturns,
        exits,
    };
}
