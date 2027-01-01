export interface CheckpointLayout {
    parameters: number;
    firstMoment: number;
    secondMoment: number;
    mean: number;
    variance: number;
    deviation: number;
    valueNormalizer?: { size: number; mean: number; variance: number; deviation: number };
}

/** Refuse a checkpoint with a tensor no run could resume or report from. */
export function assertFiniteTrainingState(
    values: ArrayLike<number>,
    layout: CheckpointLayout,
    observations: number,
): void {
    const critic = layout.valueNormalizer;
    const spans = {
        parameters: [0, layout.parameters],
        firstMoment: [layout.firstMoment, layout.parameters],
        secondMoment: [layout.secondMoment, layout.parameters],
        mean: [layout.mean, observations],
        variance: [layout.variance, observations],
        deviation: [layout.deviation, observations],
        ...(critic
            ? {
                  valueMean: [critic.mean, critic.size],
                  valueVariance: [critic.variance, critic.size],
                  valueDeviation: [critic.deviation, critic.size],
              }
            : {}),
    };
    for (const [name, [offset, count]] of Object.entries(spans)) {
        for (let i = 0; i < count; i++) {
            if (!Number.isFinite(values[offset + i]))
                throw new Error(`Non-finite ${name}[${i}]; refusing to report evaluation reward`);
        }
    }
}

export function assertFiniteEvaluation(reward: { episodeReward: number; rewardPerStep: number }) {
    for (const [name, value] of Object.entries({
        episodeReward: reward.episodeReward,
        rewardPerStep: reward.rewardPerStep,
    })) {
        if (!Number.isFinite(value))
            throw new Error(`Non-finite evaluation ${name}; refusing to report evaluation reward`);
    }
}
