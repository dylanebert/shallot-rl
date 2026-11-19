import { GO1_PPO_SHAPE, type PPOShape } from "./ppo";

export interface TrainingSchedule {
    worlds: number;
    requestedSteps: number;
    updatesPerReset: number;
    resetsPerEval: number;
    iterations: number;
    shape?: PPOShape;
    rewardHorizon?: number;
}

export const LEGACY_SCHEDULE = {
    worlds: 2048,
    requestedSteps: 60_000_000,
    updatesPerReset: 1,
    resetsPerEval: 10,
    iterations: 90,
} as const;

const go1 = {
    worlds: 8192,
    requestedSteps: 200_000_000,
    numEvals: 10,
    resetsPerEval: 10,
    // Both environments already scale each reward by .02. Normalize by the
    // scheduled control steps of a 20-second episode, including after a fall.
    rewardHorizon: 1200,
    shape: GO1_PPO_SHAPE,
} as const;
const updatesPerReset = Math.ceil(
    go1.requestedSteps /
        ((go1.numEvals - 1) * go1.resetsPerEval * go1.shape.trajectories * go1.shape.steps),
);

export const GO1_SCHEDULE = {
    ...go1,
    updatesPerReset,
    iterations: (go1.numEvals - 1) * go1.resetsPerEval * updatesPerReset,
};
