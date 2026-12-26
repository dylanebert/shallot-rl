import { ANT_PPO_SHAPE, antTask } from "./ant-task";
import { BERKELEY_TASK } from "./berkeley-task";
import { OP3_EPISODE_STEPS } from "./op3-task";
import { BERKELEY_PPO_SHAPE, GO1_PPO_SHAPE, OP3_PPO_SHAPE, type PPOShape } from "./ppo";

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
function joystickSchedule<
    T extends {
        requestedSteps: number;
        numEvals: number;
        resetsPerEval: number;
        shape: PPOShape;
    },
>(config: T) {
    const { requestedSteps, numEvals, resetsPerEval, shape } = config;
    const resets = (numEvals - 1) * resetsPerEval;
    const updatesPerReset = Math.ceil(requestedSteps / (resets * shape.trajectories * shape.steps));
    return { ...config, updatesPerReset, iterations: resets * updatesPerReset };
}

function raceHorizon(scale: number, shape: { discounting: number; gaeLambda: number }) {
    const power = 1 / Math.sqrt(scale);
    return { discounting: shape.discounting ** power, gaeLambda: shape.gaeLambda ** power };
}

export function forwardSchedule(schedule: TrainingSchedule & { shape: PPOShape }, scale = 1) {
    return { ...schedule, shape: { ...schedule.shape, ...raceHorizon(scale, ANT_PPO_SHAPE) } };
}

/**
 * A race asks for speeds a body needs about 2 s to reach, and the joystick's 0.55 s horizon scored standing
 * above running from a reset. High-speed locomotion trains at 0.99 a step at 50 Hz, which is this at 60 Hz.
 */
const raceDiscount = 0.9917;

export function raceTrainingSchedule(schedule: TrainingSchedule & { shape: PPOShape }, scale = 1) {
    const discounting = raceDiscount ** (1 / Math.sqrt(scale));
    return { ...schedule, shape: { ...schedule.shape, discounting } };
}

function raceSchedule(
    scale: number,
    config: {
        worlds: number;
        requestedSteps: number;
        numEvals: number;
        resetsPerEval: number;
        rewardHorizon: number;
        shape: PPOShape & { discounting: number; gaeLambda: number };
    },
) {
    const time = Math.sqrt(scale);
    return joystickSchedule({
        ...config,
        requestedSteps: Math.round(config.requestedSteps * Math.max(1, time)),
        shape: {
            ...config.shape,
            ...raceHorizon(scale, config.shape),
        },
    });
}

export function antSchedule(scale = 1, rewardHorizon = antTask(scale).episodeSteps) {
    return raceSchedule(scale, {
        worlds: 4096,
        requestedSteps: 50_000_000,
        numEvals: 10,
        resetsPerEval: 1,
        rewardHorizon,
        shape: ANT_PPO_SHAPE,
    });
}

export const BERKELEY_SCHEDULE = joystickSchedule({
    worlds: BERKELEY_PPO_SHAPE.trajectories,
    requestedSteps: 150_000_000,
    numEvals: 15,
    resetsPerEval: 10,
    rewardHorizon: BERKELEY_TASK.episodeSteps,
    shape: BERKELEY_PPO_SHAPE,
});

export const GO1_SCHEDULE = joystickSchedule(go1);
export function op3Schedule(scale = 1, rewardHorizon = OP3_EPISODE_STEPS) {
    return raceSchedule(scale, {
        worlds: OP3_PPO_SHAPE.trajectories,
        requestedSteps: 200_000_000,
        numEvals: 10,
        resetsPerEval: 10,
        rewardHorizon,
        shape: { ...OP3_PPO_SHAPE, gaeLambda: 0.95 },
    });
}
