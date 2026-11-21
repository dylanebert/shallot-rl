import { BERKELEY_RESULT, BERKELEY_TASK } from "./berkeley-task";
import { CARTPOLE_TASK } from "./cartpole-task";
import { GO1_RESULT_LAYOUT } from "./go1-layout";
import { GO1_TASK } from "./go1-task";
import { HUMANOID_TASK } from "./humanoid-task";
import { OP3_ACTIONS, OP3_EPISODE_STEPS, OP3_OBSERVATIONS } from "./op3-task";
import { GO1_RECORD_SHAPE } from "./record";

/** Packed results: observation, final observation, reward, terminated, truncated,
 * episode steps, task state, then optional task-specific channels. */
export interface Task {
    readonly observations: number;
    /** Distinct critic observation, when present, in f32 words of each result row. */
    readonly valueObservation?: {
        readonly size: number;
        readonly offset: number;
        readonly final: number;
    };
    readonly actions: number;
    readonly episodeLength: number;
}

export const BERKELEY: Task = {
    observations: BERKELEY_RESULT.observations,
    actions: BERKELEY_TASK.joints.length,
    episodeLength: BERKELEY_TASK.episodeSteps,
    valueObservation: {
        size: BERKELEY_RESULT.valueObservations,
        offset: BERKELEY_RESULT.valueObservation,
        final: BERKELEY_RESULT.finalValueObservation,
    },
};

export const CARTPOLE: Task = {
    observations: CARTPOLE_TASK.observation.size,
    actions: CARTPOLE_TASK.action.size,
    episodeLength: CARTPOLE_TASK.episodeLength,
};

export const HUMANOID: Task = {
    observations: HUMANOID_TASK.observations,
    actions: HUMANOID_TASK.actions,
    episodeLength: HUMANOID_TASK.episodeLength,
};

export const GO1: Task = {
    observations: GO1_RESULT_LAYOUT.observations,
    valueObservation: {
        size: GO1_RESULT_LAYOUT.valueObservations,
        offset: GO1_RESULT_LAYOUT.valueObservation,
        final: GO1_RESULT_LAYOUT.finalValueObservation,
    },
    actions: GO1_RECORD_SHAPE[1],
    episodeLength: GO1_TASK.episodeSteps,
};

export const OP3: Task = {
    observations: OP3_OBSERVATIONS,
    actions: OP3_ACTIONS,
    episodeLength: OP3_EPISODE_STEPS,
};
