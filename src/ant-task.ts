import { ANT_ACTION_COUNT, antScale } from "@dylanebert/shallot-gpu-physics/rows";
import type { PPOShape } from "./ppo";

const observations = 1 + 4 + ANT_ACTION_COUNT + 6 + ANT_ACTION_COUNT;
const reward = 2 * observations;

/** Result row offsets in 32-bit words. Flags and steps are u32. */
export const ANT_RESULT_LAYOUT = {
    stride: reward + 10,
    observations,
    observation: 0,
    finalObservation: observations,
    reward,
    terminated: reward + 1,
    truncated: reward + 2,
    steps: reward + 3,
    forward: reward + 4,
    survive: reward + 5,
    control: reward + 6,
    contact: reward + 7,
    previousX: reward + 8,
    rng: reward + 9,
} as const;

/** Brax Ant's notebook batch and default network widths. */
export const ANT_PPO_SHAPE = {
    observations,
    actions: ANT_ACTION_COUNT,
    trajectories: 2048 * 32,
    steps: 5,
    minibatches: 32,
    epochs: 4,
    policy: [32, 32, 32, 32],
    value: [256, 256, 256, 256, 256],
    learningRate: 3e-4,
    // Preserve Brax's time horizons: three 60 Hz steps per Brax control step.
    discounting: 0.9899,
    gaeLambda: 0.98305,
    rewardScaling: 10,
} as const satisfies PPOShape;

/** Brax 0.14.2 ant.py defaults, at Shallot's step and the scene's scale. */
export function antTask(scale = 1) {
    const units = antScale(scale);
    const dt = 1 / 60;
    const braxDt = 0.05;
    const weight = dt / braxDt;
    return {
        actions: ANT_ACTION_COUNT,
        observations,
        episodeSteps: Math.max(1, Math.round((50 * units.time) / dt)),
        minHeight: 0.2 * units.length,
        maxHeight: units.length,
        forwardPerDisplacement: weight / (dt * units.linearVelocity),
        surviveReward: weight,
        controlWeight: 0.5 * weight,
        contactReward: 0,
        positionNoise: 0.1 * units.length,
        angleNoise: 0.1,
        linearNoise: 0.1 * units.linearVelocity,
        angularNoise: 0.1 * units.angularVelocity,
    };
}
