import {
    GO1_FOOT,
    GO1_GROUND_HALF_EXTENT,
    GO1_KP,
    go1Model,
} from "@dylanebert/shallot-gpu-physics/rows";

const model = go1Model();
const controlHz = 60;

/** Parameters of the flat Go1 joystick task, in the translated y-up scene. */
import type { ForwardReward } from "./forward-reward";
import { raceCurriculum, raceGroundHalfExtent } from "./race-reward";

export function go1Task(forwardReward?: ForwardReward) {
    return {
        ...GO1_TASK,
        ...(forwardReward === undefined ? {} : { forwardReward }),
        floor: forwardReward?.race
            ? { ...GO1_TASK.floor, halfExtent: raceGroundHalfExtent }
            : GO1_TASK.floor,
        raceCurriculum: raceCurriculum(1.39, GO1_TASK.reward.trackingSigma),
    };
}

export const GO1_TASK = {
    command: {
        range: [1.5, 0.8, 1.2],
        nonzeroProbability: [0.9, 0.25, 0.5],
        replaceProbability: 0.5,
        meanWaitSteps: 300,
    },
    reset: {
        translation: 0.5,
        halfYaw: 1.57,
        linearVelocity: 0.5,
        angularVelocity: 0.5,
        pivotHeight: model[0].position[1],
    },
    observationNoise: { linear: 0.1, gyro: 0.2, gravity: 0.05, jointAngle: 0.03, jointRate: 1.5 },
    actionScale: 0.5,
    driveGain: GO1_KP,
    imuSite: [-0.01592, -0.06659, -0.00617],
    footSite: GO1_FOOT.center,
    footRadius: GO1_FOOT.radius,
    footBodies: model.flatMap((body, i) => (body.foot ? [i + 1] : [])),
    floor: { halfExtent: GO1_GROUND_HALF_EXTENT, bottom: -2, top: 0 },
    gravity: 9.81,
    controlHz,
    controlDt: 1 / controlHz,
    episodeSteps: 1200,
    reward: {
        dt: 0.02,
        cap: 10000,
        commandThreshold: 0.01,
        trackingSigma: 0.25,
        kneePoseFactor: 0.1,
        swingHeight: 0.1,
        airTime: 0.1,
        softLimitFactor: 0.95,
        weights: {
            linearTracking: 1,
            yawTracking: 0.5,
            verticalVelocity: -0.5,
            horizontalSpin: -0.05,
            tilt: -5,
            standStill: -1,
            fall: -1,
            pose: 0.5,
            force: -0.0002,
            actionRate: -0.01,
            power: -0.001,
            slip: -0.1,
            clearance: -2,
            swing: -0.2,
            air: 0.1,
            limits: -1,
        },
    },
} as const;
