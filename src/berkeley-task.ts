import {
    BERKELEY_GROUND_HALF_EXTENT,
    BERKELEY_HOME,
    BODY_LAYOUT,
    berkeleyFootHalfExtents,
    berkeleyJoints,
    berkeleyModel,
} from "@dylanebert/shallot-gpu-physics/rows";

const model = berkeleyModel();
const jointRows = berkeleyJoints(model);
const hz = 60;
const observations = 52;
const valueObservations = 114;
const reward = observations * 2;
const valueObservation = reward + 4;
const scaledTerms = valueObservation + valueObservations * 2;
export const BERKELEY_RESULT = {
    observations,
    valueObservations,
    observation: 0,
    finalObservation: observations,
    reward,
    terminated: reward + 1,
    truncated: reward + 2,
    steps: reward + 3,
    valueObservation,
    finalValueObservation: valueObservation + valueObservations,
    scaledTerms,
    rawTerms: scaledTerms + 21,
    stride: scaledTerms + 42,
} as const;

/** Flat-terrain joystick parameters from Playground d59156e0, at native scale. */
import type { ForwardReward } from "./forward-reward";
import { raceCurriculum, raceGroundHalfExtent } from "./race-reward";

export function berkeleyTask(forwardReward?: ForwardReward) {
    return {
        ...BERKELEY_TASK,
        ...(forwardReward === undefined ? {} : { forwardReward }),
        floor: forwardReward?.race
            ? { ...BERKELEY_TASK.floor, halfExtent: raceGroundHalfExtent }
            : BERKELEY_TASK.floor,
        // The race pushes no one, and no other body's task does.
        pushes: forwardReward?.race
            ? { ...BERKELEY_TASK.pushes, magnitude: [0, 0] as const }
            : BERKELEY_TASK.pushes,
        raceCurriculum: raceCurriculum(0.92, BERKELEY_TASK.reward.trackingSigma),
    };
}

export const BERKELEY_TASK = {
    hz,
    dt: 1 / hz,
    episodeSteps: 1200,
    actionScale: 0.5,
    command: { range: [1, 1, 1], zeroProbability: 0.1, holdSeconds: 501 * 0.02 },
    pushes: { interval: [5, 10], magnitude: [0.1, 2] },
    reset: { translation: 0.5, halfYaw: 1.57, poseScale: [0.5, 1.5], velocity: 0.5 },
    gait: { initialPhase: [0, Math.PI], frequency: [1.25, 1.5] },
    noise: {
        linear: 0.1,
        gyro: 0.2,
        gravity: 0.05,
        angle: [0.03, 0.03, 0.03, 0.05, 0.08, 0.03],
        rate: 1.5,
    },
    floor: { halfExtent: BERKELEY_GROUND_HALF_EXTENT, bottom: -2, top: 0 },
    foot: {
        halfExtents: berkeleyFootHalfExtents,
        bodies: model.flatMap((b, i) => (b.foot ? [i + 1] : [])),
    },
    physics: { ...BODY_LAYOUT, bodyCount: model.length + 1, gravity: 9.81 },
    reward: {
        dt: 0.02,
        cap: 10000,
        trackingSigma: 0.5,
        commandThreshold: 0.1,
        heightTarget: 0.5,
        swingHeight: 0.1,
        phaseSigma: 0.01,
        airTime: [0.2, 0.5],
        softLimitFactor: 0.95,
        weights: {
            trackingLinear: 1,
            trackingAngular: 0.5,
            verticalVelocity: 0,
            horizontalAngularVelocity: -0.15,
            orientation: -1,
            baseHeight: 0,
            torques: -2.5e-5,
            actionRate: -0.01,
            energy: 0,
            feetSlip: -0.25,
            feetClearance: 0,
            feetHeight: 0,
            feetAirTime: 2,
            feetPhase: 1,
            alive: 0,
            termination: -1,
            standStill: 0,
            hipDeviation: -0.25,
            kneeDeviation: -0.1,
            jointLimits: -1,
            pose: -1,
        },
    },
    root: model[0].position,
    rootRotation: model[0].rotation,
    centers: model.map((b) => b.center),
    joints: jointRows.map((j, i) => {
        const b = model[i + 1];
        const part = i % 6;
        return {
            parent: j.a,
            child: j.b,
            frameA: j.frameA,
            frameB: j.frameB,
            offset: b.offset,
            rest: b.rest,
            localFrame: b.localFrame,
            anchor: b.anchor,
            midpoint: b.midpoint,
            ...b.hinge!,
            home: BERKELEY_HOME[i],
            hipDeviation: part < 2,
            kneeDeviation: part === 3,
            poseWeight: part === 2 || part === 3 ? 0.01 : 1,
        };
    }),
} as const;
