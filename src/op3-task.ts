import {
    BODY_LAYOUT,
    OP3_CONTROL,
    OP3_GROUND_HALF_EXTENT,
    OP3_HOME,
    op3Joints,
    op3Model,
    op3Scale,
} from "@dylanebert/shallot-gpu-physics/rows";

export const OP3_ACTIONS = OP3_HOME.length;
export const OP3_FRAME = 9 + 2 * OP3_ACTIONS;
export const OP3_OBSERVATIONS = 3 * OP3_FRAME;
export const OP3_EPISODE_STEPS = 1200;

const reward = 2 * OP3_OBSERVATIONS;
const scaledTerms = reward + 4;
export const OP3_RESULT = {
    observations: OP3_OBSERVATIONS,
    observation: 0,
    finalObservation: OP3_OBSERVATIONS,
    reward,
    terminated: reward + 1,
    truncated: reward + 2,
    steps: reward + 3,
    scaledTerms,
    rawTerms: scaledTerms + 12,
    command: scaledTerms + 24,
    stride: scaledTerms + 27,
} as const;

/** Playground Op3Joystick at d59156e0, with the port's 60 Hz step. */
import type { ForwardReward } from "./forward-reward";
import { raceCurriculum, raceGroundHalfExtent } from "./race-reward";

export function op3Task(scale = 1, forwardReward?: ForwardReward) {
    const f = op3Scale(scale);
    const model = op3Model(scale);
    const hz = 60;
    return {
        hz,
        dt: 1 / hz,
        episodeSteps: Math.round(OP3_EPISODE_STEPS * f.time),
        actionScale: 0.3,
        controlBound: OP3_CONTROL,
        command: {
            lower: [-0.6 * f.linearVelocity, -0.8 * f.linearVelocity, -0.7 * f.angularVelocity],
            upper: [1.5 * f.linearVelocity, 0.8 * f.linearVelocity, 0.7 * f.angularVelocity],
            zeroProbability: 0.1,
            holdSteps: Math.round(501 * 0.02 * f.time * hz),
        },
        // Sampled at reset in Playground, but never applied to the dynamics.
        kicks: {
            waitSeconds: [f.time, 3 * f.time],
            durationSeconds: [0.05 * f.time, 0.2 * f.time],
            velocity: [f.linearVelocity, 5 * f.linearVelocity],
        },
        // Native-unit amplitudes; velocity channels multiply these by their race-scale units.
        noise: 0.05,
        observationClip: 100,
        ...(forwardReward === undefined ? {} : { forwardReward }),
        fall: { up: 0.85, height: 0.21 * f.length },
        floor: {
            halfExtent: forwardReward?.race
                ? raceGroundHalfExtent
                : OP3_GROUND_HALF_EXTENT * f.length,
            bottomDepth: 2 * f.length,
        },
        raceCurriculum: raceCurriculum(0.54, 0.25 * f.linearVelocity ** 2),
        physics: { ...BODY_LAYOUT, bodyCount: model.length + 1 },
        root: model[0].position,
        rootRotation: model[0].rotation,
        centers: model.map((body) => body.center),
        feet: model.flatMap((body, i) =>
            body.feet.length
                ? [{ body: i + 1, site: [0.04 * f.length, 0, -0.025 * f.length], boxes: body.feet }]
                : [],
        ),
        joints: op3Joints(scale, model).map((joint, i) => ({ ...joint, home: OP3_HOME[i] })),
        reward: {
            dt: 0.02,
            cap: 10000,
            linearSigma: 0.25 * f.linearVelocity ** 2,
            angularSigma: 0.25 * f.angularVelocity ** 2,
            commandThreshold: 0.1,
            commandUnits: [f.linearVelocity, f.linearVelocity, f.angularVelocity],
            terminationSteps: Math.round(500 * 0.02 * f.time * hz),
            clearanceHeight: 0.07 * f.length,
            weights: {
                trackingLinear: 1.5,
                trackingAngular: 0.8,
                verticalVelocity: -2 / f.linearVelocity ** 2,
                horizontalAngularVelocity: -0.05 / f.angularVelocity ** 2,
                orientation: -5,
                torques: -0.0002 / f.torque,
                actionRate: -0.01,
                zeroCommand: -0.5,
                termination: -1,
                feetSlip: -0.1 / f.linearVelocity ** 2,
                feetClearance: 0,
                energy: -0.0001 / (f.torque * f.angularVelocity),
            },
        },
    } as const;
}
