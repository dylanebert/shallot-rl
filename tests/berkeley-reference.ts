// Float64 task arithmetic transcribed from Playground d59156e0's joystick.py
// and gait.py (Apache-2.0). Sensor samples precede task-history advancement.

import {
    BERKELEY_GROUND_HALF_EXTENT,
    BODY_LAYOUT,
    berkeleyFootHalfExtents,
    berkeleyJoints,
    berkeleyModel,
    conjugate,
    qmul,
    rotate,
    twistAngle,
} from "@dylanebert/shallot-gpu-physics/rows";

type Vec = readonly [number, number, number];
type Feet<T> = readonly [T, T];

export interface BerkeleySample {
    localVelocity: Vec;
    gyro: Vec;
    gravity: Vec;
    accelerometer: Vec;
    globalVelocity: Vec;
    globalAngularVelocity: Vec;
    height: number;
    angles: readonly number[];
    rates: readonly number[];
    forces: readonly number[];
    footPosition: Feet<Vec>;
    footHeight: Feet<number>;
    footVelocity: Feet<Vec>;
    contact: Feet<boolean>;
}

export interface BerkeleyHistory {
    command: Vec;
    phase: Feet<number>;
    lastAction: readonly number[];
    air: Feet<number>;
    peak: Feet<number>;
    contact: Feet<boolean>;
}

// Joystick evaluates observations and reward with the old phase, then
// advances it even on done. The default wrapper replaces data/obs, not info.
export function berkeleyAdvancePhase(phase: Feet<number>, frequency: number): Feet<number> {
    const turn = 2 * Math.PI;
    const advance = (p: number) => ((p + (turn * frequency) / 60 + Math.PI) % turn) - Math.PI;
    return [advance(phase[0]), advance(phase[1])];
}

// The wrapper keeps joystick info on both fall and timeout; only the
// joystick's own termination clears command age before the next step.
export function berkeleyCommandClock(age: number, fallen: boolean) {
    const renew = age + 1 > 600;
    return { renew, age: fallen || renew ? 0 : age + 1 };
}

export function berkeleyPushDue(step: number, interval: number) {
    return step % interval === 0;
}

import { type ForwardReward, forwardMinimumHeight } from "../src/forward-reward";
import { forwardReference } from "./forward-reference";

const home = [
    -0.071, 0.103, -0.463, 0.983, -0.35, 0.126, 0.071, -0.103, -0.463, 0.983, -0.35, -0.126,
];
const limits = [
    [-0.610865, 0.610865],
    [-0.610865, 0.610865],
    [-1.74533, 0.523599],
    [0, 2.0944],
    [-0.523599, 0.698132],
    [-0.523599, 0.523599],
];
const noiseScale = [0.03, 0.03, 0.03, 0.05, 0.08, 0.03];
const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);
const abs = (xs: readonly number[]) => sum(xs.map(Math.abs));
const square = (xs: readonly number[]) => sum(xs.map((x) => x ** 2));
const feet = <T>(f: (k: 0 | 1) => T): Feet<T> => [f(0), f(1)];

const model = berkeleyModel();
const joints = berkeleyJoints(model);
const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec, b: Vec): Vec => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const zUp = ([x, y, z]: Vec): Vec => [x, -z, y];
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const angle = (a: readonly number[], b: readonly number[], i: number) => {
    const j = joints[i];
    const qa = qmul(a, j.frameA);
    const qb = qmul(b, j.frameB);
    return twistAngle(qmul(conjugate(qa), qb)) + model[i + 1].midpoint;
};

/** Read the translated IMU and foot sites from one world's finalized rows. */
export function berkeleySensors(
    rows: Float32Array,
    previousImu: Vec | undefined,
    forces: readonly number[],
    forward?: ForwardReward,
): BerkeleySample & { imu: Vec; origin: Vec; facing: Vec } {
    const row = (body: number, offset: number) => body * BODY_LAYOUT.stride + offset;
    const vector = (body: number, lane: number): Vec => {
        const i = row(body, lane);
        return [rows[i], rows[i + 1], rows[i + 2]];
    };
    const rotation = (body: number) => Array.from(rows.subarray(row(body, 4), row(body, 4) + 4));
    const angular = (body: number) => vector(body, BODY_LAYOUT.angularVelocity);
    const com = (body: number) => vector(body, BODY_LAYOUT.position);
    const lever = (body: number): Vec =>
        rotate(rotation(body), model[body - 1].center).map((x) => -x) as [number, number, number];
    const velocity = (body: number): Vec =>
        add(vector(body, BODY_LAYOUT.linearVelocity), cross(angular(body), lever(body)));
    const q = conjugate(rotation(1));
    const imu = velocity(1);
    const delta = previousImu ? sub(imu, previousImu) : [0, 0, 0];
    const halfExtent = forward?.race ? 256 : BERKELEY_GROUND_HALF_EXTENT;
    const footBodies = [7, 13];
    const footPosition = feet((k) => add(com(footBodies[k]), lever(footBodies[k])));
    return {
        imu,
        origin: add(com(1), lever(1)),
        facing: rotate(rotation(1), [1, 0, 0]),
        localVelocity: rotate(q, imu),
        gyro: rotate(q, angular(1)),
        gravity: rotate(q, [0, -1, 0]),
        accelerometer: rotate(q, [delta[0] * 60, delta[1] * 60 + 9.81, delta[2] * 60]),
        globalVelocity: zUp(imu),
        globalAngularVelocity: zUp(angular(1)),
        height: add(com(1), lever(1))[1],
        angles: joints.map(({ a, b }, i) => angle(rotation(a), rotation(b), i)),
        rates: joints.map(({ a, b, frameA }) =>
            dot(sub(angular(b), angular(a)), rotate(rotation(a), rotate(frameA, [0, 0, 1]))),
        ),
        forces,
        footPosition,
        footHeight: feet((k) => footPosition[k][1]),
        footVelocity: feet((k) => zUp(velocity(footBodies[k]))),
        contact: feet((k) => {
            // Geometric sensor proxy: a transformed foot-box vertex inside the finite floor.
            const body = footBodies[k];
            const q = rotation(body);
            const center = footPosition[k];
            const [x, y, z] = berkeleyFootHalfExtents;
            for (const a of [-x, x])
                for (const b of [-y, y])
                    for (const c of [-z, z]) {
                        const [vx, vy, vz] = add(center, rotate(q, [a, b, c]));
                        if (
                            vy <= 0 &&
                            vy >= -2 &&
                            Math.abs(vx) <= halfExtent &&
                            Math.abs(vz) <= halfExtent
                        )
                            return true;
                    }
            return false;
        }),
    };
}

/** The position drive samples before physics and holds its force for this frame. */
export function berkeleyReferenceForce(before: Float32Array, action: readonly number[]) {
    return berkeleySensors(before, undefined, []).angles.map((x, i) => {
        const h = model[i + 1].hinge!;
        const target = Math.fround(Math.fround(home[i]) + 0.5 * action[i]);
        return clamp(
            h.kp * (clamp(target, Math.fround(h.range[0]), Math.fround(h.range[1])) - x),
            -h.maxForce,
            h.maxForce,
        );
    });
}

function desiredHeight(phase: number) {
    const x = (phase + Math.PI) / (2 * Math.PI);
    const t = x <= 0.5 ? 2 * x : 2 * x - 1;
    const bezier = t ** 3 + 3 * t ** 2 * (1 - t);
    return 0.1 * (x <= 0.5 ? bezier : 1 - bezier);
}

/** Noise is in observation order: one signed unit draw per noisy lane. */
export function berkeleyReference(
    s: BerkeleySample & { origin?: Vec; facing?: Vec },
    h: BerkeleyHistory,
    action: readonly number[],
    noise: readonly number[],
    steps: number,
    forward?: ForwardReward,
    start?: Vec,
) {
    const fallen =
        (forward
            ? s.height <= forwardMinimumHeight(model[0].position[1]) ||
              ![
                  ...s.localVelocity,
                  ...s.gyro,
                  ...s.accelerometer,
                  ...s.forces,
                  ...s.footVelocity.flat(),
                  ...s.footPosition.flat(),
                  ...h.air,
                  ...s.origin!,
                  ...s.facing!,
                  ...h.lastAction,
                  ...h.phase,
              ].every(Number.isFinite)
            : s.gravity[2] > 0) ||
        [
            ...s.angles,
            ...s.rates,
            s.height,
            ...s.globalVelocity,
            ...s.globalAngularVelocity,
            ...s.gravity,
        ].some((value) => (forward ? !Number.isFinite(value) : Number.isNaN(value)));
    const course =
        forward &&
        forwardReference(
            forward,
            start!,
            s.origin!,
            s.facing!,
            [s.globalVelocity[0], s.globalVelocity[2], -s.globalVelocity[1]],
            !fallen,
            action,
        );
    const air = feet((k) => h.air[k] + 1 / 60);
    const peak = feet((k) => Math.max(h.peak[k], s.footHeight[k]));
    const first = feet((k) => h.air[k] > 0 && (s.contact[k] || h.contact[k]));
    const error = s.angles.map((x, i) => x - home[i]);
    const policy = [
        ...s.localVelocity.map((x, i) => x + noise[i] * 0.1),
        ...s.gyro.map((x, i) => x + noise[3 + i] * 0.2),
        ...s.gravity.map((x, i) => x + noise[6 + i] * 0.05),
        ...(course?.command ?? h.command),
        ...error.map((x, i) => x + noise[9 + i] * noiseScale[i % 6]),
        ...s.rates.map((x, i) => x + noise[21 + i] * 1.5),
        ...h.lastAction,
        ...h.phase.map(Math.cos),
        ...h.phase.map(Math.sin),
    ];
    const value = [
        ...policy,
        ...s.gyro,
        ...s.accelerometer,
        ...s.gravity,
        ...s.localVelocity,
        ...s.globalAngularVelocity,
        ...error,
        ...s.rates,
        s.height,
        ...s.forces,
        ...s.contact.map(Number),
        ...s.footVelocity.flat(),
        ...air,
    ];
    const done = fallen || course?.outside === true || course?.invalid === true;
    const command = course?.raceCommand ?? h.command;
    const commandLength = Math.hypot(...command);
    const raw = [
        Math.exp(-square(command.slice(0, 2).map((x, i) => x - s.localVelocity[i])) / 0.5),
        Math.exp(-((command[2] - s.gyro[2]) ** 2) / 0.5),
        s.globalVelocity[2] ** 2,
        square(s.globalAngularVelocity.slice(0, 2)),
        square(s.gravity.slice(0, 2)),
        (s.height - 0.5) ** 2,
        abs(s.forces),
        square(action.map((a, i) => a - h.lastAction[i])),
        sum(s.rates.map((rate, i) => Math.abs(rate * s.forces[i]))),
        Math.hypot(...s.globalVelocity.slice(0, 2)) * sum(s.contact.map(Number)),
        sum(
            feet(
                (k) =>
                    Math.abs(s.footHeight[k] - 0.1) *
                    Math.sqrt(Math.hypot(...s.footVelocity[k].slice(0, 2))),
            ),
        ),
        sum(feet((k) => (first[k] ? (peak[k] / 0.1 - 1) ** 2 : 0))),
        commandLength > 0.1 ? sum(feet((k) => (first[k] ? Math.min(air[k] - 0.2, 0.3) : 0))) : 0,
        Math.exp(-square(feet((k) => s.footHeight[k] - desiredHeight(h.phase[k]))) / 0.01),
        1,
        Number(done),
        commandLength < 0.1 ? abs(error) : 0,
        Math.abs(command[1]) > 0.1 ? abs([error[0], error[1], error[6], error[7]]) : 0,
        abs([error[3], error[9]]),
        sum(
            s.angles.map((x, i) => {
                const [lo, hi] = limits[i % 6];
                const inset = 0.025 * (hi - lo);
                return Math.max(0, lo + inset - x, x - hi + inset);
            }),
        ),
        sum(error.map((x, i) => x ** 2 * (i % 6 === 2 || i % 6 === 3 ? 0.01 : 1))),
    ];
    const scales = [
        1, 0.5, 0, -0.15, -1, 0, -2.5e-5, -0.01, 0, -0.25, 0, 0, 2, 1, 0, -1, 0, -0.25, -0.1, -1,
        -1,
    ];
    if (forward?.race) scales[0] *= forward.race.target / forward.race.start;
    const terms = raw.map((r, i) => r * scales[i] * 0.02);
    const total = sum(terms);
    return {
        policy,
        value,
        raw,
        terms,
        // Unlike Playground's clip, CUDA's fmin/fmax clamp maps a NaN total to zero.
        reward: course?.reward ?? (Number.isNaN(total) ? 0 : clamp(total, 0, 10000)),
        terminated: done,
        truncated: !done && steps === 1200,
        nextAir: feet((k) => (s.contact[k] ? 0 : air[k])),
        nextPeak: feet((k) => (s.contact[k] ? 0 : peak[k])),
    };
}
