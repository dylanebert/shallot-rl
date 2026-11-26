import { conjugate, qmul, rotate, twistAngle } from "@dylanebert/shallot-gpu-physics/rows";
import { OP3_FRAME, type op3Task } from "../src/op3-task";

import { forwardReference } from "./forward-reference";

type Task = ReturnType<typeof op3Task>;
type V = readonly number[];
export interface Op3Sample {
    // Playground coordinates: z is up. Angles are continuous, not principal twists.
    gyro: V;
    gravity: V;
    localVelocity: V;
    globalVelocity: V;
    globalSpin: V;
    height: number;
    origin?: V;
    facing?: V;
    angles: V;
    rates: V;
    forces: V;
    feet: readonly { velocity: V; height: number; contact: boolean }[];
}
export interface Op3History {
    command: V;
    last: V;
    previous: V;
    observation: V;
    commandAge: number;
    episodeAge: number;
    start?: V;
}
const sq = (x: number) => x * x;
const sum = (x: V) => x.reduce((a, b) => a + b, 0);
const norm2 = (x: V) => sum(x.map(sq));
type Triple = [number, number, number];
type Rotation = [number, number, number, number];
const add = (a: V, b: V) => a.map((x, i) => x + b[i]) as Triple;
const sub = (a: V, b: V) => a.map((x, i) => x - b[i]) as Triple;
const cross = (a: V, b: V): Triple => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const zup = ([x, y, z]: V): Triple => [x, -z, y];

/** Adapt the port's final body rows to Playground's sensor conventions. */
export function op3BodySample(p: Task, rows: Float32Array) {
    const l = p.physics;
    const row = (body: number, lane: number, count: number) =>
        Array.from(rows.subarray(body * l.stride + lane, body * l.stride + lane + count));
    const q = (b: number) => row(b, l.rotation, 4) as Rotation;
    const spin = (b: number) => row(b, l.angularVelocity, 3);
    const lever = (b: number, local: V) => rotate(q(b), sub(local, p.centers[b - 1]));
    const point = (b: number, local: V) => add(row(b, l.position, 3), lever(b, local));
    const velocity = (b: number, local: V) =>
        add(row(b, l.linearVelocity, 3), cross(spin(b), lever(b, local)));
    const v = velocity(1, [0, 0, 0]);
    const twists = p.joints.map((j) =>
        twistAngle(qmul(conjugate(qmul(q(j.a), j.frame)), qmul(q(j.b), j.frame))),
    );
    return {
        twists,
        sensors(angles: V, forces: V): Op3Sample {
            return {
                angles,
                forces,
                gyro: rotate(conjugate(q(1)), spin(1) as Triple),
                gravity: zup(rotate(q(1), [0, 0, 1])),
                height: point(1, [0, 0, 0])[1],
                origin: point(1, [0, 0, 0]),
                facing: rotate(q(1), [1, 0, 0]),
                localVelocity: rotate(conjugate(q(1)), v),
                globalVelocity: zup(v),
                globalSpin: zup(spin(1)),
                rates: p.joints.map((j) => {
                    const axis = rotate(qmul(q(j.a), j.frame), [0, 0, 1]);
                    return sum(sub(spin(j.b), spin(j.a)).map((x, i) => x * axis[i]));
                }),
                feet: p.feet.map(({ body, site, boxes }) => ({
                    velocity: zup(velocity(body, site)),
                    height: point(body, site)[1],
                    contact: boxes.some(({ center, halfExtents }) =>
                        Array.from({ length: 8 }, (_, i) =>
                            point(
                                body,
                                add(
                                    center,
                                    halfExtents.map((x, j) => (i & (1 << j) ? x : -x)),
                                ),
                            ),
                        ).some(
                            ([x, y, z]) =>
                                y <= 0 &&
                                y >= -p.floor.bottomDepth &&
                                Math.abs(x) <= p.floor.halfExtent &&
                                Math.abs(z) <= p.floor.halfExtent,
                        ),
                    ),
                })),
            };
        },
    };
}

/** Float64 transcription of Op3Joystick._get_obs, _get_reward and _get_termination. */
export function op3Reference(p: Task, s: Op3Sample, h: Op3History, action: V, uniformNoise: V) {
    const fallen = p.forwardReward
        ? s.height <= p.fall.height ||
          ![
              s.height,
              ...s.gyro,
              ...s.gravity,
              ...s.angles,
              ...s.origin!,
              ...s.facing!,
              ...h.last,
              ...h.observation.slice(0, 2 * OP3_FRAME),
          ].every(Number.isFinite)
        : s.height < p.fall.height || s.gravity[2] < p.fall.up;
    const course =
        p.forwardReward &&
        forwardReference(
            p.forwardReward,
            h.start!,
            s.origin!,
            s.facing!,
            [s.globalVelocity[0], s.globalVelocity[2], -s.globalVelocity[1]],
            !fallen,
            action,
        );
    const frame = [
        ...s.gyro,
        ...s.gravity,
        ...(course?.command ?? h.command),
        ...s.angles.map((q, i) => q - p.joints[i].home),
        ...h.last,
    ];
    const observation = [
        ...frame.map((v, i) => {
            const [linear, , angular] = p.reward.commandUnits;
            const units = [angular, angular, angular, 1, 1, 1, linear, linear, angular];
            const unit = units[i] ?? 1;
            const bound = p.observationClip * unit;
            return Math.max(-bound, Math.min(bound, v)) + p.noise * unit * uniformNoise[i];
        }),
        ...h.observation.slice(0, 2 * OP3_FRAME),
    ];
    const terminated =
        fallen ||
        course?.outside === true ||
        course?.invalid === true ||
        s.angles.some((q) => q < -p.controlBound || q > p.controlBound);
    const r = p.reward;
    const command = course?.raceCommand ?? h.command;
    const raw = {
        trackingLinear: Math.exp(
            -(sq(command[0] - s.localVelocity[0]) + sq(command[1] - s.localVelocity[1])) /
                r.linearSigma,
        ),
        trackingAngular: Math.exp(-sq(command[2] - s.gyro[2]) / r.angularSigma),
        verticalVelocity: sq(s.globalVelocity[2]),
        horizontalAngularVelocity: norm2(s.globalSpin.slice(0, 2)),
        orientation: norm2(s.gravity.slice(0, 2)),
        torques: Math.sqrt(norm2(s.forces)) + sum(s.forces.map(Math.abs)),
        actionRate: sum(
            action.map((a, i) => sq(a - h.last[i]) + sq(a - 2 * h.last[i] + h.previous[i])),
        ),
        zeroCommand:
            Math.sqrt(norm2(command.map((x, i) => x / r.commandUnits[i]))) < r.commandThreshold
                ? norm2(action)
                : 0,
        termination: Number(terminated && h.commandAge < r.terminationSteps),
        feetSlip: sum(s.feet.map((f) => (f.contact ? norm2(f.velocity.slice(0, 2)) : 0))),
        feetClearance: sum(
            s.feet.map(
                (f) =>
                    sq(f.height - r.clearanceHeight) *
                    Math.sqrt(Math.hypot(...f.velocity.slice(0, 2))),
            ),
        ),
        energy: sum(s.forces.map((f, i) => Math.abs(f) * Math.abs(s.rates[i]))),
    };
    const scaled = Object.entries(raw).map(([key, term]) => {
        const race = p.forwardReward?.race;
        return (
            term *
            r.weights[key as keyof typeof raw] *
            (key === "trackingLinear" && race ? race.target / race.start : 1)
        );
    });
    return {
        observation,
        raw,
        scaled,
        reward: course?.reward ?? Math.max(0, Math.min(r.cap, sum(scaled) * r.dt)),
        terminated,
        truncated: h.episodeAge + 1 >= p.episodeSteps && !terminated,
    };
}
