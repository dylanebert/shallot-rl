import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { BERKELEY_RESULT, BERKELEY_TASK } from "../src/berkeley-task";
import type { CPUPolicy } from "../src/cpu-policy";
import {
    courseCommand,
    forwardAxis,
    forwardProjection,
    forwardReward,
    outsideLateralBound,
    sidewaysProjection,
} from "../src/forward-reward";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import { runStandardBerkeley, runStandardGo1, runStandardOp3 } from "../src/index";
import { OP3_ACTIONS, OP3_RESULT, op3Task } from "../src/op3-task";
import { berkeleyReference, berkeleySensors } from "./berkeley-reference";
import { forwardReference } from "./forward-reference";
import { go1Sensors, JoystickReference } from "./go1-reference";
import { op3BodySample, op3Reference } from "./op3-reference";

const heading = 0.7;
const axis = forwardAxis({ heading });

test.each([false, true])(
    "Go1 forward ends on low height or a non-finite gyro (gyro: %s)",
    (badGyro) => {
        const rows = new Float32Array(14 * BODY_LAYOUT.stride);
        for (let body = 1; body < 14; body++)
            rows[body * BODY_LAYOUT.stride + BODY_LAYOUT.rotation + 3] = 1;
        rows[BODY_LAYOUT.stride + BODY_LAYOUT.position + 1] = badGyro ? 0.28 : 0.23;
        const ref = new JoystickReference(0, 0, {});
        ref.reset();
        const after = rows.slice();
        if (badGyro) after[BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity] = NaN;
        const result = ref.step(rows, after, Array(12).fill(0));
        expect(result.terminated).toBe(1);
        expect(result.reward).toBe(0);
    },
);

test.each([false, true])(
    "OP3 forward ignores tilt but rejects a non-finite angle (angle: %s)",
    (badAngle) => {
        const p = op3Task(1.83, {});
        const zero = Array(OP3_ACTIONS).fill(0);
        const sample = op3BodySample(
            p,
            new Float32Array(p.physics.bodyCount * p.physics.stride),
        ).sensors(zero, zero);
        const result = op3Reference(
            p,
            {
                ...sample,
                height: 0.4,
                gravity: [1, 0, 0],
                angles: badAngle ? [NaN, ...sample.angles.slice(1)] : sample.angles,
            },
            {
                command: [0, 0, 0],
                last: zero,
                previous: zero,
                observation: [],
                commandAge: 0,
                episodeAge: 0,
                start: [0, 0, 0],
            },
            zero,
            Array(49).fill(0),
        );
        expect(result.terminated).toBe(badAngle);
        expect(result.reward).toBeCloseTo(badAngle ? 0 : 1 / 3, 12);
    },
);

test.each([false, true])(
    "Berkeley forward ends on low height or non-finite foot velocity (foot: %s)",
    (badFoot) => {
        const zero = Array(12).fill(0);
        const sample = berkeleySensors(new Float32Array(14 * BODY_LAYOUT.stride), undefined, zero);
        const result = berkeleyReference(
            {
                ...sample,
                height: badFoot ? 0.515 : 0.43,
                gravity: [0, 0, -1],
                footVelocity: badFoot
                    ? [
                          [NaN, 0, 0],
                          [0, 0, 0],
                      ]
                    : sample.footVelocity,
            },
            {
                command: [0, 0, 0],
                phase: [0, 0],
                lastAction: zero,
                air: [0, 0],
                peak: [0, 0],
                contact: [false, false],
            },
            zero,
            Array(33).fill(0),
            1,
            {},
            sample.origin,
        );
        expect(result.terminated).toBe(true);
        expect(result.reward).toBe(0);
    },
);

test("scaled OP3 clips then noises forward command slots in command units", () => {
    const p = op3Task(1.83, {});
    const zero = Array(OP3_ACTIONS).fill(0);
    const sample = op3BodySample(
        p,
        new Float32Array(p.physics.bodyCount * p.physics.stride),
    ).sensors(zero, zero);
    const noise = Array(49).fill(0.5);
    const { observation } = op3Reference(
        p,
        { ...sample, origin: [0, 0, 1000], facing: [1, 0, 0] },
        {
            command: [0, 0, 0],
            last: zero,
            previous: zero,
            observation: [],
            commandAge: 0,
            episodeAge: 0,
            start: [0, 0, 0],
        },
        zero,
        noise,
    );
    const units = p.reward.commandUnits;
    expect(observation.slice(6, 9)).toEqual([
        1 + p.noise * units[0] * 0.5,
        p.noise * units[1] * 0.5,
        p.observationClip * units[2] + p.noise * units[2] * 0.5,
    ]);
});

test.each([NaN, Infinity])("Berkeley forward rejects a nonfinite joint rate (%s)", (rate) => {
    const zero = Array(12).fill(0);
    const sample = berkeleySensors(new Float32Array(14 * 68), undefined, zero);
    const result = berkeleyReference(
        { ...sample, height: 0.515, gravity: [0, 0, -1], rates: [rate, ...zero.slice(1)] },
        {
            command: [0, 0, 0],
            phase: [0, 0],
            lastAction: zero,
            air: [0, 0],
            peak: [0, 0],
            contact: [false, false],
        },
        zero,
        Array(33).fill(0),
        1,
        {},
        sample.origin,
    );
    expect(result.terminated).toBe(true);
    expect(result.reward).toBe(0);
});

test("forward score projects world meters per second onto the configured axis", () => {
    expect(forwardReward(forwardProjection(axis, -3, 1), false, [])).toBeCloseTo(
        (-3 * Math.cos(heading) + Math.sin(heading)) / 3,
        12,
    );
});

test("forward score adds a bonus only while healthy", () => {
    expect(forwardReward(0, true, [])).toBeCloseTo(1 / 3, 12);
    expect(forwardReward(0, false, [])).toBe(0);
});

test("forward score subtracts squared actions without clamping", () => {
    expect(forwardReward(0, false, [0.5, -0.75])).toBeCloseTo(-0.8125 / 6, 12);
});

test("invalid velocity on a fallen body cannot send a NaN reward to the learner", () => {
    expect(forwardReward(Number.NaN, false, [0.5])).toBeCloseTo(-0.25 / 6, 12);
});

test("course command encodes relative heading and signed lateral world meters", () => {
    const lateral = sidewaysProjection(axis, 2, -1);
    const command = courseCommand([0, 0, 1], heading, lateral);
    expect(command[0]).toBeCloseTo(Math.sin(heading), 12);
    expect(command[1]).toBeCloseTo(Math.cos(heading), 12);
    expect(command[2]).toBeCloseTo(-Math.cos(heading) - 2 * Math.sin(heading), 12);
});

test("lateral bound is symmetric, strict and optional", () => {
    const options = { lateralBound: 0.72 };
    expect(outsideLateralBound(options, -0.721)).toBe(true);
    expect(outsideLateralBound(options, 0.721)).toBe(true);
    expect(outsideLateralBound(options, 0.72)).toBe(false);
    expect(outsideLateralBound(options, -0.72)).toBe(false);
    expect(outsideLateralBound({}, -2)).toBe(false);
});

for (const [run, actions, scale, layout, slot, sample] of [
    [
        runStandardGo1,
        12,
        1,
        GO1_RESULT_LAYOUT,
        45,
        (rows: Float32Array) => {
            const s = go1Sensors(rows);
            return {
                origin: s.origin,
                facing: s.facing,
                velocity: s.originVelocity,
                healthy: s.origin[1] > 0.2397,
            };
        },
    ],
    [
        runStandardOp3,
        OP3_ACTIONS,
        1.83,
        OP3_RESULT,
        6,
        (rows: Float32Array) => {
            const p = op3Task(1.83);
            const s = op3BodySample(p, rows).sensors([], []);
            const [x, minusZ, y] = s.globalVelocity;
            return {
                origin: s.origin!,
                facing: s.facing!,
                velocity: [x, y, -minusZ],
                healthy: s.height > p.fall.height,
            };
        },
    ],
    [
        runStandardBerkeley,
        BERKELEY_TASK.joints.length,
        1,
        BERKELEY_RESULT,
        9,
        (rows: Float32Array) => {
            const s = berkeleySensors(rows, undefined, []);
            return {
                origin: s.origin,
                facing: s.facing,
                velocity: s.imu,
                healthy: s.height > 0.444,
            };
        },
    ],
] as const) {
    test(`${run.name} ends on the first frame below the forward torso height bound`, async () => {
        const action = new Float32Array(actions).fill(
            run === runStandardGo1 ? 1 : run === runStandardOp3 ? 0.6 : 0,
        );
        const policy = { scale, forwardReward: {}, actions: () => action } as unknown as CPUPolicy;
        let healthyFrames = 0;
        let fallFrames = 0;
        await run(
            policy,
            1,
            42,
            (frame) => {
                const words = new Float32Array(
                    frame.buffer,
                    frame.byteOffset,
                    frame.byteLength / 4,
                );
                const flags = new Uint32Array(frame.buffer, frame.byteOffset, words.length);
                const base = words.length - layout.stride;
                const s = sample(words.subarray(0, base - actions));
                expect(flags[base + layout.terminated]).toBe(Number(!s.healthy));
                if (s.healthy) healthyFrames++;
                else fallFrames++;
            },
            true,
        );
        expect(healthyFrames).toBeGreaterThan(0);
        expect(fallFrames).toBe(1);
    });

    test(`${run.name} resets along the course and scores the final body even on lateral termination`, async () => {
        const forwardReward = { heading, lateralBound: 0 };
        const command: number[] = [];
        const action = Float32Array.from({ length: actions }, (_, i) => (i % 2 ? 0.3 : -0.2));
        const policy = {
            scale,
            forwardReward,
            actions(obs: Float32Array) {
                command.push(...obs.slice(slot, slot + 3));
                return action;
            },
        } as unknown as CPUPolicy;
        let count = 0;
        await run(
            policy,
            1,
            42,
            (frame) => {
                count++;
                const words = new Float32Array(
                    frame.buffer,
                    frame.byteOffset,
                    frame.byteLength / 4,
                );
                const flags = new Uint32Array(frame.buffer, frame.byteOffset, words.length);
                const base = words.length - layout.stride;
                const s = sample(words.subarray(0, base - actions));
                const course = forwardReference(
                    forwardReward,
                    s.origin,
                    s.origin,
                    s.facing,
                    s.velocity,
                    s.healthy,
                    Array.from(action),
                );
                const offset = base + layout.finalObservation + slot;
                if (run === runStandardOp3) {
                    const p = op3Task(scale);
                    for (let k = 0; k < 2; k++) {
                        const error = Math.abs(words[offset + k] - course.command[k]);
                        expect(error).toBeGreaterThan(1e-4);
                        expect(error).toBeLessThan(p.noise * p.reward.commandUnits[k]);
                    }
                } else {
                    expect(words[offset]).toBeCloseTo(course.command[0], 5);
                    expect(words[offset + 1]).toBeCloseTo(course.command[1], 5);
                }
                expect(Math.abs(words[offset + 2])).toBeGreaterThan(0);
                expect(flags[base + layout.terminated]).toBe(1);
                expect(s.healthy).toBe(true);
                expect(words[base + layout.reward]).toBeCloseTo(course.reward!, 5);
            },
            true,
        );
        expect(count).toBe(1);
        if (run === runStandardOp3) {
            const p = op3Task(scale);
            expect(command[0]).toBeGreaterThanOrEqual(
                Math.cos(0.1) - p.noise * p.reward.commandUnits[0],
            );
            expect(Math.abs(command[1])).toBeLessThanOrEqual(
                Math.sin(0.1) + p.noise * p.reward.commandUnits[1],
            );
            expect(Math.abs(command[2])).toBeGreaterThan(1e-4);
            expect(Math.abs(command[2])).toBeLessThan(p.noise * p.reward.commandUnits[2]);
        } else {
            expect(command[0]).toBeGreaterThanOrEqual(Math.cos(0.1));
            expect(Math.abs(command[1])).toBeGreaterThan(1e-4);
            expect(Math.abs(command[1])).toBeLessThanOrEqual(Math.sin(0.1));
            expect(command[2]).toBe(0);
        }
    });
}
