import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import {
    courseCommand,
    forwardAxis,
    forwardProjection,
    forwardReward,
    outsideLateralBound,
    sidewaysProjection,
} from "../src/forward-reward";
import { OP3_ACTIONS, op3Task } from "../src/op3-task";
import { berkeleyReference, berkeleySensors } from "./berkeley-reference";
import { JoystickReference } from "./go1-reference";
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
