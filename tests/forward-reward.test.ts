import { expect, test } from "bun:test";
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
import { berkeleySensors } from "./berkeley-reference";
import { forwardReference } from "./forward-reference";
import { go1Sensors } from "./go1-reference";
import { op3BodySample } from "./op3-reference";

const heading = 0.7;
const axis = forwardAxis({ heading });

test("forward score projects world meters per second onto the configured axis", () => {
    expect(forwardReward(forwardProjection(axis, -3, 1), false, [])).toBeCloseTo(
        (-3 * Math.cos(heading) + Math.sin(heading)) / 3,
        12,
    );
});

test("forward score adds a healthy bonus only while the fall check passes", () => {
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
                healthy: s.up[2] >= 0,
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
                healthy: s.gravity[2] >= p.fall.up && s.height >= p.fall.height,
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
                healthy: s.gravity[2] <= 0,
            };
        },
    ],
] as const) {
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
                expect(words[offset]).toBeCloseTo(course.command[0], 5);
                expect(words[offset + 1]).toBeCloseTo(course.command[1], 5);
                expect(Math.abs(words[offset + 2])).toBeGreaterThan(0);
                expect(flags[base + layout.terminated]).toBe(1);
                expect(s.healthy).toBe(true);
                expect(words[base + layout.reward]).toBeCloseTo(course.reward, 5);
            },
            true,
        );
        expect(count).toBe(1);
        expect(command[0]).toBeGreaterThanOrEqual(Math.cos(0.1));
        expect(Math.abs(command[1])).toBeGreaterThan(1e-4);
        expect(Math.abs(command[1])).toBeLessThanOrEqual(Math.sin(0.1));
        expect(command[2]).toBe(0);
    });
}
