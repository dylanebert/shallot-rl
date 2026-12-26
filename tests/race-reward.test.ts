import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { BERKELEY_RESULT, berkeleyTask } from "../src/berkeley-task";
import { forwardParameters, raceCommand, raceTracking } from "../src/forward-reward";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import { go1Task } from "../src/go1-task";
import { OP3_ACTIONS, OP3_RESULT, op3Task } from "../src/op3-task";
import { runStandardBerkeley } from "../src/standard-berkeley";
import { runStandardGo1 } from "../src/standard-go1";
import { runStandardOp3 } from "../src/standard-op3";
import { type CourseEpisode, summarizeCourseEpisodes } from "../src/training-backend";
import {
    type BerkeleyHistory,
    berkeleyReference,
    berkeleyReferenceForce,
    berkeleySensors,
} from "./berkeley-reference";
import { go1Sensors, JoystickReference } from "./go1-reference";
import { op3BodySample, op3Reference } from "./op3-reference";

import { raceStarts } from "./race-starts";

const race = (body: keyof typeof raceStarts) => ({
    heading: 0.7,
    race: { target: 0.8, start: raceStarts[body] },
});
const forward = race("go1");
const held = [-0.3, 0.2, 0.5] as const;

test("the held target earns full linear tracking both straight and 90 degrees from the course", () => {
    const target = 1.3;
    for (const [facing, local] of [
        [
            [1, 0, 0],
            [target, 0],
        ],
        [
            [0, 0, 1],
            [0, target],
        ],
    ]) {
        const [x, y, yaw] = raceCommand(target, facing, 0);
        expect(Math.exp(-((x - local[0]) ** 2 + (y - local[1]) ** 2) / 0.25)).toBeCloseTo(1, 12);
        expect(yaw).toBe(0);
    }
});

test("a priced facing keeps its share of tracking pay at every target, on either side", () => {
    const at = (degrees: number, target: number) => {
        const a = (degrees * Math.PI) / 180;
        const race = { target, start: 0.5, facing: 0.25 };
        const straight = raceTracking(race, [1, 0, 0], 0);
        return raceTracking(race, [Math.cos(a), 0, Math.sin(a)], 0) / straight;
    };
    for (const target of [0.5, 5.56]) {
        expect(at(10, target)).toBeCloseTo(0.614, 3);
        expect(at(-10, target)).toBeCloseTo(0.614, 3);
        expect(at(2, target)).toBeGreaterThan(0.98);
    }
    // Free by default, and the short way round when the course heading wraps.
    expect(raceTracking({ target: 1, start: 0.5 }, [0, 0, 1], 0)).toBe(2);
    expect(raceTracking({ target: 1, start: 1, facing: 0.25 }, [-1, 0, 0], -Math.PI)).toBeCloseTo(
        1,
    );
});

test("the race target is appended to the existing forward parameter lanes", () => {
    const lanes = forwardParameters(forward, true, 0.3);
    expect(lanes.subarray(0, 10)).toEqual(
        forwardParameters({ heading: forward.heading }, true, 0.3),
    );
    expect(lanes[10]).toBe(forward.race.target);
    expect(lanes[11]).toBe(forward.race.start);
});

test("forward speed charges every episode its full time limit, including backward displacement", () => {
    expect(
        summarizeCourseEpisodes(
            [
                [10, 5],
                [-1, 1],
                [9, 9],
            ],
            6,
        ),
    ).toEqual({ episodeReward: 5, forwardSpeed: 1 });
});

const result = (frame: Uint8Array, stride: number, actions: number) => {
    const words = new Float32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
    const at = words.length - stride;
    return { words, at, rows: words.subarray(0, at - actions) };
};
const atPoint = { point: [120, 0] as const };
const sideways = (origin: ArrayLike<number>) =>
    (origin[2] - atPoint.point[1]) * Math.cos(forward.heading) -
    (origin[0] - atPoint.point[0]) * Math.sin(forward.heading);
const look = (words: Float32Array, start: number, expected: readonly number[], digits: number) => {
    for (let i = 0; i < expected.length; i++)
        expect(words[start + i]).toBeCloseTo(expected[i], digits);
};

test.each([
    [
        "go1",
        runStandardGo1,
        1,
        12,
        GO1_RESULT_LAYOUT,
        GO1_RESULT_LAYOUT.terms,
        GO1_RESULT_LAYOUT.stride,
    ],
    [
        "op3",
        runStandardOp3,
        1.83,
        OP3_ACTIONS,
        OP3_RESULT,
        OP3_RESULT.scaledTerms,
        OP3_RESULT.rawTerms,
    ],
    [
        "berkeley",
        runStandardBerkeley,
        1,
        12,
        BERKELEY_RESULT,
        BERKELEY_RESULT.scaledTerms,
        BERKELEY_RESULT.rawTerms,
    ],
] as const)(
    "%s standard scales only linear tracking with the target/start ratio",
    async (body, run, scale, actions, layout, from, to) => {
        const raceStart = raceStarts[body];
        const termsAt = async (target: number, start: number) => {
            const terms: Float32Array[] = [];
            await run(
                {
                    scale,
                    forwardReward: {
                        lateralBound: 0,
                        heading: forward.heading,
                        race: { target, start },
                    },
                    actions: () => new Float32Array(actions).fill(0.2),
                },
                1,
                42,
                (frame) => {
                    const { words, at } = result(frame, layout.stride, actions);
                    terms.push(words.slice(at + from, at + to));
                },
                true,
                held,
            );
            expect(terms).toHaveLength(1);
            return terms[0];
        };
        // Normalize at each target using a unit multiplier: changing the target also
        // changes the tracking error, even on an identical trajectory.
        let previousOther: number[] | undefined;
        for (const target of [1.25 * raceStart, 1.5 * raceStart]) {
            const [unit, ...otherUnit] = await termsAt(target, target);
            const [linear, ...other] = await termsAt(target, raceStart);
            expect(unit).toBeGreaterThan(1e-5);
            expect(linear).toBeCloseTo(unit * (target / raceStart), 6);
            expect(other).toEqual(otherUnit);
            if (previousOther) expect(other).toEqual(previousOther);
            previousOther = other;
        }
    },
    5000,
);

test("Go1 standard race terms, return and course slots match the reference on the extended ground", async () => {
    const p = go1Task(forward);
    expect(p.floor.halfExtent).toBe(256);
    expect(p.raceCurriculum).toEqual({ start: 0.5, step: 0.25, cap: 5.56 });
    const ref = new JoystickReference(42, 1, forward);
    ref.reset();
    const action = Array<number>(12).fill(0);
    let before: Float32Array | undefined;
    let count = 0;
    const r = GO1_RESULT_LAYOUT;
    await runStandardGo1(
        { scale: 1, forwardReward: forward, actions: () => Float32Array.from(action) },
        1,
        42,
        (frame) => {
            const { words, at, rows } = result(frame, r.stride, action.length);
            if (++count > 40) return;
            const expected = ref.step(before ?? rows, rows, action);
            if (before) {
                look(words, at + r.terms, expected.terms, 4);
                expect(words[at + r.terms + 11]).toBeCloseTo(expected.terms[11], 8);
                expect(words[at + r.reward]).toBeCloseTo(expected.reward, 4);
                look(words, at + r.finalObservation + 45, expected.policy.slice(45, 47), 5);
                expect(words[at + r.finalObservation + 47]).toBeCloseTo(
                    sideways(go1Sensors(rows).origin),
                    5,
                );
            }
            before = rows;
        },
        true,
        held,
        atPoint,
    );
    expect(count).toBeGreaterThan(40);
});

test("OP3 standard race terms, return and course slots match the reference on the extended ground", async () => {
    const forward = race("op3");
    const p = op3Task(1.83, forward);
    expect(p.floor.halfExtent).toBe(256);
    expect(p.raceCurriculum.start).toBeCloseTo(0.6764, 4);
    expect(p.raceCurriculum.step).toBeCloseTo(0.338, 3);
    expect(p.raceCurriculum.cap).toBe(2.16);
    const action = Array<number>(OP3_ACTIONS).fill(0);
    const r = OP3_RESULT;
    let count = 0;
    let before: ReturnType<typeof op3BodySample> | undefined;
    let start: readonly number[] = [];
    await runStandardOp3(
        { scale: 1.83, forwardReward: forward, actions: () => Float32Array.from(action) },
        1,
        42,
        (frame) => {
            const { words, at, rows } = result(frame, r.stride, action.length);
            if (++count > 40) return;
            const body = op3BodySample(p, rows);
            const force = p.joints.map((j, i) =>
                Math.max(
                    -j.maxForce,
                    Math.min(j.maxForce, j.kp * (Math.fround(j.home) - (before?.twists[i] ?? 0))),
                ),
            );
            const s = body.sensors(body.twists, force);
            if (before) {
                const expected = op3Reference(
                    p,
                    s,
                    {
                        command: held,
                        last: action,
                        previous: action,
                        observation: [],
                        commandAge: count - 1,
                        episodeAge: count - 1,
                        start,
                    },
                    action,
                    Array(49).fill(0),
                );
                look(words, at + r.scaledTerms, expected.scaled, 3);
                expect(words[at + r.rawTerms + 9]).toBeCloseTo(expected.raw.feetSlip, 9);
                expect(words[at + r.reward]).toBeCloseTo(expected.reward, 4);
                const course = [...expected.observation.slice(6, 8), sideways(s.origin!)];
                for (let i = 0; i < 3; i++)
                    expect(
                        Math.abs(words[at + r.finalObservation + 6 + i] - course[i]),
                    ).toBeLessThan(p.noise * p.reward.commandUnits[i] + 1e-5);
            } else start = s.origin!;
            before = body;
        },
        true,
        held,
        atPoint,
    );
    expect(count).toBeGreaterThan(40);
});

test("Berkeley standard race terms, return and course slots match the reference on the extended ground", async () => {
    const forward = race("berkeley");
    const p = berkeleyTask(forward);
    expect(p.floor.halfExtent).toBe(256);
    expect(p.raceCurriculum.start).toBe(Math.SQRT1_2);
    expect(p.raceCurriculum.step).toBeCloseTo(0.354, 3);
    expect(p.raceCurriculum.cap).toBe(3.68);
    const action = Array<number>(12).fill(0);
    const r = BERKELEY_RESULT;
    let count = 0;
    let before: Float32Array | undefined;
    let previousImu: ReturnType<typeof berkeleySensors>["imu"] | undefined;
    let start: ReturnType<typeof berkeleySensors>["origin"] | undefined;
    let h: BerkeleyHistory = {
        command: held,
        phase: [0, 0],
        lastAction: action,
        air: [0, 0],
        peak: [0, 0],
        contact: [false, false],
    };
    await runStandardBerkeley(
        { scale: 1, forwardReward: forward, actions: () => Float32Array.from(action) },
        1,
        42,
        (frame) => {
            const { words, at, rows } = result(frame, r.stride, action.length);
            if (++count > 40) return;
            const s = berkeleySensors(
                rows,
                previousImu,
                berkeleyReferenceForce(before ?? rows, action),
                forward,
            );
            start ??= s.origin;
            const phase = at + r.finalObservation + r.observations - 4;
            h = {
                ...h,
                phase: [
                    Math.atan2(words[phase + 2], words[phase]),
                    Math.atan2(words[phase + 3], words[phase + 1]),
                ],
            };
            const expected = berkeleyReference(
                s,
                h,
                action,
                Array(33).fill(0),
                count,
                forward,
                start,
            );
            if (before) {
                look(words, at + r.scaledTerms, expected.terms, 4);
                expect(words[at + r.reward]).toBeCloseTo(expected.reward, 4);
                look(words, at + r.finalObservation + 9, expected.policy.slice(9, 11), 5);
                expect(words[at + r.finalObservation + 11]).toBeCloseTo(sideways(s.origin), 5);
            }
            h = { ...h, air: expected.nextAir, peak: expected.nextPeak, contact: s.contact };
            before = rows;
            previousImu = s.imu;
        },
        true,
        held,
        atPoint,
    );
    // Uncontrolled Berkeley falls even on the ground, but not before reaching it.
    expect(count).toBeGreaterThan(15);
});

for (const [body, run, scale, actions, layout, terms, termination, penalty] of [
    ["go1", runStandardGo1, 1, 12, GO1_RESULT_LAYOUT, GO1_RESULT_LAYOUT.terms, 6, -0.02],
    ["op3", runStandardOp3, 1.83, OP3_ACTIONS, OP3_RESULT, OP3_RESULT.scaledTerms, 8, -1],
    [
        "berkeley",
        runStandardBerkeley,
        1,
        12,
        BERKELEY_RESULT,
        BERKELEY_RESULT.scaledTerms,
        15,
        -0.02,
    ],
] as const) {
    test(`${run.name} pays the joystick termination term on a race lateral ending`, async () => {
        const zero = new Float32Array(actions);
        let count = 0;
        await run(
            { scale, forwardReward: { ...race(body), lateralBound: 0 }, actions: () => zero },
            1,
            42,
            (frame) => {
                count++;
                const { words, at } = result(frame, layout.stride, actions);
                const flags = new Uint32Array(frame.buffer, frame.byteOffset, words.length);
                expect(flags[at + layout.terminated]).toBe(1);
                expect(words[at + terms + termination]).toBeCloseTo(penalty, 6);
            },
            true,
            held,
        );
        expect(count).toBe(1);
    });
}

// Check the final displacement against independently sampled roots in a known reset pose.
test("standard OP3 scores terminal course displacement over the scaled time limit", async () => {
    const forward = race("op3");
    const p = op3Task(1.83, forward);
    const action = new Float32Array(OP3_ACTIONS);
    let summedReward = 0;
    let steps = 0;
    let offset: readonly number[] = [];
    const options = { ...forward, heading: 0, lateralBound: 0.05 };
    const measured: CourseEpisode[] = [];
    await runStandardOp3(
        { scale: 1.83, forwardReward: options, actions: () => action },
        1,
        42,
        (frame) => {
            const { words, at, rows } = result(frame, OP3_RESULT.stride, action.length);
            expect(rows.length).toBe(p.physics.bodyCount * BODY_LAYOUT.stride);
            offset = op3BodySample(p, rows).sensors([], []).origin!;
            summedReward += words[at + OP3_RESULT.reward];
            steps++;
        },
        true,
        held,
        {
            ...atPoint,
            courseEpisode(dx, reward) {
                measured.push([dx, reward]);
            },
        },
    );
    expect(measured).toHaveLength(1);
    expect(steps).toBe(p.episodeSteps);
    const dx = offset[0] - (atPoint.point[0] + p.root[0]);
    expect(measured[0][0]).toBeCloseTo(dx, 4);
    const score = summarizeCourseEpisodes(measured, p.episodeSteps * p.dt);
    expect(score.forwardSpeed).toBeCloseTo(dx / (p.episodeSteps * p.dt), 6);
    expect(score.episodeReward).toBe(summedReward);
});
