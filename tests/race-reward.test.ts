import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { berkeleyTask } from "../src/berkeley-task";
import { forwardParameters, raceCommand, raceTracking } from "../src/forward-reward";
import { go1Task } from "../src/go1-task";
import { OP3_ACTIONS, OP3_RESULT, op3Task } from "../src/op3-task";
import { runStandardOp3 } from "../src/standard-op3";
import { type CourseEpisode, summarizeCourseEpisodes } from "../src/training-backend";
import { op3BodySample } from "./op3-reference";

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

test("each race body runs on the extended ground, from its own start", () => {
    const [go1, op3, berkeley] = [
        go1Task(race("go1")),
        op3Task(1.83, race("op3")),
        berkeleyTask(race("berkeley")),
    ];
    for (const task of [go1, op3, berkeley]) expect(task.floor.halfExtent).toBe(256);
    expect(go1.raceCurriculum).toEqual({ start: 0.5, step: 0.25, cap: 5.56 });
    for (const [{ raceCurriculum }, start, step, cap] of [
        [op3, 0.6764, 0.338, 2.16],
        [berkeley, Math.SQRT1_2, 0.354, 3.68],
    ] as const) {
        expect(raceCurriculum.start).toBeCloseTo(start, 4);
        expect(raceCurriculum.step).toBeCloseTo(step, 3);
        expect(raceCurriculum.cap).toBeCloseTo(cap, 12);
    }
});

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
