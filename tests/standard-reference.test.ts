import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { ANT_RESULT_LAYOUT } from "../src/ant-task";
import { BERKELEY_RESULT } from "../src/berkeley-task";
import { CARTPOLE_RESULT_LAYOUT } from "../src/cartpole-task";
import type { CPUPolicy, RunnerPolicy } from "../src/cpu-policy";
import type { ForwardReward } from "../src/forward-reward";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import { HUMANOID_RESULT } from "../src/humanoid-task";
import { OP3_ACTIONS, OP3_FRAME, OP3_RESULT, op3Task } from "../src/op3-task";
import { runStandard } from "../src/standard";
import { runStandardAnt } from "../src/standard-ant";
import { runStandardBerkeley } from "../src/standard-berkeley";
import type { StandardRunOptions } from "../src/standard-controller";
import { runStandardGo1 } from "../src/standard-go1";
import { runStandardHumanoid } from "../src/standard-humanoid";
import { runStandardOp3 } from "../src/standard-op3";
import { antObservation, antTransition } from "./ant-reference";
import {
    type BerkeleyHistory,
    berkeleyCommandClock,
    berkeleyReference,
    berkeleyReferenceForce,
    berkeleySensors,
} from "./berkeley-reference";
import { go1Sensors, JoystickReference } from "./go1-reference";
import { humanoidReference } from "./humanoid-reference";
import { op3BodySample, op3Reference } from "./op3-reference";
import { raceStarts } from "./race-starts";
import * as cartpole from "./reference";

/** One recorded transition. `before` is the last frame's rows, absent after a reset, whose pose no frame holds. */
interface Step {
    rows: Float32Array;
    before?: Float32Array;
    action: number[];
    /** The result row's words from an offset. */
    read(offset: number, count: number): Float32Array;
}
type Lane = [offset: number, expected: readonly number[], tolerance: number];
type Judge = (step: Step) => {
    lanes: Lane[];
    terminated: number;
    /** The root's place, which a course is measured by. */
    origin?: ArrayLike<number>;
};
interface Mode {
    forward?: ForwardReward;
    held?: readonly [number, number, number];
}
interface Body {
    actions: number;
    scale: number;
    layout: {
        stride: number;
        observation: number;
        reward: number;
        finalObservation: number;
        terminated: number;
        truncated: number;
    };
    /** Lanes of the history a policy sees, which a reset clears. */
    history?: [from: number, to: number];
    /** Where the policy sees the course: its first two lanes are the facing's cosine and sine. */
    course?: number;
    run(
        policy: RunnerPolicy,
        seed: number,
        record: (frame: Uint8Array) => void,
        mode: Mode,
        options: StandardRunOptions,
    ): Promise<unknown>;
    judge(mode: Mode, seed: number): Judge;
    race?: number;
}

/** Beyond the joystick's 50 m ground and on the race's, so each reads contact from its own. */
const point = [60, 0] as const;
const held = [-0.3, 0.2, 0.5] as const;

const bodies: Record<string, Body> = {
    go1: {
        actions: 12,
        scale: 1,
        layout: GO1_RESULT_LAYOUT,
        history: [33, 45],
        course: 45,
        race: raceStarts.go1,
        run: (policy, seed, record, { held }, options) =>
            runStandardGo1(policy, 1, seed, record, false, held, options),
        judge({ forward, held }, seed) {
            const R = GO1_RESULT_LAYOUT;
            // The reference follows the runner's own random stream, so noise and commands compare exactly.
            const ref = new JoystickReference(seed, 0, forward) as unknown as {
                command: readonly number[];
                start: number[];
            } & Pick<JoystickReference, "reset" | "step">;
            ref.reset();
            ref.start = [point[0], 0, point[1]];
            return ({ rows, before, action }) => {
                if (held) ref.command = held;
                const expected = ref.step(before ?? rows, rows, action);
                return {
                    lanes: before
                        ? [
                              [R.terms, expected.terms, 1e-5],
                              [R.reward, [expected.reward], 1e-5],
                              [R.finalObservation, expected.policy, 1e-4],
                              [R.finalValueObservation, expected.value, 1e-2],
                          ]
                        : [],
                    terminated: expected.terminated,
                    origin: go1Sensors(rows).origin,
                };
            };
        },
    },
    op3: {
        actions: OP3_ACTIONS,
        scale: 1.83,
        layout: OP3_RESULT,
        history: [OP3_FRAME, 3 * OP3_FRAME],
        course: 6,
        race: raceStarts.op3,
        run: (policy, seed, record, { held }, options) =>
            runStandardOp3(policy, 1, seed, record, false, held, options),
        judge({ forward }) {
            const R = OP3_RESULT;
            const p = op3Task(1.83, forward);
            const zero = Array<number>(OP3_ACTIONS).fill(0);
            const home: readonly number[] = p.joints.map((joint) => joint.home);
            let twists = home;
            let [angles, last, previous, age, steps] = [home, zero, zero, 0, 0];
            let observation: readonly number[] = [];
            let command: readonly number[] = [];
            return ({ rows, before, action, read }) => {
                if (!before) {
                    twists = home;
                    [angles, last, previous, age, steps] = [home, zero, zero, 0, 0];
                }
                const body = op3BodySample(p, rows);
                const force = p.joints.map((j, i) => {
                    const target = Math.fround(Math.fround(j.home) + 0.3 * action[i]);
                    const bounded = Math.max(-p.controlBound, Math.min(p.controlBound, target));
                    return Math.max(
                        -j.maxForce,
                        Math.min(j.maxForce, j.kp * (bounded - twists[i])),
                    );
                });
                angles = angles.map((angle, i) => {
                    const turn = body.twists[i] - twists[i];
                    return angle + Math.atan2(Math.sin(turn), Math.cos(turn));
                });
                twists = body.twists;
                const now = [...read(R.command, 3)];
                // A command is held for its whole term, and a reset draws another.
                if (!forward && age > 0) expect(now).toEqual([...command]);
                command = now;
                const sensors = body.sensors(angles, force);
                const expected = op3Reference(
                    p,
                    sensors,
                    {
                        command,
                        last,
                        previous,
                        observation,
                        commandAge: age,
                        episodeAge: steps,
                        start: [point[0] + p.root[0], 0, point[1] + p.root[2]],
                    },
                    action,
                    Array(OP3_FRAME).fill(0),
                );
                [previous, last] = [last, action];
                age = age + 1 >= p.command.holdSteps ? 0 : age + 1;
                steps++;
                const noise = p.reward.commandUnits.map((unit) => p.noise * unit + 1e-5);
                const [turn, forwardNoise] = [noise[2], noise[0]];
                const final = R.finalObservation;
                const seen = expected.observation;
                observation = [...read(final, 3 * OP3_FRAME)];
                return {
                    lanes: before
                        ? [
                              // Forward pay replaces the terms, which score a command no frame holds.
                              ...(forward && !forward.race
                                  ? []
                                  : ([[R.scaledTerms, expected.scaled, 1e-4]] as Lane[])),
                              [R.reward, [expected.reward], 1e-5],
                              [final, seen.slice(0, 3), turn],
                              [final + 3, seen.slice(3, 6), p.noise + 1e-5],
                              [final + 6, seen.slice(6, 8), forwardNoise],
                              [final + 8, seen.slice(8, 9), turn],
                              [final + 9, seen.slice(9, OP3_FRAME), p.noise + 1e-5],
                              [final + OP3_FRAME, seen.slice(OP3_FRAME), 0],
                          ]
                        : [],
                    terminated: Number(expected.terminated),
                    origin: sensors.origin,
                };
            };
        },
    },
    "berkeley-humanoid": {
        actions: 12,
        scale: 1,
        layout: BERKELEY_RESULT,
        history: [36, 48],
        course: 9,
        race: raceStarts.berkeley,
        run: (policy, seed, record, { held }, options) =>
            runStandardBerkeley(policy, 1, seed, record, false, held, options),
        judge({ forward }) {
            const R = BERKELEY_RESULT;
            const zero = Array<number>(12).fill(0);
            const still = {
                lastAction: zero,
                air: [0, 0],
                peak: [0, 0],
                contact: [false, false],
            } as const;
            let h: BerkeleyHistory = { ...still, command: [0, 0, 0], phase: [0, 0] };
            let imu: ReturnType<typeof berkeleySensors>["imu"] | undefined;
            let [age, steps, turn] = [0, 0, Number.NaN];
            return ({ rows, before, action, read }) => {
                if (!before) {
                    h = { ...h, ...still };
                    steps = 0;
                }
                const s = berkeleySensors(
                    rows,
                    before && imu,
                    berkeleyReferenceForce(before ?? rows, action),
                    forward,
                );
                const final = [...read(R.finalObservation, R.observations)];
                const [c0, c1, s0, s1] = final.slice(-4);
                const phase = [Math.atan2(s0, c0), Math.atan2(s1, c1)] as const;
                // The gait clock turns at one rate through falls.
                const turned = Math.atan2(
                    Math.sin(phase[0] - h.phase[0]),
                    Math.cos(phase[0] - h.phase[0]),
                );
                if (steps > 1 && Number.isNaN(turn)) turn = turned;
                if (!Number.isNaN(turn)) expect(turned).toBeCloseTo(turn, 5);
                const command = final.slice(9, 12) as [number, number, number];
                if (!forward && age > 0) expect(command).toEqual([...h.command] as typeof command);
                h = { ...h, phase, command };
                const expected = berkeleyReference(
                    s,
                    h,
                    action,
                    Array(33).fill(0),
                    ++steps,
                    forward,
                    [point[0], 0, point[1]],
                );
                const clock = berkeleyCommandClock(age, expected.terminated);
                age = clock.age;
                h = {
                    ...h,
                    lastAction: action,
                    air: expected.nextAir,
                    peak: expected.nextPeak,
                    contact: s.contact,
                };
                imu = s.imu;
                const at = R.finalObservation;
                const seen = expected.policy;
                return {
                    lanes: before
                        ? [
                              ...(forward && !forward.race
                                  ? []
                                  : ([
                                        [R.scaledTerms, expected.terms, 1e-5],
                                        [R.rawTerms, expected.raw, 1e-2],
                                    ] as Lane[])),
                              [R.reward, [expected.reward], 1e-5],
                              [at, seen.slice(0, 3), 0.1001],
                              [at + 3, seen.slice(3, 6), 0.2001],
                              [at + 6, seen.slice(6, 9), 0.0501],
                              [at + 9, seen.slice(9, 12), 1e-5],
                              [at + 12, seen.slice(12, 24), 0.0801],
                              [at + 24, seen.slice(24, 36), 1.501],
                              [at + 36, seen.slice(36), 1e-5],
                              [
                                  R.finalValueObservation + R.observations,
                                  expected.value.slice(R.observations),
                                  1e-2,
                              ],
                          ]
                        : [],
                    terminated: Number(expected.terminated),
                    origin: s.origin,
                };
            };
        },
    },
    ant: {
        actions: 8,
        scale: 0.585,
        layout: ANT_RESULT_LAYOUT,
        run: (policy, seed, record) => runStandardAnt(policy, 1000, seed, record),
        judge() {
            const R = ANT_RESULT_LAYOUT;
            const root = BODY_LAYOUT.stride + BODY_LAYOUT.position;
            return ({ rows, before, action }) => {
                const [x0, x1, height] = [(before ?? rows)[root], rows[root], rows[root + 1]];
                const expected = antTransition(x0, x1, height, action, 0.585);
                return {
                    lanes: [
                        [R.finalObservation, antObservation(rows, 0), 1e-4],
                        [R.survive, [expected.survive, expected.control, expected.contact], 1e-6],
                        ...((before
                            ? [
                                  [R.forward, [expected.forward], 1e-3],
                                  [R.reward, [expected.reward], 1e-3],
                              ]
                            : []) as Lane[]),
                    ],
                    terminated: expected.terminated,
                };
            };
        },
    },
    humanoid: {
        actions: 21,
        scale: 1,
        layout: HUMANOID_RESULT,
        run: (policy, seed, record) => runStandardHumanoid(policy as CPUPolicy, 1, seed, record),
        judge() {
            const R = HUMANOID_RESULT;
            return ({ rows, action }) => {
                const { obs, reward, invalid } = humanoidReference(rows, Float32Array.from(action));
                return {
                    lanes: [
                        [R.observation, obs, 1e-5],
                        [R.finalObservation, obs, 1e-5],
                        [R.reward, [reward], 1e-6],
                    ],
                    terminated: Number(invalid),
                };
            };
        },
    },
    cartpole: {
        actions: 1,
        scale: 1,
        layout: CARTPOLE_RESULT_LAYOUT,
        run: (policy, seed, record) =>
            runStandard(
                { action: (o: Float32Array) => policy.actions(o)[0] } as CPUPolicy,
                1,
                seed,
                record,
            ),
        judge() {
            const R = CARTPOLE_RESULT_LAYOUT;
            return ({ rows, action, read }) => {
                // The record holds poses; only the observation holds its two velocities.
                const obs = [
                    ...cartpole.observation(rows, 0).slice(0, 3),
                    ...read(R.observation + 3, 2),
                ];
                return {
                    lanes: [
                        [R.observation, obs, 1e-6],
                        [R.finalObservation, obs, 1e-6],
                        [R.reward, [cartpole.reward(obs, action[0])], 1e-6],
                    ],
                    terminated: 0,
                };
            };
        },
    },
};

const enough = new Error("enough frames");
const modes: [string, (body: Body) => Mode][] = [
    ["joystick", () => ({})],
    ["held joystick", () => ({ held })],
    ["forward", () => ({ forward: { heading: 0.7, lateralBound: 0.72 } })],
    [
        "race",
        ({ race = 1 }) => ({
            held,
            forward: {
                heading: 0.7,
                // Narrow enough to leave before a fall.
                lateralBound: 0.05,
                race: { target: 1.5 * race, start: race, facing: 0.25 },
            },
        }),
    ],
];
const FRAMES = 400;

for (const [name, body] of Object.entries(bodies))
    for (const [label, mode] of body.race ? modes : modes.slice(0, 1))
        test(`${name} ${body.race ? `${label} ` : ""}transitions equal the float64 reference through falls`, async () => {
            const { actions, layout, scale } = body;
            const chosen = mode(body);
            const judge = body.judge(chosen, 42);
            const action = new Float32Array(actions);
            const policy = {
                scale,
                forwardReward: chosen.forward,
                // Swings its joints, then kicks hard enough to lift both feet, slide and fall.
                actions(observation: Float32Array) {
                    if (live) expect(observation).toEqual(live);
                    // Each life starts within 0.1 rad of the course, give or take a sensor's noise.
                    if (chosen.forward && !before) {
                        const at = body.course!;
                        expect(Math.abs(observation[at] - 1)).toBeLessThan(0.08);
                        expect(Math.abs(observation[at + 1])).toBeLessThan(0.17);
                    }
                    for (let i = 0; i < actions; i++) {
                        const swing = Math.sin(count * 0.2 + i * 2.1);
                        action[i] = count % 200 < 50 ? 0.3 * swing : Math.sign(swing);
                    }
                    return action.slice();
                },
            };
            let count = 0;
            let falls = 0;
            let before: Float32Array | undefined;
            const courses: number[][] = [];
            const measured: number[][] = [];
            let reward = 0;
            // What the last frame says the policy sees next.
            let live: Float32Array | undefined;
            const record = (frame: Uint8Array) => {
                const words = new Float32Array(frame.buffer.slice(0));
                const flags = new Uint32Array(words.buffer);
                const at = words.length - layout.stride;
                const rows = words.subarray(0, at - actions);
                const expected = judge({
                    rows,
                    before,
                    action: [...action],
                    read: (offset, n) => words.subarray(at + offset, at + offset + n),
                });
                expect([...words.subarray(at - actions, at)]).toEqual([...action]);
                for (const [offset, lane, tolerance] of expected.lanes)
                    for (let i = 0; i < lane.length; i++)
                        if (!(Math.abs(words[at + offset + i] - lane[i]) <= tolerance))
                            throw new Error(
                                `frame ${count}: word ${offset} + ${i} is ${words[at + offset + i]}, not ${lane[i]}`,
                            );
                const terminated = flags[at + layout.terminated];
                expect(terminated).toBe(expected.terminated);
                falls += terminated;
                const size = Math.abs(layout.finalObservation - layout.observation);
                const observation = words.subarray(
                    at + layout.observation,
                    at + layout.observation + size,
                );
                if (!terminated)
                    expect(observation).toEqual(
                        words.subarray(
                            at + layout.finalObservation,
                            at + layout.finalObservation + size,
                        ),
                    );
                else if (body.history)
                    expect(observation.subarray(...body.history).some((x) => x !== 0)).toBe(false);
                live = body.history && observation;
                reward += words[at + layout.reward];
                if (terminated && chosen.forward) {
                    const { 0: x, 2: z } = expected.origin!;
                    const axis = [Math.cos(0.7), Math.sin(0.7)];
                    courses.push([(x - point[0]) * axis[0] + (z - point[1]) * axis[1], reward]);
                    reward = 0;
                }
                before = terminated ? undefined : rows;
                if (++count === FRAMES) throw enough;
            };
            await expect(
                body.run(policy, 42, record, chosen, {
                    ...(chosen.forward ? { point } : {}),
                    courseEpisode: (...episode) => void measured.push(episode),
                }),
            ).rejects.toBe(enough);
            if (name !== "humanoid" && name !== "cartpole") expect(falls).toBeGreaterThan(0);
            // Go1 tells of an episode after its last frame, so the run's end may cut one off.
            expect(courses.length - measured.length).toBeLessThanOrEqual(1);
            for (const [i, [travel, pay]] of measured.entries()) {
                expect(travel).toBeCloseTo(courses[i][0], 4);
                expect(pay).toBeCloseTo(courses[i][1], 5);
            }
        }, 10_000);
