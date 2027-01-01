import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { BERKELEY_TASK } from "../../src/berkeley-task";
import type { ForwardReward } from "../../src/forward-reward";
import { GO1_TASK } from "../../src/go1-task";
import {
    berkeleyReference,
    berkeleyReferenceForce,
    berkeleySensors,
} from "../../tests/berkeley-reference";
import { go1Sensors, JoystickReference } from "../../tests/go1-reference";
import { op3BodySample, op3Reference } from "../../tests/op3-reference";
import { raceStarts } from "../../tests/race-starts";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { cudaForwardParameters } from "../src/forward-reward";
import { CudaGo1Task } from "../src/go1-task";
import { CudaOp3Task } from "../src/op3-task";
import { createEvaluator } from "../src/training-backend";

const forward = { heading: 0.7, lateralBound: 0 };
const bodies = ["go1", "op3", "berkeley"] as const;
const makeTask = (body: (typeof bodies)[number], worlds: number, course: ForwardReward) =>
    body === "go1"
        ? new CudaGo1Task(worlds, 0, course, true)
        : body === "op3"
          ? new CudaOp3Task(worlds, 1.83, course, true)
          : new CudaBerkeleyTask(worlds, course, true);

function op3Noise(seed: number) {
    const hash = (value: number) => {
        value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
        value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
        return (value ^ (value >>> 16)) >>> 0;
    };
    let key = hash(seed);
    const draw = () => {
        key = (key + 0x9e3779b9) >>> 0;
        return (2 * (hash(key) >>> 8)) / 2 ** 24 - 1;
    };
    for (let k = 0; k < 8; k++) draw(); // command, perturbations, and yaw
    return () => Array.from({ length: 49 }, draw);
}

test("Berkeley's forward reward drops the bonus and invalid speed on a sensor failure", () => {
    const task = new CudaBerkeleyTask(1, {});
    try {
        task.reset(42);
        const action = new Float32Array(task.actionWidth);
        action[0] = 0.5;
        task.setActions(action);
        task.physics.writeBodies(
            BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity,
            Float32Array.of(NaN),
        );
        task.evaluateBodies();
        const words = task.readResults();
        const values = new Float32Array(words.buffer, words.byteOffset, words.length);
        expect(words[task.resultLayout.terminated]).toBe(1);
        expect(values[task.resultLayout.reward]).toBeCloseTo(-0.25 / 6, 7);
    } finally {
        task.dispose();
    }
});

test("Berkeley drops the forward healthy bonus on an infinite joint rate", () => {
    const task = new CudaBerkeleyTask(1, {});
    try {
        task.reset(42);
        // First joint has a nonzero X axis; corrupt its child, not the torso velocity.
        task.physics.writeBodies(
            2 * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity,
            Float32Array.of(Infinity),
        );
        const s = berkeleySensors(task.readBodies(), undefined, []);
        expect(Math.abs(s.rates[0])).toBe(Infinity);
        task.evaluateBodies();
        const words = task.readResults();
        const values = new Float32Array(words.buffer, words.byteOffset, words.length);
        expect(words[task.resultLayout.terminated]).toBe(1);
        expect(values[task.resultLayout.reward]).toBeCloseTo(s.imu[0] / 3, 7);
    } finally {
        task.dispose();
    }
});

test("scaled CUDA OP3 clips lateral offset before adding command noise", () => {
    const task = new CudaOp3Task(1, 1.83, {});
    try {
        task.reset(42);
        task.physics.writeBodies(
            BODY_LAYOUT.stride + BODY_LAYOUT.position + 2,
            Float32Array.of(1000),
        );
        task.evaluateBodies();
        const p = task.params;
        const noise = op3Noise(42);
        noise(); // reset observation
        const unit = p.reward.commandUnits[2];
        const offset = task.readResults()[task.resultLayout.finalObservation + 8];
        expect(offset).toBeCloseTo(
            Math.fround((p.observationClip + p.noise * noise()[8]) * unit),
            5,
        );
    } finally {
        task.dispose();
    }
});

test.each(["go1", "op3", "berkeley"] as const)(
    "%s CUDA forward distinguishes a height-band fall from a non-finite sensor",
    (body) => {
        const task =
            body === "go1"
                ? new CudaGo1Task(1, 0, {}, true)
                : body === "op3"
                  ? new CudaOp3Task(1, 1.83, {}, true)
                  : new CudaBerkeleyTask(1, {}, true);
        const bound = body === "go1" ? 0.2397 : body === "op3" ? 0.3843 : 0.444;
        const y = BODY_LAYOUT.stride + BODY_LAYOUT.position + 1;
        const corruptWord =
            body === "go1"
                ? BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity
                : body === "op3"
                  ? 2 * BODY_LAYOUT.stride + BODY_LAYOUT.rotation
                  : BERKELEY_TASK.foot.bodies[0] * BODY_LAYOUT.stride + BODY_LAYOUT.linearVelocity;
        const foot =
            body === "go1"
                ? GO1_TASK.footBodies[0]
                : body === "berkeley"
                  ? BERKELEY_TASK.foot.bodies[0]
                  : undefined;
        const badContact =
            foot === undefined
                ? []
                : ([[bound + 0.01, 4, foot * BODY_LAYOUT.stride + BODY_LAYOUT.position]] as const);
        try {
            for (const [height, reason, word] of [
                [bound + 0.01, 0],
                [bound - 0.01, 1],
                [-Infinity, 4],
                [bound + 0.01, 4, corruptWord],
                ...badContact,
            ] as const) {
                task.reset(42);
                task.setActions(new Float32Array(task.actionWidth));
                const setHeight = () => {
                    const rows = task.readBodies();
                    const root =
                        task instanceof CudaGo1Task
                            ? go1Sensors(rows).origin[1]
                            : task instanceof CudaOp3Task
                              ? op3BodySample(task.params, rows).sensors([], []).height
                              : berkeleySensors(rows, undefined, []).height;
                    task.physics.writeBodies(y, Float32Array.of(rows[y] + height - root));
                    if (word !== undefined) task.physics.writeBodies(word, Float32Array.of(NaN));
                };
                let words: Float32Array | Uint32Array;
                if (task instanceof CudaGo1Task) {
                    task.step(undefined, (mark) => {
                        if (mark === 2) setHeight();
                    });
                    words = task.readResult();
                } else {
                    setHeight();
                    task.evaluateBodies();
                    words = task.readResults();
                }
                const flags = new Uint32Array(words.buffer, words.byteOffset, words.length);
                expect(flags[task.resultLayout.terminated]).toBe(reason);
                const values = new Float32Array(words.buffer, words.byteOffset, words.length);
                expect(values[task.resultLayout.reward] > 0.2).toBe(reason === 0);
            }
        } finally {
            task.dispose();
        }
    },
);

test("race target occupies Float64 lane 10 without changing forward lanes", () => {
    const ordinary = cudaForwardParameters(forward, true, 0.3);
    const race = cudaForwardParameters(
        { ...forward, race: { target: 1.234567890123, start: 0.567890123456 } },
        true,
        0.3,
    );
    expect(race.slice(0, 10)).toEqual(ordinary.slice(0, 10));
    expect(race[10]).toBe(1.234567890123);
    expect(race[11]).toBe(0.567890123456);
    expect(ordinary[10]).toBeNaN();
});

test.each(
    bodies.flatMap(
        (body) =>
            [
                [body, "direct"],
                [body, "retargeted"],
            ] as const,
    ),
)("%s CUDA %s race start scales only the kernel's linear tracking term", (body, mode) => {
    const start = raceStarts[body];
    const target = 1.5 * start;
    const terms = (initialTarget: number, raceStart: number) => {
        const task = makeTask(body, 1, {
            heading: forward.heading,
            race: { target: initialTarget, start: raceStart },
        });
        try {
            task.reset(42);
            task.setActions(new Float32Array(task.actionWidth).fill(0.2));
            if (initialTarget !== target) task.setRaceTarget(target);
            let scaled = new Float32Array();
            task.step(() => {
                const result = task instanceof CudaGo1Task ? task.readResult() : task.readResults();
                const row = new Float32Array(result.buffer, result.byteOffset, result.length);
                scaled =
                    task instanceof CudaGo1Task
                        ? row.slice(task.resultLayout.terms, task.resultLayout.stride)
                        : row.slice(task.resultLayout.scaledTerms, task.resultLayout.rawTerms);
            });
            return scaled;
        } finally {
            task.dispose();
        }
    };
    // Hold the final command (and therefore the raw tracking error) fixed.
    const [unit, ...otherUnit] = terms(target, target);
    const [linear, ...other] = terms(mode === "direct" ? target : start, start);
    expect(unit).toBeGreaterThan(1e-5);
    expect(linear).toBeCloseTo(unit * (target / start), 6);
    expect(other).toEqual(otherUnit);
});

const standstillTarget = 0.0099999999;
const courseCases = bodies.flatMap((body) =>
    (
        [
            "forward",
            "race",
            "retargeted race",
            "standstill race",
            "facing race",
            "turned race",
        ] as const
    ).map((mode) => [body, mode] as const),
);
test.each(courseCases)(
    "%s CUDA %s transition agrees with the float64 course reference",
    (body, mode) => {
        const still = mode === "standstill race";
        const raceStart = raceStarts[body];
        // Past half a turn the heading error wraps.
        const heading = mode === "turned race" ? 3.5 : forward.heading;
        const course =
            mode === "forward"
                ? forward
                : {
                      ...forward,
                      heading,
                      race: {
                          target: still ? standstillTarget : raceStart,
                          start: raceStart,
                          ...(mode === "facing race" || mode === "turned race"
                              ? { facing: 0.05 }
                              : {}),
                      },
                  };
        const scored =
            mode === "retargeted race"
                ? { ...forward, race: { target: 1.2, start: raceStart } }
                : course;
        const task =
            body === "go1"
                ? new CudaGo1Task(1, 0, course)
                : body === "op3"
                  ? new CudaOp3Task(1, 1.83, course)
                  : new CudaBerkeleyTask(1, course);
        const sample = (rows: Float32Array) => {
            if (task instanceof CudaGo1Task) {
                const s = go1Sensors(rows);
                return { origin: s.origin, facing: s.facing, healthy: s.up[2] >= 0 };
            }
            if (task instanceof CudaOp3Task) {
                const s = op3BodySample(task.params, rows).sensors([], []);
                return {
                    origin: s.origin!,
                    facing: s.facing!,
                    healthy:
                        s.gravity[2] >= task.params.fall.up && s.height >= task.params.fall.height,
                };
            }
            const s = berkeleySensors(rows, undefined, []);
            return { origin: s.origin, facing: s.facing, healthy: s.gravity[2] <= 0 };
        };
        const read = () => {
            const words = task instanceof CudaGo1Task ? task.readResult() : task.readResults();
            return new Float32Array(words.buffer, words.byteOffset, words.length);
        };
        try {
            task.reset(42);
            const before = task.readBodies();
            const start = sample(before);
            const layout = task.resultLayout;
            const slot = body === "go1" ? 45 : body === "op3" ? 6 : 9;
            const initial = read().slice(layout.observation + slot, layout.observation + slot + 3);
            const turn = Math.atan2(start.facing[2], start.facing[0]) - heading;
            const yaw = Math.atan2(Math.sin(turn), Math.cos(turn));
            expect(Math.abs(yaw)).toBeGreaterThan(1e-4);
            expect(Math.abs(yaw)).toBeLessThanOrEqual(0.1);
            const noise = op3Noise(42);
            const firstNoise = noise();
            const command = [Math.cos(yaw), Math.sin(yaw), 0];
            for (let k = 0; k < 3; k++) {
                const jitter =
                    task instanceof CudaOp3Task
                        ? firstNoise[6 + k] * task.params.noise * task.params.reward.commandUnits[k]
                        : 0;
                expect(initial[k]).toBeCloseTo(command[k] + jitter, 6);
            }
            const action = Float32Array.from({ length: task.actionWidth }, (_, i) =>
                i % 2 ? 0.3 : -0.2,
            );
            task.setActions(action);
            if (mode === "retargeted race") task.setRaceTarget(1.2);
            task.step(() => {
                const rows = read();
                const flags = new Uint32Array(rows.buffer, rows.byteOffset, rows.length);
                const after = task.readBodies();
                const s = sample(after);
                const actions = Array.from(action);
                const zeros = actions.map(() => 0);
                const reference = (() => {
                    if (task instanceof CudaGo1Task) {
                        const ref = new JoystickReference(42, 0, scored);
                        ref.reset();
                        const expected = ref.step(before, after, actions);
                        if (still) expect(expected.terms[5]).toBeLessThan(-1e-5);
                        if (mode !== "forward") {
                            expected.terms.forEach((term, i) => {
                                expect(rows[task.resultLayout.terms + i]).toBeCloseTo(term, 6);
                            });
                        }
                        return expected;
                    }
                    if (task instanceof CudaOp3Task) {
                        const p = task.params;
                        const initial = op3BodySample(p, before);
                        const samples = op3BodySample(p, after);
                        const force = p.joints.map((j, k) => {
                            const target = Math.fround(
                                Math.fround(j.home) +
                                    Math.fround(Math.fround(p.actionScale) * actions[k]),
                            );
                            const limited = Math.max(
                                -p.controlBound,
                                Math.min(p.controlBound, target),
                            );
                            return Math.max(
                                -j.maxForce,
                                Math.min(j.maxForce, j.kp * (limited - initial.twists[k])),
                            );
                        });
                        const ref = op3Reference(
                            { ...p, forwardReward: scored },
                            samples.sensors(samples.twists, force),
                            {
                                start: start.origin,
                                command: [0, 0, 0],
                                last: zeros,
                                previous: zeros,
                                observation: [],
                                commandAge: 0,
                                episodeAge: 0,
                            },
                            actions,
                            noise(),
                        );
                        if (still) expect(ref.raw.zeroCommand).toBeGreaterThan(0);
                        if (mode !== "forward") {
                            ref.scaled.forEach((term, i) => {
                                expect(rows[task.resultLayout.scaledTerms + i]).toBeCloseTo(
                                    term,
                                    4,
                                );
                            });
                        }
                        return { ...ref, policy: ref.observation };
                    }
                    const previousImu = berkeleySensors(before, undefined, zeros).imu;
                    const force = berkeleyReferenceForce(before, actions).map(Math.fround);
                    const phase = task.resultLayout.finalObservation + 50;
                    const ref = berkeleyReference(
                        berkeleySensors(after, previousImu, force, scored),
                        {
                            command: [0, 0, 0],
                            phase: [
                                Math.atan2(rows[phase], rows[phase - 2]),
                                Math.atan2(rows[phase + 1], rows[phase - 1]),
                            ],
                            lastAction: zeros,
                            air: [0, 0],
                            peak: [0, 0],
                            contact: [false, false],
                        },
                        actions,
                        Array(33).fill(0),
                        1,
                        scored,
                        berkeleySensors(before, undefined, zeros).origin,
                    );
                    if (still) {
                        // Berkeley records the standstill cost, but its joystick weight is zero.
                        expect(ref.raw[16]).toBeGreaterThan(1e-5);
                        expect(rows[task.resultLayout.rawTerms + 16]).toBeCloseTo(ref.raw[16], 5);
                    }
                    if (mode !== "forward") {
                        ref.terms.forEach((term, i) => {
                            expect(rows[task.resultLayout.scaledTerms + i]).toBeCloseTo(term, 4);
                        });
                    }
                    return ref;
                })();
                const offset = layout.finalObservation + slot;
                expect(s.healthy).toBe(true);
                expect(Boolean(reference.terminated)).toBe(true);
                expect(flags[layout.terminated]).toBe(1);
                expect(flags[layout.truncated]).toBe(0);
                for (let i = 0; i < 3; ++i)
                    expect(rows[offset + i]).toBeCloseTo(reference.policy[slot + i], 6);
                expect(rows[layout.reward]).toBeCloseTo(reference.reward, 6);
            });
        } finally {
            task.dispose();
        }
    },
);

const raceFor = (body: (typeof bodies)[number]) => ({
    heading: forward.heading,
    race: { target: 0.8, start: raceStarts[body] },
});
const { stride, position, rotation, linearVelocity } = BODY_LAYOUT;

test.each(bodies)("%s CUDA race physics ground holds at 200 m but not 260 m", (body) => {
    const task = makeTask(body, 1, raceFor(body));
    try {
        for (const x of [200, 260]) {
            task.reset(42);
            const rows = task.readBodies();
            for (let link = 1; link < task.bodyCount; link++) {
                const at = link * stride + position;
                task.physics.writeBodies(at, Float32Array.of(rows[at] + x));
            }
            for (let frame = 0; frame < 60; frame++) task.physics.step();
            const height = task.readBodies()[stride + position + 1];
            if (x === 200) expect(height).toBeGreaterThan(-0.2);
            else expect(height).toBeLessThan(-2.1);
        }
    } finally {
        task.dispose();
    }
});

const contactCases = [
    ...bodies.map((body) => [body, 0.8] as const),
    ["go1", standstillTarget],
    ["berkeley", standstillTarget],
] as const;
test.each(contactCases)(
    "%s CUDA race foot contact at 200 m matches the reference at target %s",
    (body, target) => {
        const race = raceFor(body);
        const course = { ...race, race: { ...race.race, target } };
        const task = makeTask(body, 1, course);
        try {
            task.reset(42);
            const before = task.readBodies();
            if (task instanceof CudaBerkeleyTask) {
                // Start in the air so the planted sample below scores a touchdown.
                for (let link = 1; link < task.bodyCount; link++) {
                    const y = link * stride + position + 1;
                    task.physics.writeBodies(y, Float32Array.of(before[y] + 0.15));
                }
                task.evaluateBodies();
            }
            const placeFeet = () => {
                const rows = task instanceof CudaBerkeleyTask ? before : task.readBodies();
                for (let link = 1; link < task.bodyCount; link++) {
                    const at = link * stride + position;
                    task.physics.writeBodies(
                        at,
                        Float32Array.of(rows[at] + 200, rows[at + 1] - 0.15),
                    );
                    task.physics.writeBodies(link * stride + linearVelocity, Float32Array.of(1));
                }
            };
            const inspect = () => {
                const after = task.readBodies();
                if (task instanceof CudaGo1Task) {
                    const ref = new JoystickReference(42, 0, course);
                    ref.reset();
                    const expected = ref.step(before, after, Array(12).fill(0)).terms[11];
                    if (target === standstillTarget) expect(expected).toBeCloseTo(0, 9);
                    else expect(expected).toBeLessThan(-0.001);
                    expect(task.readResult()[task.resultLayout.terms + 11]).toBeCloseTo(
                        expected,
                        6,
                    );
                } else if (task instanceof CudaOp3Task) {
                    const sample = op3BodySample(task.params, after).sensors([], []);
                    const slip = sample.feet.reduce(
                        (sum, foot) =>
                            sum +
                            (foot.contact ? foot.velocity[0] ** 2 + foot.velocity[1] ** 2 : 0),
                        0,
                    );
                    expect(slip).toBeGreaterThan(1);
                    expect(task.readResults()[task.resultLayout.rawTerms + 9]).toBeCloseTo(slip, 6);
                } else {
                    const sample = berkeleySensors(after, undefined, [], course);
                    const slip =
                        Math.hypot(...sample.globalVelocity.slice(0, 2)) *
                        sample.contact.filter(Boolean).length;
                    expect(slip).toBeGreaterThan(1);
                    const words = task.readResults();
                    const values = new Float32Array(words.buffer, words.byteOffset, words.length);
                    expect(values[task.resultLayout.rawTerms + 9]).toBeCloseTo(slip, 6);
                    const zeros = Array<number>(12).fill(0);
                    const dt = BERKELEY_TASK.dt;
                    const ref = berkeleyReference(
                        sample,
                        {
                            command: [0, 0, 0],
                            phase: [0, 0],
                            lastAction: zeros,
                            air: [dt, dt],
                            peak: [0, 0],
                            contact: [false, false],
                        },
                        zeros,
                        Array(33).fill(0),
                        2,
                        course,
                        berkeleySensors(before, undefined, []).origin,
                    );
                    if (target === standstillTarget) expect(ref.terms[12]).toBeCloseTo(0, 9);
                    else expect(Math.abs(ref.terms[12])).toBeGreaterThan(1e-5);
                    expect(values[task.resultLayout.scaledTerms + 12]).toBeCloseTo(
                        ref.terms[12],
                        6,
                    );
                }
            };
            if (task instanceof CudaGo1Task)
                task.step(inspect, (mark) => {
                    if (mark === 2) placeFeet();
                });
            else {
                placeFeet();
                task.evaluateBodies(inspect);
            }
        } finally {
            task.dispose();
        }
    },
);

test.each(bodies)(
    "%s CUDA race speed uses reset-to-terminal displacement and the full time limit",
    (body) => {
        const race = raceFor(body);
        const task = makeTask(body, 2, race);
        const evaluator = createEvaluator(task, 42, false, race);
        try {
            const worldWords = task.bodyCount * stride;
            const root = (world: number) => world * worldWords + stride;
            const axis = [Math.cos(race.heading), Math.sin(race.heading)];
            const project = (rows: Float32Array, world: number) => {
                const links = rows.subarray(world * worldWords, (world + 1) * worldWords);
                const origin =
                    task instanceof CudaGo1Task
                        ? go1Sensors(links).origin
                        : task instanceof CudaOp3Task
                          ? op3BodySample(task.params, links).sensors([], []).origin!
                          : berkeleySensors(links, undefined, []).origin;
                return axis[0] * origin[0] + axis[1] * origin[2];
            };
            const resetTask = task.reset.bind(task);
            task.reset = (seed) => {
                resetTask(seed);
                const rows = task.readBodies();
                for (let world = 0; world < 2; world++) {
                    const at = root(world) + position;
                    task.physics.writeBodies(
                        at,
                        Float32Array.of(rows[at] + 2, rows[at + 1], rows[at + 2] - 1),
                    );
                }
            };
            evaluator.reset(0);
            const start = task.readBodies();
            const expected: number[] = [];
            const stepGo1 = task instanceof CudaGo1Task ? task.step.bind(task) : undefined;
            let frame = 0;
            task.step = (inspect?: () => void) => {
                const placeRoots = () => {
                    for (let world = 0; world < 2; world++) {
                        const at = root(world) + position;
                        const distance =
                            frame === 0 ? (world === 0 ? 1 : 0.5) : world === 0 ? 10 : 2;
                        task.physics.writeBodies(
                            at,
                            Float32Array.of(
                                start[at] + distance * axis[0] - 3 * axis[1],
                                world === frame ? 0 : start[at + 1],
                                start[at + 2] + distance * axis[1] + 3 * axis[0],
                            ),
                        );
                    }
                    task.physics.writeBodies(root(frame) + rotation, Float32Array.of(0, 0, 0, 1));
                    expected[frame] = project(task.readBodies(), frame) - project(start, frame);
                };
                if (task instanceof CudaGo1Task)
                    stepGo1!(inspect, (mark) => {
                        if (mark === 2) placeRoots();
                    });
                else {
                    placeRoots();
                    task.evaluateBodies(inspect);
                }
            };
            for (frame = 0; frame < 2; frame++) evaluator.step(undefined, 0, frame);
            const dt =
                task instanceof CudaGo1Task
                    ? GO1_TASK.controlDt
                    : task instanceof CudaOp3Task
                      ? task.params.dt
                      : BERKELEY_TASK.dt;
            const { lengths, distances } = evaluator.read();
            expect(Array.from(lengths)).toEqual([1, 2]);
            expect(distances?.[0]).toBeCloseTo(expected[0], 6);
            expect(distances?.[1]).toBeCloseTo(expected[1], 6);
            expect(evaluator.score().forwardSpeed).toBeCloseTo(
                (expected[0] + expected[1]) / (2 * task.episodeSteps * dt),
                5,
            );
        } finally {
            evaluator.dispose();
            task.dispose();
        }
    },
);
