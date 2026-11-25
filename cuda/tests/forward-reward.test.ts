import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { BERKELEY_TASK } from "../../src/berkeley-task";
import { GO1_TASK } from "../../src/go1-task";
import { berkeleyReference, berkeleySensors } from "../../tests/berkeley-reference";
import { go1Sensors, JoystickReference } from "../../tests/go1-reference";
import { op3BodySample, op3Reference } from "../../tests/op3-reference";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { CudaGo1Task } from "../src/go1-task";
import { CudaOp3Task } from "../src/op3-task";

const forward = { heading: 0.7, lateralBound: 0 };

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

test.each(["go1", "op3", "berkeley"] as const)(
    "%s CUDA forward transition agrees with the float64 course reference",
    (body) => {
        const task =
            body === "go1"
                ? new CudaGo1Task(1, 0, forward)
                : body === "op3"
                  ? new CudaOp3Task(1, 1.83, forward)
                  : new CudaBerkeleyTask(1, forward);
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
            const yaw = Math.atan2(start.facing[2], start.facing[0]) - forward.heading;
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
            task.step(() => {
                const rows = read();
                const flags = new Uint32Array(rows.buffer, rows.byteOffset, rows.length);
                const after = task.readBodies();
                const s = sample(after);
                const actions = Array.from(action);
                const zeros = actions.map(() => 0);
                const reference = (() => {
                    if (task instanceof CudaGo1Task) {
                        const ref = new JoystickReference(42, 0, forward);
                        ref.reset();
                        return ref.step(before, after, actions);
                    }
                    if (task instanceof CudaOp3Task) {
                        const samples = op3BodySample(task.params, after);
                        const ref = op3Reference(
                            task.params,
                            samples.sensors(zeros, zeros),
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
                        return { ...ref, policy: ref.observation };
                    }
                    return berkeleyReference(
                        berkeleySensors(after, undefined, zeros),
                        {
                            command: [0, 0, 0],
                            phase: [0, 0],
                            lastAction: zeros,
                            air: [0, 0],
                            peak: [0, 0],
                            contact: [false, false],
                        },
                        actions,
                        Array(33).fill(0),
                        1,
                        forward,
                        berkeleySensors(before, undefined, zeros).origin,
                    );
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
