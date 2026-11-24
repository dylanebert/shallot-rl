import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { berkeleyReference, berkeleySensors } from "../../tests/berkeley-reference";
import { go1Sensors, JoystickReference } from "../../tests/go1-reference";
import { op3BodySample, op3Reference } from "../../tests/op3-reference";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { CudaGo1Task } from "../src/go1-task";
import { CudaOp3Task } from "../src/op3-task";

const forward = { heading: 0.7, lateralBound: 0 };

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
            expect(initial[0]).toBeCloseTo(Math.cos(yaw), 6);
            expect(initial[1]).toBeCloseTo(Math.sin(yaw), 6);
            expect(initial[2]).toBeCloseTo(0, 6);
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
                            Array(49).fill(0),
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
