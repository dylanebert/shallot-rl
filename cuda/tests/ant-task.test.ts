import { expect, test } from "bun:test";
import { BODY_LAYOUT as B } from "@dylanebert/shallot-gpu-physics/rows";
import { ANT_RESULT_LAYOUT as R } from "@dylanebert/shallot-rl/tasks";
import { antObservation, antTransition } from "../../tests/ant-reference";
import { CudaAntTask } from "../src/ant-task";
import { native } from "../src/native";

const bodyWords = 10 * B.stride;
const xLane = B.stride + B.position;
const floats = (rows: Uint32Array) => new Float32Array(rows.buffer, rows.byteOffset, rows.length);
const tolerance = 1e-5;

for (const scale of [1, 0.585]) {
    test(`Ant at ${scale}: 4096 worlds match ant.py on finalized rows, one in 8 at each step`, () => {
        const worlds = 4096;
        const task = new CudaAntTask(worlds, scale);
        try {
            task.reset(123);
            // Lift one complete sampled pose. This exercises a real terminal
            // transition without driving hinge rates past float32's 1e-5 resolution.
            const { resetStates } = task.physics.devicePointers();
            const resetWords = 9 * 4 * 4;
            const states = native.actorTestBuffer(worlds * resetWords, resetStates);
            for (let i = 0; i < resetWords; i += 16) states[i + 1] += 2 * scale;
            native.actorTestBuffer(states.length, resetStates, states);
            task.physics.resetFromDevice();
            const actions = new Float32Array(8 * worlds);
            let before = task.readBodies();
            const errors = {
                observation: 0,
                nextObservation: 0,
                forward: 0,
                survive: 0,
                control: 0,
                contact: 0,
                reward: 0,
                terminated: 0,
            };
            let terminated = 0;
            for (let frame = 0; frame < 48; frame++) {
                for (let w = 0; w < worlds; w++)
                    for (let a = 0; a < 8; a++)
                        actions[w * 8 + a] =
                            0.004 * Math.sin(0.17 * frame + 0.31 * a + 0.51 * (w % 19));
                task.setActions(actions);
                task.step(() => {
                    const after = task.readBodies();
                    const result = task.readResults();
                    const value = floats(result);
                    for (let w = frame % 8; w < worlds; w += 8) {
                        const body = w * bodyWords + xLane;
                        const row = w * R.stride;
                        const ref = antTransition(
                            before[body],
                            after[body],
                            after[body + 1],
                            actions.subarray(w * 8, w * 8 + 8),
                            scale,
                        );
                        for (const key of [
                            "forward",
                            "survive",
                            "control",
                            "contact",
                            "reward",
                        ] as const)
                            errors[key] = Math.max(
                                errors[key],
                                Math.abs(ref[key] - value[row + R[key]]),
                            );
                        errors.terminated += Number(result[row + R.terminated] !== ref.terminated);
                        terminated += ref.terminated;
                        const obs = antObservation(after, w);
                        for (let i = 0; i < R.observations; i++)
                            errors.observation = Math.max(
                                errors.observation,
                                Math.abs(obs[i] - value[row + R.finalObservation + i]),
                            );
                    }
                });
                before = task.readBodies();
                const live = floats(task.readResults());
                for (let w = frame % 8; w < worlds; w += 8) {
                    const obs = antObservation(before, w);
                    for (let i = 0; i < R.observations; i++)
                        errors.nextObservation = Math.max(
                            errors.nextObservation,
                            Math.abs(obs[i] - live[w * R.stride + R.observation + i]),
                        );
                }
            }
            expect({
                ...Object.fromEntries(
                    Object.entries(errors).filter(([, error]) => !(error <= tolerance)),
                ),
                exercisedHealthyAndTerminal: terminated > 0 && terminated < worlds * 6,
            }).toEqual({ exercisedHealthyAndTerminal: true });
        } finally {
            task.dispose();
        }
    }, 60_000);
}

test("Ant truncates at 3000 steps and preserves the terminal observation across reset", () => {
    const task = new CudaAntTask(5);
    try {
        const result = task.readResults();
        const starts = floats(result).slice();
        const bodies = task.readBodies();
        const heights = [0.19, 0.2, 1, 1.01, 1.01];
        const actions = new Float32Array(8 * task.worlds).fill(1.25);
        const rawCost = antTransition(0, 0, 0, actions.subarray(0, 8), 1).control;
        task.setActions(actions);
        for (let w = 0; w < task.worlds; w++) {
            bodies[w * bodyWords + xLane + 1] = heights[w];
            result[w * R.stride + R.steps] = w === 4 ? 2999 : 2998;
        }
        native.actorTestBuffer(bodies.length, task.physics.devicePointers().bodies, bodies);
        native.actorTestBuffer(result.length, task.devicePointers().results, floats(result));
        task.evaluateBodies();
        const earlier = task.readResults();
        task.evaluateBodies();
        const last = task.readResults();
        const value = floats(last);
        // World 0 began afresh at the first evaluation, with draws of its own.
        for (const [lane, x] of floats(earlier).subarray(5, R.observations).entries())
            expect(x).not.toBe(starts[lane + 5]);
        // A coincident unhealthy transition is a termination, not a truncation.
        expect(
            Array.from({ length: task.worlds }, (_, w) => {
                const row = w * R.stride;
                return {
                    earlyTerminated: earlier[row + R.terminated],
                    earlyTruncated: earlier[row + R.truncated],
                    earlySteps: earlier[row + R.steps],
                    truncated: last[row + R.truncated],
                    steps: last[row + R.steps],
                    finalHeightKept:
                        !last[row + R.truncated] ||
                        value[row + R.finalObservation] === Math.fround(heights[w]),
                    liveHeightReset: value[row] > 0.45 && value[row] < 0.65,
                    rawActionCost: Math.abs(value[row + R.control] - rawCost) <= tolerance,
                };
            }),
        ).toEqual(
            [true, false, false, true, true].map((unhealthy) => ({
                earlyTerminated: Number(unhealthy),
                earlyTruncated: 0,
                earlySteps: unhealthy ? 0 : 2999,
                truncated: Number(!unhealthy),
                steps: unhealthy ? 1 : 0,
                finalHeightKept: true,
                liveHeightReset: true,
                rawActionCost: true,
            })),
        );
    } finally {
        task.dispose();
    }
});

function stats(values: number[]) {
    const mean = values.reduce((sum, x) => sum + x, 0) / values.length;
    return {
        mean,
        min: Math.min(...values),
        max: Math.max(...values),
        sd: Math.sqrt(values.reduce((sum, x) => sum + (x - mean) ** 2, 0) / values.length),
    };
}

for (const scale of [1, 0.585]) {
    test(`Ant reset noise matches Brax at ${scale} in native units over 4096 worlds`, () => {
        const worlds = 4096;
        const task = new CudaAntTask(worlds, scale);
        const prefix = new CudaAntTask(16, scale);
        const time = Math.sqrt(scale);
        try {
            task.reset(42);
            const result = task.readResults();
            const obs = floats(result);
            const bodies = task.readBodies();
            const columns = Array.from({ length: 29 }, () => [] as number[]);
            const home = [0, 0, 0.55, 1, 0, 0, 0, 0, 1, 0, -1, 0, -1, 0, 1];
            for (let w = 0; w < worlds; w++) {
                const row = w * R.stride;
                const body = w * bodyWords + xLane;
                const q = [bodies[body], -bodies[body + 2], ...obs.subarray(row, row + 13)];
                for (let i = 0; i < q.length; i++)
                    columns[i].push(q[i] / (i < 3 ? scale : 1) - home[i]);
                for (let i = 15; i < 29; i++)
                    columns[i].push(obs[row + i - 2] * (i < 18 ? 1 / time : time));
            }
            const lanes = columns.map(stats);
            // Bands cover independent 4096-world samples. On Brax 0.14.2 with
            // fold_in(key(42), world), raw uniform extrema are within 0.0002 of
            // ±0.1, normalized quaternion xyz extrema near ±0.109, and qd
            // extrema range from -0.427 to -0.317 and +0.328 to +0.410.
            const uniform = (s: ReturnType<typeof stats>) =>
                Math.abs(s.mean) < 0.004 &&
                s.min >= -0.100001 &&
                s.min < -0.098 &&
                s.max <= 0.100001 &&
                s.max > 0.098 &&
                s.sd > 0.055 &&
                s.sd < 0.061;
            const quatXyz = (s: ReturnType<typeof stats>) =>
                Math.abs(s.mean) < 0.004 &&
                s.min >= -1 / 9 &&
                s.min < -0.104 &&
                s.max <= 1 / 9 &&
                s.max > 0.104 &&
                s.sd > 0.055 &&
                s.sd < 0.061;
            const gaussian = (s: ReturnType<typeof stats>) =>
                Math.abs(s.mean) < 0.006 &&
                s.min > -0.51 &&
                s.min < -0.28 &&
                s.max > 0.28 &&
                s.max < 0.51 &&
                s.sd > 0.095 &&
                s.sd < 0.105;
            const w = lanes[3];
            task.reset(42);
            prefix.reset(42);
            const matchingPrefix = prefix.readResults().every((v, i) => v === result[i]);
            prefix.reset(43);
            const changedPrefix = prefix.readResults();
            expect({
                translation: lanes.slice(0, 3).every(uniform),
                quaternion:
                    w.mean < -0.0045 &&
                    w.mean > -0.0055 &&
                    w.min > -0.019 &&
                    w.min < -0.014 &&
                    w.max <= 0 &&
                    w.max > -0.0002 &&
                    lanes.slice(4, 7).every(quatXyz),
                hinges: lanes.slice(7, 15).every(uniform),
                velocity: lanes.slice(15).every(gaussian),
                reproducible: task.readResults().every((v, i) => v === result[i]),
                independentOfBatchSize: matchingPrefix,
                respondsToSeed: changedPrefix.some(
                    (value, i) => i % R.stride < R.observations && value !== result[i],
                ),
            }).toEqual({
                translation: true,
                quaternion: true,
                hinges: true,
                velocity: true,
                reproducible: true,
                independentOfBatchSize: true,
                respondsToSeed: true,
            });
        } finally {
            prefix.dispose();
            task.dispose();
        }
    });
}
