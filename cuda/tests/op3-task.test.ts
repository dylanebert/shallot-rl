import { expect, test } from "bun:test";
import { conjugate, qmul } from "@dylanebert/shallot-gpu-physics/rows";
import {
    OP3_ACTIONS,
    OP3_FRAME,
    OP3_OBSERVATIONS,
    OP3_RESULT as R,
} from "@dylanebert/shallot-rl/tasks";
import { type Op3History, op3BodySample, op3Reference } from "../../tests/op3-reference";
import { CudaOp3Task } from "../src/op3-task";

type Params = CudaOp3Task["params"];
const seed = 917;
const zeros = (n: number) => new Array<number>(n).fill(0);
const close = (got: number, want: number) => Math.abs(got - want) / Math.max(1, Math.abs(want));
const hash = (v: number) => {
    const x = Math.imul(v ^ (v >>> 16), 0x7feb352d);
    const y = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (y ^ (y >>> 16)) >>> 0;
};
function stream(world: number) {
    let key = hash(seed ^ hash(world));
    return () => {
        key = (key + 0x9e3779b9) >>> 0;
        return (hash(key) >>> 8) / 2 ** 24;
    };
}
function command(p: Params, random: () => number) {
    const c = p.command.lower.map((lo, k) => lo + random() * (p.command.upper[k] - lo));
    return random() < p.command.zeroProbability ? zeros(3) : c;
}
const noise = (random: () => number) => Array.from({ length: OP3_FRAME }, () => 2 * random() - 1);
function sampler(task: CudaOp3Task, rows: Float32Array, i: number) {
    const p = task.params;
    const width = p.physics.stride * p.physics.bodyCount;
    return op3BodySample(p, rows.subarray(i * width, (i + 1) * width));
}
function resetReference(task: CudaOp3Task, rows: Float32Array, i: number, random: () => number) {
    const p = task.params;
    const next: Op3History = {
        command: command(p, random),
        observation: zeros(OP3_OBSERVATIONS),
        last: zeros(OP3_ACTIONS),
        previous: zeros(OP3_ACTIONS),
        commandAge: 0,
        episodeAge: 0,
    };
    for (let k = 0; k < 3; ++k) random(); // unused perturbation draws
    const body = sampler(task, rows, i);
    const angles = p.joints.map((j) => j.home);
    next.observation = op3Reference(
        p,
        body.sensors(angles, next.last),
        next,
        next.last,
        noise(random),
    ).observation;
    return { next, angles, twists: body.twists };
}

for (const scale of [1, 1.83])
    test(`OP3 per-world float64 transition parity at scale ${scale}`, () => {
        const task = new CudaOp3Task(16, scale);
        const p = task.params;
        const errors = new Map<string, number>();
        function compare(key: string, got: number, want: number) {
            errors.set(key, Math.max(errors.get(key) ?? 0, close(got, want)));
        }
        try {
            task.reset(seed);
            let bodies = task.readBodies();
            const rng = Array.from({ length: task.worlds }, (_, i) => stream(i));
            const histories = rng.map((random, i) => resetReference(task, bodies, i, random));
            for (let step = 0; step < 80; step++) {
                const action = Float32Array.from(
                    { length: task.worlds * OP3_ACTIONS },
                    (_, k) => Math.sin(k * 1.43 + step * 0.11) * (step < 20 ? 0.12 : 0.85),
                );
                task.setActions(action);
                const expected: ReturnType<typeof op3Reference>[] = [];
                task.step(() => {
                    const final = task.readBodies();
                    const actual = task.readResults();
                    const words = new Uint32Array(actual.buffer, actual.byteOffset, actual.length);
                    for (let i = 0; i < task.worlds; ++i) {
                        const h = histories[i];
                        const before = sampler(task, bodies, i);
                        const after = sampler(task, final, i);
                        const a = Array.from(
                            action.subarray(i * OP3_ACTIONS, (i + 1) * OP3_ACTIONS),
                        );
                        const force = p.joints.map((j, k) => {
                            const bound = p.controlBound;
                            const target = Math.min(
                                bound,
                                Math.max(
                                    -bound,
                                    Math.fround(
                                        Math.fround(j.home) +
                                            Math.fround(Math.fround(p.actionScale) * a[k]),
                                    ),
                                ),
                            );
                            return Math.min(
                                j.maxForce,
                                Math.max(-j.maxForce, j.kp * (target - before.twists[k])),
                            );
                        });
                        for (let k = 0; k < OP3_ACTIONS; ++k) {
                            let delta = after.twists[k] - h.twists[k];
                            if (delta > Math.PI) delta -= 2 * Math.PI;
                            if (delta < -Math.PI) delta += 2 * Math.PI;
                            h.angles[k] += delta;
                        }
                        h.twists = after.twists;
                        const ref = op3Reference(
                            p,
                            after.sensors(h.angles, force),
                            h.next,
                            a,
                            noise(rng[i]),
                        );
                        expected.push(ref);
                        const o = i * R.stride;
                        h.next.command.forEach((value, j) => {
                            compare("scored command", actual[o + R.command + j], value);
                        });
                        for (let j = 0; j < OP3_OBSERVATIONS; ++j)
                            compare(
                                "final observation",
                                actual[o + R.finalObservation + j],
                                ref.observation[j],
                            );
                        Object.entries(ref.raw).forEach(([key, value], j) => {
                            compare(`raw ${key}`, actual[o + R.rawTerms + j], value);
                            compare(`scaled ${key}`, actual[o + R.scaledTerms + j], ref.scaled[j]);
                        });
                        compare("reward", actual[o + R.reward], ref.reward);
                        compare("termination", words[o + R.terminated], Number(ref.terminated));
                        compare("truncation", words[o + R.truncated], Number(ref.truncated));
                        compare("episode step", words[o + R.steps], h.next.episodeAge + 1);
                        if (!ref.terminated && !ref.truncated) {
                            h.next = {
                                observation: ref.observation.map(Math.fround),
                                previous: h.next.last,
                                last: a,
                                command: h.next.command,
                                commandAge: h.next.commandAge + 1,
                                episodeAge: h.next.episodeAge + 1,
                            };
                            if (h.next.commandAge === p.command.holdSteps) {
                                h.next.command = command(p, rng[i]);
                                h.next.commandAge = 0;
                            }
                        }
                    }
                });
                bodies = task.readBodies();
                const actual = task.readResults();
                expected.forEach((ref, i) => {
                    if (ref.terminated || ref.truncated)
                        histories[i] = resetReference(task, bodies, i, rng[i]);
                    histories[i].next.observation.forEach((v, k) => {
                        compare("next observation", actual[i * R.stride + k], v);
                    });
                });
            }
            expect([...errors].filter(([, error]) => !(error <= 1e-5))).toEqual([]);
        } finally {
            task.dispose();
        }
    });

for (const sign of [-1, 1])
    test(`OP3 terminates across the ${sign < 0 ? "lower" : "upper"} control bound`, () => {
        const task = new CudaOp3Task(1);
        try {
            const p = task.params;
            const { stride, rotation } = p.physics;
            const j = p.joints[0];
            const bodies = task.readBodies();
            const root = bodies.slice(j.a * stride + rotation, j.a * stride + rotation + 4);
            task.setActions(new Float32Array(OP3_ACTIONS));
            function sample(angle: number) {
                const a = angle / 2;
                const child = qmul(
                    qmul(qmul(Array.from(root), j.frame), [0, 0, Math.sin(a), Math.cos(a)]),
                    conjugate(j.frame),
                );
                task.physics.writeBodies(j.b * stride + rotation, Float32Array.from(child));
                task.evaluateBodies();
                const row = task.readResults();
                return [
                    new Uint32Array(row.buffer, row.byteOffset, row.length)[R.terminated],
                    row[R.finalObservation + 9],
                ];
            }
            const [before] = sample(sign * 2.9);
            const [done, observed] = sample(sign * 3.2);
            expect({
                before,
                done,
                continuous: Math.abs(observed - sign * 3.2) <= p.noise,
            }).toEqual({
                before: 0,
                done: 1,
                continuous: true,
            });
        } finally {
            task.dispose();
        }
    });

test("OP3 renews the command after the scored transition and resets at the time limit", () => {
    const task = new CudaOp3Task(2);
    try {
        const p = task.params;
        task.reset(seed);
        task.setActions(new Float32Array(task.worlds * OP3_ACTIONS));
        const initial = task.readBodies();
        const random = stream(0);
        const h = resetReference(task, initial, 0, random).next;
        const sensor = sampler(task, initial, 0).sensors(
            p.joints.map((j) => j.home),
            zeros(OP3_ACTIONS),
        );
        const errors = new Map<string, number>();
        const record = (key: string, got: number, want: number) => {
            errors.set(key, Math.max(errors.get(key) ?? 0, close(got, want)));
        };
        for (let step = 1; step <= 1200; ++step) {
            task.evaluateBodies(); // Hold physics at home to isolate the two clocks.
            const expected = op3Reference(p, sensor, h, h.last, noise(random));
            if ([600, 601, 602, 1199, 1200].includes(step)) {
                const actual = task.readResults();
                const words = new Uint32Array(actual.buffer, actual.byteOffset, actual.length);
                record(
                    "command renewal observation",
                    actual[R.finalObservation + 6],
                    expected.observation[6],
                );
                record("command renewal reward", actual[R.reward], expected.reward);
                record("clock termination", words[R.terminated], 0);
                record("clock truncation", words[R.truncated], Number(step === 1200));
                record("clock step", words[R.steps], step);
                const next =
                    step === 1200
                        ? resetReference(task, task.readBodies(), 0, random).next.observation
                        : expected.observation;
                for (let k = 0; k < OP3_OBSERVATIONS; ++k)
                    record("clock next observation", actual[k], next[k]);
            }
            h.observation = expected.observation.map(Math.fround);
            ++h.episodeAge;
            if (++h.commandAge === 601) {
                h.command = command(p, random);
                h.commandAge = 0;
            }
        }
        expect([...errors].filter(([, e]) => !(e <= 1e-5))).toEqual([]);
    } finally {
        task.dispose();
    }
});

test("OP3 reset draws match Playground's means and ranges across 8192 worlds", () => {
    const task = new CudaOp3Task(8192);
    const failures: string[] = [];
    function uniform(label: string, samples: number[], lo: number, hi: number) {
        const mean = samples.reduce((a, b) => a + b, 0) / samples.length;
        const min = Math.min(...samples),
            max = Math.max(...samples),
            span = hi - lo;
        if (Math.abs(mean - (lo + hi) / 2) > 0.017 * span) failures.push(`${label} mean: ${mean}`);
        if (min < lo - 1e-6 || min > lo + span * 0.005) failures.push(`${label} min: ${min}`);
        if (max > hi + 1e-6 || max < hi - span * 0.005) failures.push(`${label} max: ${max}`);
    }
    try {
        task.reset(seed);
        const result = task.readResults();
        const rows = task.diagnostics();
        const actual = Array.from({ length: task.worlds }, (_, i) =>
            rows.subarray(6 * i, 6 * i + 6),
        );
        const moving = actual.filter((c) => c.subarray(0, 3).some((v) => v !== 0));
        const zeroFraction = 1 - moving.length / task.worlds;
        if (Math.abs(zeroFraction - 0.1) > 0.012)
            failures.push(`zero command fraction: ${zeroFraction}`);
        // Native-scale laws from joystick.py, independent of the port parameter rows.
        const commandRanges = [
            [-0.6, 1.5],
            [-0.8, 0.8],
            [-0.7, 0.7],
        ] as const;
        const kickRanges = [
            [1, 3],
            [0.05, 0.2],
            [1, 5],
        ] as const;
        for (let k = 0; k < 3; ++k) {
            const [clo, chi] = commandRanges[k];
            const [klo, khi] = kickRanges[k];
            uniform(
                `command ${k}`,
                moving.map((c) => c[k]),
                clo,
                chi,
            );
            uniform(
                `kick ${k}`,
                actual.map((c) => c[k + 3]),
                klo,
                khi,
            );
        }
        for (let k = 0; k < OP3_FRAME; ++k) {
            const samples = actual.map(
                (c, i) => result[i * R.stride + k] - (k === 5 ? 1 : k >= 6 && k < 9 ? c[k - 6] : 0),
            );
            uniform(`noise ${k}`, samples, -0.05, 0.05);
        }
        expect(failures).toEqual([]);
    } finally {
        task.dispose();
    }
});
