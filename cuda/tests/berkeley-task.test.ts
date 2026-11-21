import { expect, test } from "bun:test";
import { BERKELEY_RESULT as R } from "@dylanebert/shallot-rl/tasks";
import {
    type BerkeleyHistory,
    berkeleyReference,
    berkeleyReferenceForce,
    berkeleySensors,
} from "../../tests/berkeley-reference";
import { CudaBerkeleyTask } from "../src/berkeley-task";

const hash = (x: number) => {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
};
class Stream {
    private state: number;
    frequency = 0;
    interval = 0;
    history!: BerkeleyHistory;
    age = 0;
    constructor(seed: number, world: number) {
        this.state = hash(seed ^ hash(world));
    }
    draw() {
        this.state = (this.state + 0x9e3779b9) >>> 0;
        return (hash(this.state) >>> 8) / 2 ** 24;
    }
    command() {
        const v = [2 * this.draw() - 1, 2 * this.draw() - 1, 2 * this.draw() - 1] as const;
        return this.draw() < 0.1 ? ([0, 0, 0] as const) : v;
    }
    reset() {
        for (let i = 0; i < 21; i++) this.draw();
        this.frequency = 1.25 + 0.25 * this.draw();
        this.history = {
            command: this.command(),
            phase: [0, Math.PI],
            lastAction: Array(12).fill(0),
            air: [0, 0],
            peak: [0, 0],
            contact: [false, false],
        };
        this.interval = Math.round((5 + 5 * this.draw()) * 60);
        this.age = 0;
    }
    noise() {
        return Array.from({ length: 33 }, () => 2 * this.draw() - 1);
    }
    push() {
        return [2 * Math.PI * this.draw(), 0.1 + 1.9 * this.draw()] as const;
    }
}
const rowWords = 14 * 68;
const row = (b: Float32Array, w: number) => b.subarray(w * rowWords, (w + 1) * rowWords);

function compare(actual: Float32Array, offset: number, expected: readonly number[], label: string) {
    for (let i = 0; i < expected.length; i++) {
        const delta = Math.abs(actual[offset + i] - expected[i]);
        if (!(delta <= 1e-5 * Math.max(1, Math.abs(expected[i]))))
            throw new Error(
                `${label} lane ${i}: ${actual[offset + i]} != ${expected[i]} (error ${delta})`,
            );
    }
}

test("Berkeley fixed action schedule agrees with the float64 joystick reference", () => {
    const worlds = 8;
    const seed = 24;
    const task = new CudaBerkeleyTask(worlds);
    try {
        const streams = Array.from({ length: worlds }, (_, w) => new Stream(seed, w));
        task.reset(seed);
        let pre = task.readBodies();
        const initial = task.readResults();
        const floatInitial = new Float32Array(initial.buffer, initial.byteOffset, initial.length);
        let seenDone = false;
        let seenTruncate = false;
        const events = new Float64Array(worlds * 3);
        const speeds: number[][] = [];
        for (let w = 0; w < worlds; w++) {
            const s = streams[w];
            s.reset();
            const sample = berkeleySensors(row(pre, w), undefined, Array(12).fill(0));
            const result = berkeleyReference(sample, s.history, s.history.lastAction, s.noise(), 0);
            compare(
                floatInitial,
                w * R.stride + R.observation,
                result.policy,
                `initial actor world ${w}`,
            );
            compare(
                floatInitial,
                w * R.stride + R.valueObservation,
                [...result.value.slice(0, -2), 0, 0],
                `initial critic world ${w}`,
            );
        }
        for (let t = 0; t < 64; t++) {
            const actions = Float32Array.from(
                { length: worlds * 12 },
                (_, i) => 0.1 * Math.sin(t * 0.13 + i),
            );
            task.setActions(actions);
            let post!: Float32Array;
            let controlled = pre;
            if (t === 2) {
                task.setFixtureClocks(0, 2, 600, streams[0].interval - 1);
                task.setFixtureClocks(1, 1199, 2, 2);
                streams[1].age = 1199;
            }
            task.step(
                () => {
                    post = task.readBodies();
                },
                t === 2
                    ? () => {
                          controlled = task.readBodies();
                      }
                    : undefined,
            );
            const out = task.readResults();
            const float = new Float32Array(out.buffer, out.byteOffset, out.length);
            const live = task.readBodies();
            let maxRate = 0;
            let maxLinear = 0;
            let maxAngular = 0;
            for (let w = 0; w < worlds; w++) {
                for (let b = 1; b < 14; b++) {
                    const o = w * rowWords + b * 68;
                    maxLinear = Math.max(maxLinear, Math.hypot(...post.subarray(o + 8, o + 11)));
                    maxAngular = Math.max(maxAngular, Math.hypot(...post.subarray(o + 12, o + 15)));
                }
            }
            for (let w = 0; w < worlds; w++) {
                const s = streams[w];
                const action = Array.from(actions.subarray(w * 12, (w + 1) * 12));
                const [bearing, magnitude] = s.push();
                const before = row(pre, w);
                if (t === 2) {
                    const after = row(controlled, w);
                    for (let b = 1; b < 14; b++) {
                        const o = b * 68 + 8;
                        const delta =
                            w === 0
                                ? [magnitude * Math.cos(bearing), 0, -magnitude * Math.sin(bearing)]
                                : [0, 0, 0];
                        compare(
                            after,
                            o,
                            delta.map((x, k) => before[o + k] + x),
                            `push world ${w} body ${b}`,
                        );
                    }
                }
                const force = berkeleyReferenceForce(before, action).map(Math.fround);
                const sample = berkeleySensors(
                    row(post, w),
                    berkeleySensors(before, undefined, []).imu,
                    force,
                );
                maxRate = Math.max(maxRate, ...sample.rates.map(Math.abs));
                const result = berkeleyReference(sample, s.history, action, s.noise(), ++s.age);
                const base = w * R.stride;
                const label = `step ${t} world ${w}`;
                compare(float, base + R.finalObservation, result.policy, `${label} actor`);
                compare(float, base + R.finalValueObservation, result.value, `${label} critic`);
                compare(float, base + R.rawTerms, result.raw, `${label} raw terms`);
                compare(float, base + R.scaledTerms, result.terms, `${label} terms`);
                compare(float, base + R.reward, [result.reward], `${label} reward`);
                expect(out[base + R.terminated]).toBe(Number(result.terminated));
                expect(out[base + R.truncated]).toBe(Number(result.truncated));
                if (t === 2 && w === 0) events[3 * w + 1]++;
                if (result.terminated || result.truncated) {
                    events[3 * w + 2]++;
                    seenDone ||= result.terminated;
                    seenTruncate ||= result.truncated;
                    s.reset();
                    const reset = berkeleyReference(
                        berkeleySensors(row(live, w), undefined, Array(12).fill(0)),
                        s.history,
                        s.history.lastAction,
                        s.noise(),
                        0,
                    );
                    compare(float, base + R.observation, reset.policy, `${label} reset actor`);
                    compare(
                        float,
                        base + R.valueObservation,
                        [...reset.value.slice(0, -2), 0, 0],
                        `${label} reset critic`,
                    );
                } else {
                    compare(float, base + R.observation, result.policy, `${label} live actor`);
                    compare(float, base + R.valueObservation, result.value, `${label} live critic`);
                    const advance = (p: number) =>
                        ((p + (2 * Math.PI * s.frequency) / 60 + Math.PI) % (2 * Math.PI)) -
                        Math.PI;
                    const renew = t === 2 && w === 0;
                    if (renew) events[3 * w]++;
                    s.history = {
                        command: renew ? s.command() : s.history.command,
                        phase: [advance(s.history.phase[0]), advance(s.history.phase[1])],
                        lastAction: action,
                        air: result.nextAir,
                        peak: result.nextPeak,
                        contact: sample.contact,
                    };
                }
            }
            expect(task.eventCounts()).toEqual(events);
            speeds.push([maxRate, maxLinear, maxAngular]);
            pre = live;
        }
        console.log(
            "Berkeley per-step maxima [joint rad/s, link m/s, link rad/s]",
            JSON.stringify(speeds.map((r) => r.map((x) => +x.toFixed(3)))),
        );
        expect(seenDone).toBe(true);
        expect(seenTruncate).toBe(true);
        task.reset(seed);
        expect(task.eventCounts()).toEqual(new Float64Array(events.length));
    } finally {
        task.dispose();
    }
});

test("Berkeley terminates a NaN torso spin with zero reward on both CUDA and the reference", () => {
    const env = new CudaBerkeleyTask(2);
    try {
        env.reset(24);
        // Inject into the finalized torso row, not the solver's input. Keep world 0 finite.
        env.physics.writeBodies(rowWords + 68 + 12, Float32Array.of(Number.NaN));
        const sample = berkeleySensors(row(env.readBodies(), 1), undefined, Array(12).fill(0));
        const stream = new Stream(24, 1);
        stream.reset();
        const expected = berkeleyReference(
            sample,
            stream.history,
            stream.history.lastAction,
            stream.noise(),
            1,
        );
        env.evaluateBodies();
        const words = env.readResults();
        const actual = new Float32Array(words.buffer, words.byteOffset, words.length);
        expect([expected.terminated, expected.truncated, expected.reward]).toEqual([
            true,
            false,
            0,
        ]);
        expect([words[R.terminated], words[R.truncated]]).toEqual([0, 0]);
        expect([
            words[R.stride + R.terminated],
            words[R.stride + R.truncated],
            actual[R.stride + R.reward],
        ]).toEqual([1, 0, 0]);
    } finally {
        env.dispose();
    }
});

function uniform(label: string, samples: number[], lo: number, hi: number, slack = 0) {
    const width = hi - lo;
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    const mean = samples.reduce((a, b) => a + b, 0) / samples.length;
    if (
        !(
            min >= lo - slack &&
            min < lo + width * 0.01 &&
            max <= hi + slack &&
            max > hi - width * 0.01 &&
            Math.abs(mean - (lo + hi) / 2) < width * 0.02
        )
    ) {
        throw new Error(
            `${label} expected U(${lo}, ${hi}), got min/mean/max ${min}/${mean}/${max}`,
        );
    }
}

test("Berkeley reset, observation noise, command and push distributions over 8192 worlds", () => {
    const worlds = 8192;
    const env = new CudaBerkeleyTask(worlds);
    try {
        env.reset(197);
        const pre = env.readBodies();
        const words = env.readResults();
        const read = new Float32Array(words.buffer, words.byteOffset, words.length);
        const timer = env.resetDiagnostics();
        const home = [
            -0.071, 0.103, -0.463, 0.983, -0.35, 0.126, 0.071, -0.103, -0.463, 0.983, -0.35, -0.126,
        ];
        const angleNoise = [0.03, 0.03, 0.03, 0.05, 0.08, 0.03];
        const each = (f: (w: number) => number) => Array.from({ length: worlds }, (_, w) => f(w));
        const clean = Array.from({ length: worlds }, (_, w) =>
            berkeleySensors(row(pre, w), undefined, []),
        );
        uniform(
            "reset x",
            each((w) => pre[w * rowWords + 60 + 68]),
            -0.5,
            0.5,
        );
        uniform(
            "reset y",
            each((w) => -pre[w * rowWords + 62 + 68]),
            -0.5,
            0.5,
        );
        uniform(
            "reset yaw",
            each((w) => {
                const [x, y, z, q] = row(pre, w).subarray(72, 76);
                return Math.atan2(-2 * (x * z - q * y), 1 - 2 * (y * y + z * z));
            }),
            -3.14,
            3.14,
        );
        uniform(
            "gait frequency",
            each((w) => timer[2 * w]),
            1.25,
            1.5,
        );
        uniform(
            "push interval",
            each((w) => timer[2 * w + 1] / 60),
            5,
            10,
        );
        const active = each((w) => w).filter((w) =>
            [9, 10, 11].some((k) => read[w * R.stride + k] !== 0),
        );
        expect((worlds - active.length) / worlds).toBeCloseTo(0.1, 2);
        for (let k = 0; k < 3; k++) {
            uniform(
                `command ${k}`,
                active.map((w) => read[w * R.stride + 9 + k]),
                -1,
                1,
            );
            uniform(
                `reset velocity ${k}`,
                each((w) => clean[w].globalVelocity[k]),
                -0.5,
                0.5,
                1e-6,
            );
            uniform(
                `reset spin ${k}`,
                each((w) => clean[w].gyro[k]),
                -0.5,
                0.5,
                1e-6,
            );
            uniform(
                `linear noise ${k}`,
                each((w) => read[w * R.stride + k] - clean[w].localVelocity[k]),
                -0.1,
                0.1,
                1e-6,
            );
            uniform(
                `gyro noise ${k}`,
                each((w) => read[w * R.stride + k + 3] - clean[w].gyro[k]),
                -0.2,
                0.2,
                1e-6,
            );
            uniform(
                `gravity noise ${k}`,
                each((w) => read[w * R.stride + k + 6] - clean[w].gravity[k]),
                -0.05,
                0.05,
                1e-6,
            );
        }
        for (let k = 0; k < 12; k++) {
            const scale = angleNoise[k % 6];
            uniform(
                `reset angle factor ${k}`,
                each((w) => clean[w].angles[k] / home[k]),
                0.5,
                1.5,
                1e-5,
            );
            uniform(
                `angle noise ${k}`,
                each((w) => read[w * R.stride + k + 12] - clean[w].angles[k] + home[k]),
                -scale,
                scale,
                1e-6,
            );
            uniform(
                `rate noise ${k}`,
                each((w) => read[w * R.stride + k + 24] - clean[w].rates[k]),
                -1.5,
                1.5,
                1e-6,
            );
        }
        env.setActions(new Float32Array(worlds * 12));
        // Stop each world after one push: over 599 calls only interval=300 can
        // be due a second time, so stop at 600 and evaluate that bucket separately.
        for (let t = 0; t < 599; t++) env.controlOnly();
        const post = env.readBodies();
        const eligible = each((w) => w).filter((w) => timer[2 * w + 1] < 600);
        const delta = eligible.map((w) => {
            const o = w * rowWords + 68 + 8;
            return [post[o] - pre[o], pre[o + 2] - post[o + 2]];
        });
        uniform(
            "push bearing",
            delta.map(([x, y]) => Math.atan2(y, x)),
            -Math.PI,
            Math.PI,
            1e-6,
        );
        uniform(
            "push magnitude",
            delta.map(([x, y]) => Math.hypot(x, y)),
            0.1,
            2,
            1e-6,
        );
        env.reset(197);
        expect(env.readResults()).toEqual(words);
        env.reset(198);
        expect(env.readResults()).not.toEqual(words);
    } finally {
        env.dispose();
    }
});
