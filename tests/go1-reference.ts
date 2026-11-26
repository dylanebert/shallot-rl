// Float64 reading of Playground go1/joystick.py, base.py and the feet-only MJCF
// at d59156e0. Use the translated geometry but do not run a CPU physics step.
import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics";

import type { ForwardReward } from "../src/forward-reward";
import { forwardMinimumHeight } from "../src/forward-reward";
import { forwardReference } from "./forward-reference";

const model = go1Model();
const home = [0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8];
type Vec = ArrayLike<number>;
const add = (a: Vec, b: Vec) => Array.from(a, (x, i) => x + b[i]);
const sub = (a: Vec, b: Vec) => Array.from(a, (x, i) => x - b[i]);
const mul = (a: Vec, k: number) => Array.from(a, (x) => x * k);
const dot = (a: Vec, b: Vec) => Array.from(a).reduce((s, x, i) => s + x * b[i], 0);
const cross = (a: Vec, b: Vec) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const rotate = (q: Vec, v: Vec) => {
    const t = cross(q, v);
    return add(v, mul(add(mul(t, q[3]), cross(q, t)), 2));
};
const inverse = (q: Vec) => [-q[0], -q[1], -q[2], q[3]];
const zUp = (v: Vec) => [v[0], -v[2], v[1]];
const limit = (x: number, min: number, max: number) => Math.min(max, Math.max(min, x));
const square = (x: number) => x * x;
const sum = (a: number[]) => a.reduce((s, x) => s + x, 0);

// Port stream (not JAX's key schedule). All task math below uses JS float64.
function hash(n: number) {
    n = Math.imul(n ^ (n >>> 16), 0x7feb352d);
    n = Math.imul(n ^ (n >>> 15), 0x846ca68b);
    return (n ^ (n >>> 16)) >>> 0;
}
export class JoystickReference {
    private rng: number;
    private command: number[] = [];
    private wait = 0;
    private air = [0, 0, 0, 0];
    private peak = [0, 0, 0, 0];
    private contact = [0, 0, 0, 0];
    private last = Array<number>(12).fill(0);
    private steps = 0;
    private start?: number[];
    constructor(
        seed: number,
        world: number,
        private readonly forward?: ForwardReward,
    ) {
        this.rng = hash(seed ^ hash(world));
    }
    private uniform() {
        this.rng = (this.rng + 0x9e3779b9) >>> 0;
        return (hash(this.rng) >>> 8) / 2 ** 24;
    }
    private signed() {
        return this.uniform() * 2 - 1;
    }
    private timer() {
        return Math.round(-300 * Math.log1p(-this.uniform()));
    }
    reset() {
        for (let i = 0; i < 9; i++) this.uniform();
        this.wait = this.timer();
        this.command = [1.5, 0.8, 1.2].map((x) => x * this.signed());
        this.air.fill(0);
        this.peak.fill(0);
        this.contact.fill(0);
        this.last.fill(0);
        this.steps = 0;
        this.start = undefined;
        for (let i = 0; i < 33; i++) this.uniform(); // initial observation
    }
    step(before: Float32Array, after: Float32Array, action: number[], elapsed = this.steps) {
        const pre = go1Sensors(before),
            now = go1Sensors(after);
        const halfExtent = this.forward?.race ? 256 : 50;
        const contacts = now.sites.map(([x, y, z]) =>
            Number(
                Math.hypot(
                    Math.max(0, Math.abs(x) - halfExtent),
                    Math.max(0, y, -2 - y),
                    Math.max(0, Math.abs(z) - halfExtent),
                ) <= 0.023,
            ),
        );
        const drive = pre.angle.map((x, i) => {
            const h = model[i + 1].hinge!;
            return limit(
                35 *
                    (limit(
                        Math.fround(Math.fround(home[i]) + 0.5 * action[i]),
                        Math.fround(h.range[0]),
                        Math.fround(h.range[1]),
                    ) -
                        x),
                -h.maxForce,
                h.maxForce,
            );
        });
        const first = contacts.map((contact, i) =>
            this.air[i] > 0 && (contact || this.contact[i]) ? 1 : 0,
        );
        this.air = this.air.map((x) => x + 1 / 60);
        this.peak = this.peak.map((x, i) => Math.max(x, now.height[i]));
        const acceleration = rotate(
            inverse(now.quat),
            add(
                [0, 9.81, 0],
                elapsed === 0 ? [0, 0, 0] : mul(sub(now.imuVelocity, pre.imuVelocity), 60),
            ),
        );
        const relative = sub(now.angle, home);
        const clean = [...now.local, ...now.gyro, ...now.gravity, ...relative, ...now.speed];
        const scales = [0.1, 0.2, 0.05, 0.03, 1.5];
        this.start ??= pre.origin;
        const fallen = this.forward
            ? !Number.isFinite(now.origin[1]) ||
              now.origin[1] <= forwardMinimumHeight(model[0].position[1]) ||
              ![
                  ...clean,
                  ...acceleration,
                  ...now.spin,
                  ...drive,
                  ...now.feet.flat(),
                  ...now.sites.flat(),
                  ...this.air,
                  ...now.origin,
                  ...now.facing,
                  ...this.last,
              ].every(Number.isFinite)
            : now.up[2] < 0;
        const course =
            this.forward &&
            forwardReference(
                this.forward,
                this.start,
                now.origin,
                rotate(now.quat, [1, 0, 0]),
                now.originVelocity,
                !fallen,
                action,
            );
        const policy = [
            ...clean.map(
                (x, i) => x + scales[i < 9 ? Math.floor(i / 3) : i < 21 ? 3 : 4] * this.signed(),
            ),
            ...this.last,
            ...(course?.command ?? this.command),
        ];
        const value = [
            ...policy,
            ...now.gyro,
            ...acceleration,
            ...now.gravity,
            ...now.local,
            ...now.spin,
            ...relative,
            ...now.speed,
            ...drive,
            ...this.contact,
            ...now.feet.flat(),
            ...this.air,
            0,
            0,
            0,
            0,
        ];
        const terminated = Number(fallen || course?.outside || course?.invalid || false);
        this.steps = elapsed + 1;
        const truncated = Number(this.steps >= 1200 && !terminated);
        const command = course?.raceCommand ?? this.command;
        const cmdNorm = Math.hypot(...command);
        const moving = Number(cmdNorm > 0.01);
        const speed = now.feet.map((v) => Math.hypot(v[0], v[1]));
        const terms = [
            (this.forward?.race ? this.forward.race.target / this.forward.race.start : 1) *
                Math.exp(
                    -(square(command[0] - now.local[0]) + square(command[1] - now.local[1])) / 0.25,
                ),
            0.5 * Math.exp(-square(command[2] - now.gyro[2]) / 0.25),
            -0.5 * square(now.imuVelocity[1]),
            -0.05 * (square(now.spin[0]) + square(now.spin[1])),
            -5 * (square(now.up[0]) + square(now.up[1])),
            -Number(cmdNorm < 0.01) * sum(relative.map(Math.abs)),
            -terminated,
            0.5 * Math.exp(-sum(relative.map((x, i) => square(x) * (i % 3 === 2 ? 0.1 : 1)))),
            -0.0002 * (Math.hypot(...drive) + sum(drive.map(Math.abs))),
            -0.01 * sum(action.map((x, i) => square(x - this.last[i]))),
            -0.001 * sum(drive.map((x, i) => Math.abs(x * now.speed[i]))),
            -0.1 * moving * sum(speed.map((x, i) => square(x) * contacts[i])),
            -2 * sum(speed.map((x, i) => Math.sqrt(x) * Math.abs(now.height[i] - 0.1))),
            -0.2 * moving * sum(this.peak.map((x, i) => square(x / 0.1 - 1) * first[i])),
            0.1 * moving * sum(this.air.map((x, i) => (x - 0.1) * first[i])),
            -sum(
                now.angle.map((x, i) => {
                    const [lo, hi] = model[i + 1].hinge!.range.map((x) => x * 0.95);
                    return Math.max(0, lo - x, x - hi);
                }),
            ),
        ].map((x) => 0.02 * x);
        this.last = action;
        this.contact = contacts;
        this.air = this.air.map((x, i) => (contacts[i] ? 0 : x));
        this.peak = this.peak.map((x, i) => (contacts[i] ? 0 : x));
        const due = --this.wait <= 0;
        if (due) {
            const fresh = [1.5, 0.8, 1.2].map((x) => x * this.signed());
            const candidate = [0.9, 0.25, 0.5].map((p, i) => (this.uniform() < p ? fresh[i] : 0));
            this.command = this.command.map((old, i) =>
                this.uniform() < 0.5 ? candidate[i] : old,
            );
        }
        if (due || terminated) this.wait = this.timer();
        if (terminated || truncated) this.steps = 0;
        return {
            policy,
            value,
            terms,
            reward: course?.reward ?? limit(sum(terms), 0, 10000),
            terminated,
            truncated,
        };
    }
}

export function go1Sensors(rows: Float32Array) {
    const read = (b: number, l: number, n = 3) =>
        rows.subarray(b * BODY_LAYOUT.stride + l, b * BODY_LAYOUT.stride + l + n);
    const q = (b: number) => read(b, BODY_LAYOUT.rotation, 4);
    const spin = (b: number) => read(b, BODY_LAYOUT.angularVelocity);
    const lever = (b: number, site: number[]) => rotate(q(b), sub(site, model[b - 1].center));
    const velocity = (b: number, site: number[]) =>
        add(read(b, BODY_LAYOUT.linearVelocity), cross(spin(b), lever(b, site)));
    const imuVelocity = velocity(1, [-0.01592, -0.06659, -0.00617]);
    const quat = q(1),
        toLocal = inverse(quat);
    const angle: number[] = [],
        speed: number[] = [];
    for (let i = 1; i < model.length; i++) {
        const joint = model[i],
            b = i + 1,
            p = joint.parent + 1;
        const axis = joint.hinge!.axis;
        // Scalar and axial parts of inverse(parent) * child, then unwrap about the limit midpoint.
        const qa = q(p),
            qb = q(b);
        const w = dot(qa, qb);
        const axial = dot(
            axis,
            add(sub(mul(qb, qa[3]).slice(0, 3), mul(qa, qb[3]).slice(0, 3)), cross(qb, qa)),
        );
        const a = 2 * Math.atan2(axial, w);
        angle.push(a - 2 * Math.PI * Math.floor((a - joint.midpoint + Math.PI) / (2 * Math.PI)));
        speed.push(dot(rotate(qa, axis), sub(spin(b), spin(p))));
    }
    const foot = [0, 0, -0.213];
    const calves = [4, 7, 10, 13];
    const sites = calves.map((b) => add(read(b, BODY_LAYOUT.position), lever(b, foot)));
    return {
        quat,
        facing: rotate(quat, [1, 0, 0]),
        origin: add(read(1, BODY_LAYOUT.position), lever(1, [0, 0, 0])),
        originVelocity: velocity(1, [0, 0, 0]),
        imuVelocity,
        angle,
        speed,
        local: rotate(toLocal, imuVelocity),
        gyro: rotate(toLocal, spin(1)),
        gravity: rotate(toLocal, [0, -1, 0]),
        spin: zUp(spin(1)),
        up: zUp(rotate(quat, [0, 0, 1])),
        feet: calves.map((b) => zUp(velocity(b, foot))),
        sites,
        height: sites.map((v) => v[1]),
    };
}
