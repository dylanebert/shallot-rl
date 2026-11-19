import {
    createApp,
    GlobalTransform,
    StandardPhysicsPlugin,
    StepPhysicsSystem,
} from "@dylanebert/shallot";
import {
    getAngularVelocity,
    PhysicsWorldDefinition,
    SyncPhysicsConstraintsSystem,
    setAngularVelocity,
    setLinearVelocity,
    setTransform,
} from "@dylanebert/shallot/standard/physics";
import {
    applyGo1Targets,
    BODY_LAYOUT,
    GO1_HOME,
    Go1Plugin,
    go1Model,
    spawnGo1,
} from "@dylanebert/shallot-gpu-physics";
import type { CPUPolicy } from "./cpu-policy";
import { GO1_RESULT_WORDS } from "./record";

const model = go1Model();
type Vec = ArrayLike<number>;
const add = (a: Vec, b: Vec) => Array.from(a, (x, i) => x + b[i]);
const sub = (a: Vec, b: Vec) => Array.from(a, (x, i) => x - b[i]);
const times = (a: Vec, k: number) => Array.from(a, (x) => x * k);
const cross = (a: Vec, b: Vec) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const dot = (a: Vec, b: Vec) => Array.from(a).reduce((sum, x, i) => sum + x * b[i], 0);
const conjugate = (q: Vec) => [-q[0], -q[1], -q[2], q[3]];
const rotate = (q: Vec, v: Vec) => add(v, times(cross(q, add(cross(q, v), times(v, q[3]))), 2));
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const sum = (a: number[]) => a.reduce((total, x) => total + x, 0);
const zUp = (v: Vec) => [v[0], -v[2], v[1]];
const xyz = ([x, y, z]: number[]) => ({ x, y, z });
function hash(x: number) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
}

function sensors(rows: Float32Array) {
    const read = (b: number, field: number, n = 3) =>
        rows.subarray(b * BODY_LAYOUT.stride + field, b * BODY_LAYOUT.stride + field + n);
    const q = (b: number) => read(b, BODY_LAYOUT.rotation, 4);
    const spin = (b: number) => read(b, BODY_LAYOUT.angularVelocity);
    const lever = (b: number, site: number[]) => rotate(q(b), sub(site, model[b - 1].center));
    const velocity = (b: number, arm: number[]) =>
        add(read(b, BODY_LAYOUT.linearVelocity), cross(spin(b), arm));
    const imu = velocity(1, lever(1, [-0.01592, -0.06659, -0.00617]));
    const local = conjugate(q(1));
    const joints = model.slice(1).map((body, i) => {
        const parent = body.parent + 1,
            child = i + 2;
        const axis = body.hinge!.axis;
        const a = q(parent),
            b = q(child);
        const vector = add(
            sub(times(b.subarray(0, 3), a[3]), times(a.subarray(0, 3), b[3])),
            cross(b, a),
        );
        const twist = 2 * Math.atan2(dot(vector, axis), dot(a, b));
        return {
            angle:
                twist - 2 * Math.PI * Math.floor((twist - body.midpoint + Math.PI) / (2 * Math.PI)),
            rate: dot(rotate(a, axis), sub(spin(child), spin(parent))),
        };
    });
    const feet = [4, 7, 10, 13].map((b) => {
        const arm = lever(b, [0, 0, -0.213]);
        const [x, y, z] = add(read(b, BODY_LAYOUT.position), arm);
        return {
            height: y,
            velocity: zUp(velocity(b, arm)),
            contact:
                Math.hypot(
                    Math.max(0, Math.abs(x) - 50),
                    Math.max(0, y, -2 - y),
                    Math.max(0, Math.abs(z) - 50),
                ) <= 0.023,
        };
    });
    return {
        imu,
        local,
        feet,
        joints,
        linear: rotate(local, imu),
        gyro: rotate(local, spin(1)),
        gravity: rotate(local, [0, -1, 0]),
        up: zUp(rotate(q(1), [0, 0, 1])),
        spin: zUp(spin(1)),
        error: joints.map(({ angle }, i) => angle - GO1_HOME[i]),
        rates: joints.map(({ rate }) => rate),
    };
}

type Sensors = ReturnType<typeof sensors>;

/** One seeded Go1 joystick world over standard Box3D, independent of WebGPU. */
export async function runStandardGo1(
    policy: CPUPolicy,
    episodes: number,
    seed: number,
    record: (frame: Uint8Array) => void,
    stopOnFall = false,
) {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, Go1Plugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnGo1(world);
        },
    });
    const world = app.world;
    try {
        for (const system of StandardPhysicsPlugin.systems!) {
            if (system === StepPhysicsSystem) break;
            // Install Go1's mass data before saving the pre-step world.
            if (system === SyncPhysicsConstraintsSystem)
                for (const initializer of Go1Plugin.systems!) initializer.update?.(world);
            system.update?.(world);
        }
        const snapshot = world.snapshot();
        const t = world.storage(GlobalTransform);
        const rows = () => {
            const rows = new Float32Array(entities.length * BODY_LAYOUT.stride);
            entities.forEach((e, b) => {
                const q = [
                    t.rotation.x.get(e),
                    t.rotation.y.get(e),
                    t.rotation.z.get(e),
                    t.rotation.w.get(e),
                ];
                const p = [t.translation.x.get(e), t.translation.y.get(e), t.translation.z.get(e)];
                const center = b ? add(p, rotate(q, model[b - 1].center)) : p;
                const v = t.linearVelocity,
                    w = getAngularVelocity(world, e);
                const base = b * BODY_LAYOUT.stride;
                rows.set(center, base + BODY_LAYOUT.position);
                rows.set(q, base + BODY_LAYOUT.rotation);
                rows.set([v.x.get(e), v.y.get(e), v.z.get(e)], base + BODY_LAYOUT.linearVelocity);
                if (w) rows.set([w.x, w.y, w.z], base + BODY_LAYOUT.angularVelocity);
            });
            return rows;
        };
        const returns: number[] = [];
        for (let episode = 0; episode < episodes; episode++) {
            let rng = hash(seed ^ hash(episode));
            const uniform = () => {
                rng = (rng + 0x9e3779b9) >>> 0;
                return (hash(rng) >>> 8) / 16777216;
            };
            const signed = () => 2 * uniform() - 1;
            const timer = () => Math.round(-300 * Math.log1p(-uniform()));
            const sampleCommand = () => [1.5, 0.8, 1.2].map((scale) => scale * signed());
            const translation = [0.5 * signed(), 0, 0.5 * signed()];
            const half = 1.57 * signed(),
                s = Math.sin(half),
                c = Math.cos(half);
            const yaw = [0, s, 0, c];
            const linear = [signed(), signed(), signed()].map((x) => 0.5 * x);
            const spin = rotate(
                yaw,
                rotate(
                    model[0].rotation,
                    [signed(), signed(), signed()].map((x) => 0.5 * x),
                ),
            );
            const reset = () => {
                world.restore(snapshot);
                model.forEach((body, i) => {
                    const entity = entities[i + 1];
                    const [x, y, z, w] = body.rotation;
                    const q: [number, number, number, number] = [
                        c * x + s * z,
                        c * y + s * w,
                        c * z - s * x,
                        c * w - s * y,
                    ];
                    const p = add(translation, rotate(yaw, body.position)) as [
                        number,
                        number,
                        number,
                    ];
                    const arm = sub(add(p, rotate(q, body.center)), [
                        translation[0],
                        0.278,
                        translation[2],
                    ]);
                    setTransform(world, entity, p, q);
                    setLinearVelocity(world, entity, xyz(add(linear, cross(spin, arm))));
                    setAngularVelocity(world, entity, xyz(spin));
                });
            };
            let wait = timer(),
                command = sampleCommand();
            let last: Float32Array = new Float32Array(12);
            let contact = [0, 0, 0, 0],
                air = [0, 0, 0, 0],
                peak = [0, 0, 0, 0];
            const observe = (s: Sensors, force: number[], acceleration: number[]) => {
                const clean = [...s.linear, ...s.gyro, ...s.gravity, ...s.error, ...s.rates];
                const actor = Float32Array.from([
                    ...clean.map(
                        (x, i) =>
                            x +
                            (i < 3 ? 0.1 : i < 6 ? 0.2 : i < 9 ? 0.05 : i < 21 ? 0.03 : 1.5) *
                                signed(),
                    ),
                    ...last,
                    ...command,
                ]);
                const critic = Float32Array.from([
                    ...actor,
                    ...s.gyro,
                    ...acceleration,
                    ...s.gravity,
                    ...s.linear,
                    ...s.spin,
                    ...s.error,
                    ...s.rates,
                    ...force,
                    ...contact,
                    ...s.feet.flatMap((f) => f.velocity),
                    ...air,
                    0,
                    0,
                    0,
                    0,
                ]);
                return { actor, critic };
            };
            reset();
            let before = sensors(rows());
            const first = observe(before, Array(12).fill(0), rotate(before.local, [0, 9.81, 0]));
            let observation = first,
                total = 0,
                steps = 0;
            for (let step = 0; step < 1200; step++) {
                const action = policy.actions(observation.actor);
                const target = GO1_HOME.map((x, i) =>
                    Math.fround(Math.fround(x) + 0.5 * action[i]),
                );
                const force = before.joints.map(({ angle }, i) => {
                    const { range, maxForce } = model[i + 1].hinge!;
                    return clamp(
                        35 * (clamp(target[i], range[0], range[1]) - angle),
                        -maxForce,
                        maxForce,
                    );
                });
                applyGo1Targets(world, entities, target);
                world.tick();
                const body = rows();
                const now = sensors(body);
                const landing = now.feet.map(
                    (foot, i) => air[i] > 0 && (foot.contact || contact[i]),
                );
                air = air.map((x) => x + 1 / 60);
                peak = peak.map((x, i) => Math.max(x, now.feet[i].height));
                const acceleration = rotate(
                    now.local,
                    add([0, 9.81, 0], steps ? times(sub(now.imu, before.imu), 60) : [0, 0, 0]),
                );
                const final = observe(now, force, acceleration);
                const done = now.up[2] < 0;
                steps++;
                const truncated = steps === 1200 && !done;
                const norm = Math.hypot(...command);
                const moving = norm > 0.01;
                const speed = now.feet.map(({ velocity }) => Math.hypot(velocity[0], velocity[1]));
                const terms = [
                    Math.exp(
                        -4 *
                            ((command[0] - now.linear[0]) ** 2 + (command[1] - now.linear[1]) ** 2),
                    ),
                    0.5 * Math.exp(-4 * (command[2] - now.gyro[2]) ** 2),
                    -0.5 * now.imu[1] ** 2,
                    -0.05 * (now.spin[0] ** 2 + now.spin[1] ** 2),
                    -5 * (now.up[0] ** 2 + now.up[1] ** 2),
                    norm < 0.01 ? -sum(now.error.map(Math.abs)) : 0,
                    -Number(done),
                    0.5 * Math.exp(-sum(now.error.map((x, i) => x ** 2 * (i % 3 === 2 ? 0.1 : 1)))),
                    -0.0002 * (Math.hypot(...force) + sum(force.map(Math.abs))),
                    -0.01 * sum(Array.from(action, (x, i) => (x - last[i]) ** 2)),
                    -0.001 * sum(force.map((x, i) => Math.abs(x * now.rates[i]))),
                    moving
                        ? -0.1 * sum(speed.map((x, i) => (now.feet[i].contact ? x ** 2 : 0)))
                        : 0,
                    -2 *
                        sum(speed.map((x, i) => Math.sqrt(x) * Math.abs(now.feet[i].height - 0.1))),
                    moving
                        ? -0.2 * sum(peak.map((x, i) => (landing[i] ? (x / 0.1 - 1) ** 2 : 0)))
                        : 0,
                    moving ? 0.1 * sum(air.map((x, i) => (landing[i] ? x - 0.1 : 0))) : 0,
                    -sum(
                        now.joints.map(({ angle }, i) => {
                            const [lo, hi] = model[i + 1].hinge!.range;
                            return Math.max(0, 0.95 * lo - angle, angle - 0.95 * hi);
                        }),
                    ),
                ].map((x) => 0.02 * x);
                const reward = clamp(sum(terms), 0, 10000);
                observation = done || truncated ? first : final;
                const base = body.length + action.length;
                const frame = new Float32Array(base + GO1_RESULT_WORDS);
                frame.set(body);
                frame.set(action, body.length);
                frame.set(observation.actor, base);
                frame.set(final.actor, base + 48);
                frame[base + 96] = reward;
                new Uint32Array(frame.buffer).set(
                    [Number(done), Number(truncated), steps],
                    base + 97,
                );
                frame.set(observation.critic, base + 101);
                frame.set(final.critic, base + 224);
                frame.set(terms, base + 347);
                record(new Uint8Array(frame.buffer));
                total += reward;
                if (done && stopOnFall) break;
                last = action;
                contact = now.feet.map((f) => Number(f.contact));
                air = air.map((x, i) => (contact[i] ? 0 : x));
                peak = peak.map((x, i) => (contact[i] ? 0 : x));
                const due = --wait <= 0;
                if (due) {
                    const candidate = sampleCommand().map((x, i) =>
                        uniform() < [0.9, 0.25, 0.5][i] ? x : 0,
                    );
                    command = command.map((x, i) => (uniform() < 0.5 ? candidate[i] : x));
                }
                if (due || done) wait = timer();
                if (done || truncated) {
                    reset();
                    steps = 0;
                    before = sensors(rows());
                } else before = now;
            }
            returns.push(total / 1200);
        }
        return returns;
    } finally {
        app.dispose();
    }
}
