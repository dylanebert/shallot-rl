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
    releaseGo1Armature,
    spawnGo1,
} from "@dylanebert/shallot-gpu-physics";
import type { RunnerPolicy } from "./cpu-policy";
import {
    courseCommand,
    forwardAxis,
    forwardMinimumHeight,
    forwardProjection,
    forwardReward,
    forwardYawNoise,
    outsideLateralBound,
    raceCommand,
    sidewaysProjection,
} from "./forward-reward";
import { GO1_RESULT_LAYOUT as R } from "./go1-layout";
import { GO1_TASK as task } from "./go1-task";
import { raceGroundHalfExtent } from "./race-reward";
import type { ControllerOptions, StandardRunOptions, StandardWorld } from "./standard-controller";

const model = go1Model();
const { reward: scoring } = task;
const weight = scoring.weights;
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

function sensors(rows: Float32Array, halfExtent: number) {
    const read = (b: number, field: number, n = 3) =>
        rows.subarray(b * BODY_LAYOUT.stride + field, b * BODY_LAYOUT.stride + field + n);
    const q = (b: number) => read(b, BODY_LAYOUT.rotation, 4);
    const spin = (b: number) => read(b, BODY_LAYOUT.angularVelocity);
    const lever = (b: number, site: readonly number[]) =>
        rotate(q(b), sub(site, model[b - 1].center));
    const velocity = (b: number, arm: number[]) =>
        add(read(b, BODY_LAYOUT.linearVelocity), cross(spin(b), arm));
    const imu = velocity(1, lever(1, task.imuSite));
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
    const feet = task.footBodies.map((b) => {
        const arm = lever(b, task.footSite);
        const position = add(read(b, BODY_LAYOUT.position), arm);
        const [x, y, z] = position;
        return {
            position,
            height: y,
            velocity: zUp(velocity(b, arm)),
            contact:
                Math.hypot(
                    Math.max(0, Math.abs(x) - halfExtent),
                    Math.max(0, y - task.floor.top, task.floor.bottom - y),
                    Math.max(0, Math.abs(z) - halfExtent),
                ) <= task.footRadius,
        };
    });
    return {
        imu,
        position: add(read(1, BODY_LAYOUT.position), lever(1, [0, 0, 0])),
        heading: rotate(q(1), [1, 0, 0]),
        originVelocity: velocity(1, lever(1, [0, 0, 0])),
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
    policy: RunnerPolicy,
    episodes: number,
    seed: number,
    record: (frame: Uint8Array) => void,
    stopOnFall = false,
    heldCommand?: readonly [forward: number, lateral: number, yawRate: number],
    options: StandardRunOptions = {},
) {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, Go1Plugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnGo1(
                world,
                policy.forwardReward?.race ? raceGroundHalfExtent : undefined,
            );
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
        const controller = controlStandardGo1(
            world,
            entities,
            policy,
            episodes,
            seed,
            { ...options, restore: true },
            stopOnFall,
            heldCommand,
        );
        for (;;) {
            const next = controller.next();
            if (next.done) return next.value;
            if (next.value) record(next.value);
            else world.tick();
        }
    } finally {
        app.dispose();
    }
}

export function spawnStandardGo1(world: StandardWorld) {
    return spawnGo1(world);
}

/** Advance to the next action (undefined) or to the scored post-step frame. */
export function* controlStandardGo1(
    world: StandardWorld,
    entities: number[],
    policy: RunnerPolicy,
    episodes: number,
    seed: number,
    options: ControllerOptions = {},
    stopOnFall = false,
    heldCommand?: readonly [number, number, number],
): Generator<Uint8Array | undefined, number[]> {
    const snapshot = options.restore ? world.snapshot() : undefined;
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
        const timer = () => Math.round(-task.command.meanWaitSteps * Math.log1p(-uniform()));
        const sampleCommand = () => task.command.range.map((scale) => scale * signed());
        const x = task.reset.translation * signed();
        const z = task.reset.translation * signed();
        const [tx, tz] = options.point ?? [x, z];
        const translation = [tx, 0, tz];
        const forward = policy.forwardReward;
        const courseHeading = options.heading ?? forward?.heading ?? 0;
        const axis = forward && forwardAxis({ heading: courseHeading });
        const sampledHalf = (forward ? forwardYawNoise / 2 : task.reset.halfYaw) * signed();
        const half = forward
                ? sampledHalf - courseHeading / 2
                : options.heading === undefined
                  ? sampledHalf
                  : -options.heading / 2,
            s = Math.sin(half),
            c = Math.cos(half);
        const yaw = [0, s, 0, c];
        const linear = [signed(), signed(), signed()].map((x) => task.reset.linearVelocity * x);
        const spin = rotate(
            yaw,
            rotate(
                model[0].rotation,
                [signed(), signed(), signed()].map((x) => task.reset.angularVelocity * x),
            ),
        );
        const reset = () => {
            if (snapshot) world.restore(snapshot);
            model.forEach((body, i) => {
                const entity = entities[i + 1];
                const [x, y, z, w] = body.rotation;
                const q: [number, number, number, number] = [
                    c * x + s * z,
                    c * y + s * w,
                    c * z - s * x,
                    c * w - s * y,
                ];
                const p = add(translation, rotate(yaw, body.position)) as [number, number, number];
                const arm = sub(add(p, rotate(q, body.center)), [
                    translation[0],
                    task.reset.pivotHeight,
                    translation[2],
                ]);
                setTransform(world, entity, p, q);
                setLinearVelocity(world, entity, xyz(add(linear, cross(spin, arm))));
                setAngularVelocity(world, entity, xyz(spin));
            });
        };
        let wait = timer();
        const sampled = sampleCommand();
        let command = heldCommand ?? sampled;
        let last: Float32Array = new Float32Array(12);
        let contact = [0, 0, 0, 0],
            air = [0, 0, 0, 0],
            peak = [0, 0, 0, 0];
        let start = [tx, 0, tz];
        const sideways = (s: Sensors) =>
            axis ? sidewaysProjection(axis, s.position[0] - start[0], s.position[2] - start[2]) : 0;
        const observe = (s: Sensors, force: number[], acceleration: number[]) => {
            const clean = [...s.linear, ...s.gyro, ...s.gravity, ...s.error, ...s.rates];
            const actor = Float32Array.from([
                ...clean.map(
                    (x, i) =>
                        x +
                        (i < 3
                            ? task.observationNoise.linear
                            : i < 6
                              ? task.observationNoise.gyro
                              : i < 9
                                ? task.observationNoise.gravity
                                : i < 21
                                  ? task.observationNoise.jointAngle
                                  : task.observationNoise.jointRate) *
                            signed(),
                ),
                ...last,
                ...(forward ? courseCommand(s.heading, courseHeading, sideways(s)) : command),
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
        const halfExtent = forward?.race ? raceGroundHalfExtent : task.floor.halfExtent;
        let before = sensors(rows(), halfExtent);
        start = before.position;
        const first = observe(
            before,
            Array(12).fill(0),
            rotate(before.local, [0, task.gravity, 0]),
        );
        let observation = first,
            total = 0,
            reportedReward = 0,
            steps = 0;
        let passive = false;
        const idle = new Float32Array(model.length - 1);
        for (let step = 0; options.continuous || step < task.episodeSteps; step++) {
            const action = passive ? idle : policy.actions(observation.actor);
            const target = GO1_HOME.map((x, i) =>
                Math.fround(Math.fround(x) + task.actionScale * action[i]),
            );
            const force = before.joints.map(({ angle }, i) => {
                const { range, maxForce } = model[i + 1].hinge!;
                return clamp(
                    task.driveGain * (clamp(target[i], range[0], range[1]) - angle),
                    -maxForce,
                    maxForce,
                );
            });
            if (!passive) applyGo1Targets(world, entities, target);
            yield;
            const body = rows();
            const now = sensors(body, halfExtent);
            const landing = now.feet.map((foot, i) => air[i] > 0 && (foot.contact || contact[i]));
            air = air.map((x) => x + task.controlDt);
            peak = peak.map((x, i) => Math.max(x, now.feet[i].height));
            const acceleration = rotate(
                now.local,
                add(
                    [0, task.gravity, 0],
                    steps ? times(sub(now.imu, before.imu), task.controlHz) : [0, 0, 0],
                ),
            );
            const final = observe(now, force, acceleration);
            const fallen = forward
                ? !Number.isFinite(now.position[1]) ||
                  now.position[1] <= forwardMinimumHeight(task.reset.pivotHeight) ||
                  !final.critic.every(Number.isFinite) ||
                  now.feet.some((foot) => !foot.position.every(Number.isFinite))
                : now.up[2] < 0;
            const done = fallen || outsideLateralBound(forward, sideways(now));
            if (!passive && options.continuous && options.passiveOnTermination && done) {
                releaseGo1Armature(world, entities);
                passive = true;
            }
            steps++;
            const truncated = steps === task.episodeSteps && !done;
            const scored = forward?.race
                ? raceCommand(forward.race.target, now.heading, courseHeading)
                : command;
            const norm = Math.hypot(...scored);
            const moving = norm > scoring.commandThreshold;
            const speed = now.feet.map(({ velocity }) => Math.hypot(velocity[0], velocity[1]));
            const terms = [
                weight.linearTracking *
                    (forward?.race ? forward.race.target / forward.race.start : 1) *
                    Math.exp(
                        (-1 / scoring.trackingSigma) *
                            ((scored[0] - now.linear[0]) ** 2 + (scored[1] - now.linear[1]) ** 2),
                    ),
                weight.yawTracking *
                    Math.exp((-1 / scoring.trackingSigma) * (scored[2] - now.gyro[2]) ** 2),
                weight.verticalVelocity * now.imu[1] ** 2,
                weight.horizontalSpin * (now.spin[0] ** 2 + now.spin[1] ** 2),
                weight.tilt * (now.up[0] ** 2 + now.up[1] ** 2),
                norm < scoring.commandThreshold
                    ? weight.standStill * sum(now.error.map(Math.abs))
                    : 0,
                weight.fall * Number(done),
                weight.pose *
                    Math.exp(
                        -sum(
                            now.error.map(
                                (x, i) => x ** 2 * (i % 3 === 2 ? scoring.kneePoseFactor : 1),
                            ),
                        ),
                    ),
                weight.force * (Math.hypot(...force) + sum(force.map(Math.abs))),
                weight.actionRate * sum(Array.from(action, (x, i) => (x - last[i]) ** 2)),
                weight.power * sum(force.map((x, i) => Math.abs(x * now.rates[i]))),
                moving
                    ? weight.slip * sum(speed.map((x, i) => (now.feet[i].contact ? x ** 2 : 0)))
                    : 0,
                weight.clearance *
                    sum(
                        speed.map(
                            (x, i) =>
                                Math.sqrt(x) * Math.abs(now.feet[i].height - scoring.swingHeight),
                        ),
                    ),
                moving
                    ? weight.swing *
                      sum(peak.map((x, i) => (landing[i] ? (x / scoring.swingHeight - 1) ** 2 : 0)))
                    : 0,
                moving
                    ? weight.air * sum(air.map((x, i) => (landing[i] ? x - scoring.airTime : 0)))
                    : 0,
                weight.limits *
                    sum(
                        now.joints.map(({ angle }, i) => {
                            const [lo, hi] = model[i + 1].hinge!.range;
                            return Math.max(
                                0,
                                scoring.softLimitFactor * lo - angle,
                                angle - scoring.softLimitFactor * hi,
                            );
                        }),
                    ),
            ].map((x) => scoring.dt * x);
            const reward =
                axis && !forward?.race
                    ? forwardReward(
                          forwardProjection(axis, now.originVelocity[0], now.originVelocity[2]),
                          !fallen,
                          action,
                      )
                    : clamp(sum(terms), 0, scoring.cap);
            observation = done || truncated ? first : final;
            const base = body.length + action.length;
            const frame = new Float32Array(base + R.stride);
            frame.set(body);
            frame.set(action, body.length);
            frame.set(observation.actor, base + R.observation);
            frame.set(final.actor, base + R.finalObservation);
            frame[base + R.reward] = reward;
            new Uint32Array(frame.buffer).set(
                [Number(done), Number(truncated), steps],
                base + R.terminated,
            );
            frame.set(observation.critic, base + R.valueObservation);
            frame.set(final.critic, base + R.finalValueObservation);
            frame.set(terms, base + R.terms);
            yield new Uint8Array(frame.buffer);
            total += reward;
            if (axis && !options.continuous && (done || truncated) && options.courseEpisode) {
                options.courseEpisode(
                    forwardProjection(axis, now.position[0] - start[0], now.position[2] - start[2]),
                    steps * task.controlDt,
                    total - reportedReward,
                );
                reportedReward = total;
            }
            if (!options.continuous && done && stopOnFall) break;
            last = action;
            contact = now.feet.map((f) => Number(f.contact));
            air = air.map((x, i) => (contact[i] ? 0 : x));
            peak = peak.map((x, i) => (contact[i] ? 0 : x));
            const due = --wait <= 0;
            if (due) {
                const candidate = sampleCommand().map((x, i) =>
                    uniform() < task.command.nonzeroProbability[i] ? x : 0,
                );
                const next = command.map((x, i) =>
                    uniform() < task.command.replaceProbability ? candidate[i] : x,
                );
                command = heldCommand ?? next;
            }
            if (due || done) wait = timer();
            if (!options.continuous && (done || truncated)) {
                reset();
                steps = 0;
                before = sensors(rows(), halfExtent);
            } else before = now;
        }
        returns.push(total / task.episodeSteps);
    }
    return returns;
}
