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
    setTransform,
} from "@dylanebert/shallot/standard/physics";
import {
    applyOp3Targets,
    Op3Plugin,
    releaseOp3Armature,
    spawnOp3,
} from "@dylanebert/shallot-gpu-physics";
import {
    conjugate,
    op3Model,
    qmul,
    rotate,
    twistAngle,
} from "@dylanebert/shallot-gpu-physics/rows";
import type { RunnerPolicy } from "./cpu-policy";
import {
    courseCommand,
    forwardAxis,
    forwardProjection,
    forwardReward,
    forwardYawNoise,
    outsideLateralBound,
    raceCommand,
    raceTracking,
    sidewaysProjection,
} from "./forward-reward";
import { OP3_ACTIONS, OP3_FRAME, OP3_OBSERVATIONS, op3Task, OP3_RESULT as R } from "./op3-task";
import type { ControllerOptions, StandardRunOptions, StandardWorld } from "./standard-controller";

type V = [number, number, number];
type Q = [number, number, number, number];
const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = ([x, y, z]: V, [a, b, c]: V): V => [y * c - z * b, z * a - x * c, x * b - y * a];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const zero: V = [0, 0, 0];
const clamp = (x: number, max: number) => Math.max(-max, Math.min(max, x));
function hash(x: number) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
}

/** Seeded deterministic actor over standard Box3D. Records each transition before reset. */
export async function runStandardOp3(
    policy: RunnerPolicy,
    episodes: number,
    seed: number,
    record: (frame: Uint8Array) => void,
    firstEpisodeOnly = false,
    heldCommand?: readonly [forward: number, lateral: number, yawRate: number],
    options: StandardRunOptions = {},
) {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, Op3Plugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnOp3(
                world,
                policy.scale,
                policy.forwardReward?.race
                    ? op3Task(policy.scale, policy.forwardReward).floor.halfExtent
                    : undefined,
            );
        },
    });
    const world = app.world;
    try {
        for (const system of StandardPhysicsPlugin.systems!) {
            if (system === StepPhysicsSystem) break;
            if (system === SyncPhysicsConstraintsSystem)
                for (const initializer of Op3Plugin.systems!) initializer.update?.(world);
            system.update?.(world);
        }
        const controller = controlStandardOp3(
            world,
            entities,
            policy,
            episodes,
            seed,
            { ...options, restore: true },
            firstEpisodeOnly,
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

export function spawnStandardOp3(world: StandardWorld, scale: number) {
    return spawnOp3(world, scale);
}

/** Advance to the next action (undefined) or to the scored post-step frame. */
export function* controlStandardOp3(
    world: StandardWorld,
    entities: number[],
    policy: RunnerPolicy,
    episodes: number,
    seed: number,
    options: ControllerOptions = {},
    firstEpisodeOnly = false,
    heldCommand?: readonly [number, number, number],
): Generator<Uint8Array | undefined, number[]> {
    const { scale } = policy;
    const p = op3Task(scale, policy.forwardReward),
        model = op3Model(scale),
        l = p.physics;
    const snapshot = options.restore ? world.snapshot() : undefined;
    const t = world.storage(GlobalTransform);
    const sample = () =>
        entities.map((e, i) => {
            const q: Q = [
                t.rotation.x.get(e),
                t.rotation.y.get(e),
                t.rotation.z.get(e),
                t.rotation.w.get(e),
            ];
            const origin: V = [
                t.translation.x.get(e),
                t.translation.y.get(e),
                t.translation.z.get(e),
            ];
            const center = i ? rotate(q, model[i - 1].center) : zero;
            const v: V = [
                t.linearVelocity.x.get(e),
                t.linearVelocity.y.get(e),
                t.linearVelocity.z.get(e),
            ];
            const spin = getAngularVelocity(world, e);
            const w: V = spin ? [spin.x, spin.y, spin.z] : zero;
            return { q, origin, center, v, w };
        });
    type Sample = ReturnType<typeof sample>;
    const axis = (s: Sample, j: number) => qmul(s[p.joints[j].a].q, p.joints[j].frame);
    const twists = (s: Sample) =>
        p.joints.map(({ b, frame }, j) =>
            twistAngle(qmul(conjugate(axis(s, j)), qmul(s[b].q, frame))),
        );
    const up = (s: Sample): V => {
        const [x, y, z] = rotate(s[1].q, [0, 0, 1]);
        return [x, -z, y];
    };
    const gyro = (s: Sample) => rotate(conjugate(s[1].q), s[1].w);
    const returns: number[] = [];
    for (let episode = 0; episode < episodes; ++episode) {
        let rng = hash(seed ^ hash(episode));
        const uniform = () => {
            rng = (rng + 0x9e3779b9) >>> 0;
            return (hash(rng) >>> 8) / 16777216;
        };
        const drawCommand = () => {
            const c = p.command.lower.map((lo, k) => lo + uniform() * (p.command.upper[k] - lo));
            const sampled = uniform() < p.command.zeroProbability ? zero : c;
            return heldCommand ?? sampled;
        };
        let command: readonly number[] = zero;
        let age = 0,
            steps = 0;
        let last: Float32Array = new Float32Array(OP3_ACTIONS),
            previous = last;
        let angles: number[] = [];
        const forward = policy.forwardReward;
        const courseHeading = options.heading ?? forward?.heading ?? 0;
        const courseAxis = forward && forwardAxis({ heading: courseHeading });
        let start: V = [0, 0, 0];
        const sideways = (s: Sample) =>
            courseAxis
                ? sidewaysProjection(
                      courseAxis,
                      s[1].origin[0] - start[0],
                      s[1].origin[2] - start[2],
                  )
                : 0;
        const observe = (s: Sample, history?: Float32Array) => {
            const course =
                forward && courseCommand(rotate(s[1].q, [1, 0, 0]), courseHeading, sideways(s));
            const values = [
                ...gyro(s),
                ...up(s),
                ...(course ?? command),
                ...angles.map((q, i) => q - p.joints[i].home),
                ...last,
            ];
            const obs = new Float32Array(OP3_OBSERVATIONS);
            obs.set(
                values.map((x, i) => {
                    const units = p.reward.commandUnits;
                    const unit = i < 3 ? units[2] : i >= 6 && i < 9 ? units[i - 6] : 1;
                    return (
                        clamp(x, p.observationClip * unit) + p.noise * unit * (2 * uniform() - 1)
                    );
                }),
            );
            if (history) obs.set(history.subarray(0, 2 * OP3_FRAME), OP3_FRAME);
            return {
                obs,
                invalid:
                    !!forward && (!values.every(Number.isFinite) || !obs.every(Number.isFinite)),
            };
        };
        const reset = () => {
            if (snapshot) world.restore(snapshot);
            if (forward || options.point || options.heading !== undefined) {
                const half =
                    (-courseHeading + (forward ? forwardYawNoise * (2 * uniform() - 1) : 0)) / 2;
                const yaw: Q = [0, Math.sin(half), 0, Math.cos(half)];
                const [x, z] = options.point ?? [0, 0];
                sample()
                    .slice(1)
                    .forEach(({ origin, q }, i) => {
                        setTransform(
                            world,
                            entities[i + 1],
                            add([x, 0, z], rotate(yaw, origin)),
                            qmul(yaw, q),
                        );
                    });
            }
            command = drawCommand();
            for (let k = 0; k < 3; ++k) uniform(); // unused perturbation draws
            age = steps = 0;
            last = previous = new Float32Array(OP3_ACTIONS);
            angles = p.joints.map((j) => j.home);
            const state = sample();
            start = state[1].origin;
            return { state, observation: observe(state).obs };
        };
        let { state, observation } = reset();
        let total = 0;
        let reportedReward = 0;
        let passive = false;
        const idle = new Float32Array(OP3_ACTIONS);
        for (let frame = 0; options.continuous || frame < p.episodeSteps; ++frame) {
            const action = passive ? idle : policy.actions(observation);
            const target = Float32Array.from(action, (a, i) =>
                clamp(
                    Math.fround(
                        Math.fround(p.joints[i].home) + Math.fround(Math.fround(p.actionScale) * a),
                    ),
                    p.controlBound,
                ),
            );
            const before = twists(state);
            const force = p.joints.map((j, i) => clamp(j.kp * (target[i] - before[i]), j.maxForce));
            if (!passive) applyOp3Targets(world, entities, target, scale);
            yield;
            const now = sample();
            angles = twists(now).map(
                (q, i) => angles[i] + Math.atan2(Math.sin(q - before[i]), Math.cos(q - before[i])),
            );
            const gravity = up(now),
                g = gyro(now);
            const root = now[1];
            const v = sub(root.v, cross(root.w, root.center));
            const local = rotate(conjugate(root.q), v);
            const { obs: final, invalid } = observe(now, observation);
            const fallen = forward
                ? invalid || !Number.isFinite(root.origin[1]) || root.origin[1] <= p.fall.height
                : gravity[2] < p.fall.up || root.origin[1] < p.fall.height;
            const ended =
                fallen ||
                angles.some((q) => Math.abs(q) > p.controlBound) ||
                outsideLateralBound(forward, sideways(now));
            const step = ++steps;
            const truncated = !ended && steps === p.episodeSteps;
            const sq = (x: number) => x * x;
            const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);
            let slip = 0,
                clearance = 0;
            for (const foot of p.feet) {
                const { q, origin, center, v, w } = now[foot.body];
                const point = (x: V) => add(origin, rotate(q, x));
                const velocity = add(v, cross(w, sub(rotate(q, foot.site), center)));
                const speed = Math.hypot(velocity[0], velocity[2]);
                const contact = foot.boxes.some((box) =>
                    Array.from({ length: 8 }, (_, i) =>
                        point(
                            box.center.map(
                                (x, k) => x + (i & (1 << k) ? 1 : -1) * box.halfExtents[k],
                            ) as V,
                        ),
                    ).some(
                        ([x, y, z]) =>
                            y <= 0 &&
                            y >= -p.floor.bottomDepth &&
                            Math.abs(x) <= p.floor.halfExtent &&
                            Math.abs(z) <= p.floor.halfExtent,
                    ),
                );
                if (contact) slip += sq(speed);
                clearance +=
                    sq(point(foot.site as V)[1] - p.reward.clearanceHeight) * Math.sqrt(speed);
            }
            const r = p.reward;
            const scored = forward?.race
                ? raceCommand(forward.race.target, rotate(root.q, [1, 0, 0]), courseHeading)
                : command;
            const raw = [
                Math.exp(-(sq(scored[0] - local[0]) + sq(scored[1] - local[1])) / r.linearSigma),
                Math.exp(-sq(scored[2] - g[2]) / r.angularSigma),
                sq(v[1]),
                sq(root.w[0]) + sq(root.w[2]),
                sq(gravity[0]) + sq(gravity[1]),
                Math.hypot(...force) + sum(force.map(Math.abs)),
                sum(
                    Array.from(
                        action,
                        (a, i) => sq(a - last[i]) + sq(a - 2 * last[i] + previous[i]),
                    ),
                ),
                Math.hypot(...scored.map((c, i) => c / r.commandUnits[i])) < r.commandThreshold
                    ? sum(Array.from(action, sq))
                    : 0,
                Number(ended && age < r.terminationSteps),
                slip,
                clearance,
                sum(
                    p.joints.map(({ a, b }, i) =>
                        Math.abs(
                            force[i] *
                                dot(sub(now[b].w, now[a].w), rotate(axis(now, i), [0, 0, 1])),
                        ),
                    ),
                ),
            ];
            const scaled = Object.values(r.weights).map(
                (weight, i) =>
                    weight *
                    raw[i] *
                    (i === 0
                        ? raceTracking(forward?.race, rotate(root.q, [1, 0, 0]), courseHeading)
                        : 1),
            );
            const reward = Math.fround(
                courseAxis && !forward?.race
                    ? forwardReward(forwardProjection(courseAxis, v[0], v[2]), !fallen, action)
                    : Math.max(0, Math.min(r.cap, sum(scaled) * r.dt)),
            );
            const scoredCommand = command;
            if (
                courseAxis &&
                !options.continuous &&
                (ended || truncated) &&
                options.courseEpisode
            ) {
                options.courseEpisode(
                    forwardProjection(
                        courseAxis,
                        root.origin[0] - start[0],
                        root.origin[2] - start[2],
                    ),
                    total + reward - reportedReward,
                );
                reportedReward = total + reward;
            }
            if (!options.continuous && !firstEpisodeOnly && (ended || truncated))
                ({ state, observation } = reset());
            else {
                state = now;
                observation = final;
                previous = last;
                last = action;
                if (++age >= p.command.holdSteps) {
                    command = drawCommand();
                    age = 0;
                }
            }
            const result = now.length * l.stride + action.length;
            const out = new Float32Array(result + R.stride);
            now.forEach(({ q, origin, center, v, w }, i) => {
                out.set(add(origin, center), i * l.stride + l.position);
                out.set(q, i * l.stride + l.rotation);
                out.set(v, i * l.stride + l.linearVelocity);
                out.set(w, i * l.stride + l.angularVelocity);
            });
            out.set(action, now.length * l.stride);
            out.set(observation, result + R.observation);
            out.set(final, result + R.finalObservation);
            out[result + R.reward] = reward;
            new Uint32Array(out.buffer).set(
                [Number(ended), Number(truncated), step],
                result + R.terminated,
            );
            out.set(scaled, result + R.scaledTerms);
            out.set(raw, result + R.rawTerms);
            out.set(forward ? final.subarray(6, 9) : scoredCommand, result + R.command);
            if (!passive && options.continuous && options.passiveOnTermination && ended) {
                releaseOp3Armature(world, entities, scale);
                passive = true;
            }
            yield new Uint8Array(out.buffer);
            total += reward;
            if (!options.continuous && firstEpisodeOnly && (ended || truncated)) break;
        }
        returns.push(total / p.episodeSteps);
    }
    return returns;
}
