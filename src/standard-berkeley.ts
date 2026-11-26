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
    applyBerkeleyHumanoidTargets,
    BerkeleyHumanoidPlugin,
    releaseBerkeleyHumanoidArmature,
    spawnBerkeleyHumanoid,
} from "@dylanebert/shallot-gpu-physics";
import {
    axisAngle,
    berkeleyModel,
    conjugate,
    qmul,
    rotate,
    twistAngle,
} from "@dylanebert/shallot-gpu-physics/rows";
import { berkeleyTask, BERKELEY_RESULT as R } from "./berkeley-task";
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
import type { ControllerOptions, StandardRunOptions, StandardWorld } from "./standard-controller";

type V = [number, number, number];
type Q = [number, number, number, number];
const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = ([x, y, z]: V, [a, b, c]: V): V => [y * c - z * b, z * a - x * c, x * b - y * a];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vec = ([x, y, z]: V) => ({ x, y, z });
const zup = ([x, y, z]: V): V => [x, -z, y];
const sq = (x: number) => x * x;
const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
function hash(x: number) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
}

/** Seeded actor playback on the public Box3D scene. */
export async function runStandardBerkeley(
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
        plugins: [StandardPhysicsPlugin, BerkeleyHumanoidPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnBerkeleyHumanoid(
                world,
                berkeleyTask(policy.forwardReward).floor.halfExtent,
            );
        },
    });
    const world = app.world;
    try {
        for (const system of StandardPhysicsPlugin.systems!) {
            if (system === StepPhysicsSystem) break;
            if (system === SyncPhysicsConstraintsSystem)
                for (const initializer of BerkeleyHumanoidPlugin.systems!)
                    initializer.update?.(world);
            system.update?.(world);
        }
        const controller = controlStandardBerkeley(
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

export function spawnStandardBerkeley(world: StandardWorld) {
    return spawnBerkeleyHumanoid(world);
}

/** Advance to the next action (undefined) or to the scored post-step frame. */
export function* controlStandardBerkeley(
    world: StandardWorld,
    entities: number[],
    policy: RunnerPolicy,
    episodes: number,
    seed: number,
    options: ControllerOptions = {},
    firstEpisodeOnly = false,
    heldCommand?: readonly [number, number, number],
): Generator<Uint8Array | undefined, number[]> {
    const p = berkeleyTask(policy.forwardReward);
    const l = p.physics;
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
            const center = i ? rotate(q, p.centers[i - 1]) : ([0, 0, 0] as V);
            const v: V = [
                t.linearVelocity.x.get(e),
                t.linearVelocity.y.get(e),
                t.linearVelocity.z.get(e),
            ];
            const spin = getAngularVelocity(world, e);
            const w: V = spin ? [spin.x, spin.y, spin.z] : [0, 0, 0];
            return { q, origin, center, v, w };
        });
    type Sample = ReturnType<typeof sample>;
    const sensors = (s: Sample) => {
        const root = s[1];
        const inverse = conjugate(root.q);
        const imu = sub(root.v, cross(root.w, root.center));
        const angles = p.joints.map(
            (j) =>
                j.midpoint +
                twistAngle(
                    qmul(conjugate(qmul(s[j.parent].q, j.frameA)), qmul(s[j.child].q, j.frameB)),
                ),
        );
        const rates = p.joints.map((j) =>
            dot(sub(s[j.child].w, s[j.parent].w), rotate(qmul(s[j.parent].q, j.frameA), [0, 0, 1])),
        );
        const feet = p.foot.bodies.map((i) => {
            const { q, origin, v, w, center } = s[i];
            const contact = Array.from({ length: 8 }, (_, k) =>
                add(
                    origin,
                    rotate(q, p.foot.halfExtents.map((x, a) => (k & (1 << a) ? x : -x)) as V),
                ),
            ).some(
                ([x, y, z]) =>
                    y <= p.floor.top &&
                    y >= p.floor.bottom &&
                    Math.abs(x) <= p.floor.halfExtent &&
                    Math.abs(z) <= p.floor.halfExtent,
            );
            return { origin, height: origin[1], velocity: zup(sub(v, cross(w, center))), contact };
        });
        return {
            imu,
            local: rotate(inverse, imu),
            gyro: rotate(inverse, root.w),
            gravity: rotate(inverse, [0, -1, 0]),
            spin: zup(root.w),
            height: root.origin[1],
            origin: root.origin,
            facing: rotate(root.q, [1, 0, 0]),
            originVelocity: sub(root.v, cross(root.w, root.center)),
            angles,
            rates,
            feet,
        };
    };
    const returns: number[] = [];
    const n = p.joints.length;
    for (let episode = 0; episode < episodes; episode++) {
        let rng = hash(seed ^ hash(episode));
        const uniform = (lo: number, hi: number) => {
            rng = (rng + 0x9e3779b9) >>> 0;
            return lo + ((hi - lo) * (hash(rng) >>> 8)) / 16777216;
        };
        const draw = () => {
            const c = p.command.range.map((x) => uniform(-x, x));
            const sampled = uniform(0, 1) < p.command.zeroProbability ? [0, 0, 0] : c;
            return heldCommand ?? sampled;
        };
        let cmd: readonly number[] = [0, 0, 0],
            age = 0,
            step = 0,
            total = 0,
            reportedReward = 0;
        let frequency = 0,
            pushInterval = 0,
            pushStep = 0;
        const phase: number[] = [...p.gait.initialPhase];
        let last: Float32Array = new Float32Array(n),
            air = [0, 0],
            peak = [0, 0],
            contact = [false, false];
        const forward = policy.forwardReward;
        const courseHeading = options.heading ?? forward?.heading ?? 0;
        const axis = forward && forwardAxis({ heading: courseHeading });
        let start: V = [0, 0, 0];
        const sideways = (s: ReturnType<typeof sensors>) =>
            axis ? sidewaysProjection(axis, s.origin[0] - start[0], s.origin[2] - start[2]) : 0;
        const observe = (s: ReturnType<typeof sensors>, accel: V, force: number[]) => {
            const noisy = (xs: readonly number[], range: number) =>
                xs.map((x) => x + uniform(-range, range));
            const error = s.angles.map((x, i) => x - p.joints[i].home);
            const obs = Float32Array.from([
                ...noisy(s.local, p.noise.linear),
                ...noisy(s.gyro, p.noise.gyro),
                ...noisy(s.gravity, p.noise.gravity),
                ...(forward ? courseCommand(s.facing, courseHeading, sideways(s)) : cmd),
                ...error.map((x, i) => x + uniform(-p.noise.angle[i % 6], p.noise.angle[i % 6])),
                ...noisy(s.rates, p.noise.rate),
                ...last,
                ...phase.map(Math.cos),
                ...phase.map(Math.sin),
            ]);
            const value = Float32Array.from([
                ...obs,
                ...s.gyro,
                ...accel,
                ...s.gravity,
                ...s.local,
                ...s.spin,
                ...error,
                ...s.rates,
                s.height,
                ...force,
                ...s.feet.map((f) => Number(f.contact)),
                ...s.feet.flatMap((f) => f.velocity),
                ...air,
            ]);
            return { obs, value };
        };
        const reset = (initial = false) => {
            if (snapshot) world.restore(snapshot);
            const { translation, halfYaw, poseScale, velocity } = p.reset;
            const x = uniform(-translation, translation);
            const z = uniform(-translation, translation);
            const [tx, tz] = options.point ?? [x, z];
            const origin = add(p.root, [tx, 0, tz]);
            const yaw = forward
                ? uniform(-forwardYawNoise, forwardYawNoise) - courseHeading
                : 2 * uniform(-halfYaw, halfYaw);
            const root = qmul(
                p.rootRotation,
                axisAngle(
                    [0, 0, 1],
                    forward || options.heading === undefined ? yaw : -options.heading,
                ),
            );
            const model = berkeleyModel(
                p.joints.map((j) => j.home * uniform(poseScale[0], poseScale[1])),
                root,
                origin,
            );
            const drawVelocity = (): V => [
                uniform(-velocity, velocity),
                uniform(-velocity, velocity),
                uniform(-velocity, velocity),
            ];
            const [vx, vy, vz] = drawVelocity();
            const v: V = [vx, vz, -vy];
            const spin = rotate(root, drawVelocity());
            if (initial) {
                frequency = uniform(p.gait.frequency[0], p.gait.frequency[1]);
                cmd = draw();
                pushInterval = Math.round(
                    uniform(p.pushes.interval[0], p.pushes.interval[1]) / p.dt,
                );
            }
            model.forEach((body, i) => {
                const entity = entities[i + 1];
                const arm = sub(add(body.position, rotate(body.rotation, body.center)), origin);
                setTransform(world, entity, body.position, body.rotation);
                setLinearVelocity(world, entity, vec(add(v, cross(spin, arm))));
                setAngularVelocity(world, entity, vec(spin));
            });
            last = new Float32Array(n);
            air = [0, 0];
            peak = [0, 0];
            contact = [false, false];
            step = 0;
            const state = sample();
            const s = sensors(state);
            start = s.origin;
            const accel = rotate(conjugate(state[1].q), [0, l.gravity, 0]);
            return { s, ...observe(s, accel, Array(n).fill(0)) };
        };
        let live = reset(true);
        let passive = false;
        const idle = new Float32Array(n);
        for (let frame = 0; options.continuous || frame < p.episodeSteps; frame++) {
            const action = passive ? idle : policy.actions(live.obs);
            const angle = uniform(0, 2 * Math.PI);
            const magnitude = uniform(p.pushes.magnitude[0], p.pushes.magnitude[1]);
            if (!passive && ++pushStep === pushInterval) {
                pushStep = 0;
                if (!options.disablePerturbations) {
                    const push: V = [magnitude * Math.cos(angle), 0, -magnitude * Math.sin(angle)];
                    for (const entity of entities.slice(1)) {
                        const velocity: V = [
                            t.linearVelocity.x.get(entity),
                            t.linearVelocity.y.get(entity),
                            t.linearVelocity.z.get(entity),
                        ];
                        setLinearVelocity(world, entity, vec(add(velocity, push)));
                    }
                }
            }
            const target = Float32Array.from(
                action,
                (a, i) => p.joints[i].home + p.actionScale * a,
            );
            const force = p.joints.map((j, i) =>
                clamp(
                    j.kp * (clamp(target[i], j.range[0], j.range[1]) - live.s.angles[i]),
                    -j.maxForce,
                    j.maxForce,
                ),
            );
            if (!passive) applyBerkeleyHumanoidTargets(world, entities, target);
            yield;
            const state = sample();
            const s = sensors(state);
            const accel = rotate(
                conjugate(state[1].q),
                add([0, l.gravity, 0], sub(s.imu, live.s.imu).map((x) => x / p.dt) as V),
            );
            const r = p.reward;
            const scored = forward?.race
                ? raceCommand(forward.race.target, s.facing, courseHeading)
                : cmd;
            const norm = Math.hypot(...scored);
            let slip = 0,
                clearance = 0,
                height = 0,
                airtime = 0,
                phaseError = 0;
            s.feet.forEach((f, k) => {
                const first = air[k] > 0 && (f.contact || contact[k]);
                air[k] += p.dt;
                peak[k] = Math.max(peak[k], f.height);
                slip += f.contact ? Math.hypot(s.imu[0], s.imu[2]) : 0;
                clearance +=
                    Math.abs(f.height - r.swingHeight) *
                    Math.sqrt(Math.hypot(f.velocity[0], f.velocity[1]));
                height += first ? sq(peak[k] / r.swingHeight - 1) : 0;
                airtime +=
                    first && norm > r.commandThreshold
                        ? Math.min(air[k] - r.airTime[0], r.airTime[1] - air[k])
                        : 0;
                const x = (phase[k] + Math.PI) / (2 * Math.PI);
                const t = x <= 0.5 ? 2 * x : 2 * x - 1;
                const curve = t * t * (3 - 2 * t);
                phaseError += sq(f.height - r.swingHeight * (x <= 0.5 ? curve : 1 - curve));
            });
            const final = observe(s, accel, force);
            const fallen =
                (forward
                    ? s.height <= forwardMinimumHeight(p.root[1]) ||
                      !final.value.every(Number.isFinite) ||
                      s.feet.some((foot) => !foot.origin.every(Number.isFinite))
                    : s.gravity[2] > 0) ||
                ![s.height, ...s.angles, ...s.rates, ...s.spin, ...s.imu, ...s.gravity].every(
                    Number.isFinite,
                );
            const ended = fallen || outsideLateralBound(forward, sideways(s));
            const frameStep = ++step;
            const truncated = !ended && step === p.episodeSteps;
            const e = s.angles.map((x, i) => x - p.joints[i].home);
            const raw = [
                Math.exp(
                    -(sq(scored[0] - s.local[0]) + sq(scored[1] - s.local[1])) / r.trackingSigma,
                ),
                Math.exp(-sq(scored[2] - s.gyro[2]) / r.trackingSigma),
                sq(s.imu[1]),
                sq(s.spin[0]) + sq(s.spin[1]),
                sq(s.gravity[0]) + sq(s.gravity[1]),
                sq(s.height - r.heightTarget),
                sum(force.map(Math.abs)),
                sum(Array.from(action, (a, i) => sq(a - last[i]))),
                sum(force.map((f, i) => Math.abs(f * s.rates[i]))),
                slip,
                clearance,
                height,
                airtime,
                Math.exp(-phaseError / r.phaseSigma),
                1,
                Number(ended),
                norm < r.commandThreshold ? sum(e.map(Math.abs)) : 0,
                Math.abs(scored[1]) > r.commandThreshold
                    ? sum(e.map((x, i) => (p.joints[i].hipDeviation ? Math.abs(x) : 0)))
                    : 0,
                sum(e.map((x, i) => (p.joints[i].kneeDeviation ? Math.abs(x) : 0))),
                sum(
                    s.angles.map((x, i) => {
                        const j = p.joints[i];
                        return Math.max(
                            0,
                            Math.abs(x - j.midpoint) -
                                (j.range[1] - j.range[0]) * 0.5 * r.softLimitFactor,
                        );
                    }),
                ),
                sum(e.map((x, i) => sq(x) * p.joints[i].poseWeight)),
            ];
            const scaled = Object.values(r.weights).map((w, i) =>
                w === 0
                    ? 0
                    : w *
                      raw[i] *
                      r.dt *
                      (i === 0 && forward?.race ? forward.race.target / forward.race.start : 1),
            );
            const reward = Math.fround(
                axis && !forward?.race
                    ? forwardReward(
                          forwardProjection(axis, s.originVelocity[0], s.originVelocity[2]),
                          !fallen,
                          action,
                      )
                    : clamp(sum(scaled), 0, r.cap),
            );
            if (axis && !options.continuous && (ended || truncated) && options.courseEpisode) {
                options.courseEpisode(
                    forwardProjection(axis, s.origin[0] - start[0], s.origin[2] - start[2]),
                    frameStep * p.dt,
                    total + reward - reportedReward,
                );
                reportedReward = total + reward;
            }
            if (++age >= Math.round(p.command.holdSeconds / p.dt)) {
                cmd = draw();
                age = 0;
            }
            if (ended) age = 0;
            for (let i = 0; i < 2; i++)
                phase[i] =
                    ((phase[i] + 2 * Math.PI * frequency * p.dt + Math.PI) % (2 * Math.PI)) -
                    Math.PI;
            if (!options.continuous && !firstEpisodeOnly && (ended || truncated)) live = reset();
            else {
                live = { s, ...final };
                last = action;
                contact = s.feet.map((f) => f.contact);
                contact.forEach((on, i) => {
                    if (on) air[i] = peak[i] = 0;
                });
            }
            const at = state.length * l.stride + n;
            const out = new Float32Array(at + R.stride);
            state.forEach(({ q, origin, center, v, w }, i) => {
                out.set(add(origin, center), i * l.stride + l.position);
                out.set(q, i * l.stride + l.rotation);
                out.set(v, i * l.stride + l.linearVelocity);
                out.set(w, i * l.stride + l.angularVelocity);
            });
            out.set(action, at - n);
            out.set(live.obs, at + R.observation);
            out.set(final.obs, at + R.finalObservation);
            out.set(live.value, at + R.valueObservation);
            out.set(final.value, at + R.finalValueObservation);
            out[at + R.reward] = reward;
            new Uint32Array(out.buffer).set(
                [Number(ended), Number(truncated), frameStep],
                at + R.terminated,
            );
            out.set(scaled, at + R.scaledTerms);
            out.set(raw, at + R.rawTerms);
            if (!passive && options.continuous && options.passiveOnTermination && ended) {
                releaseBerkeleyHumanoidArmature(world, entities);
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
