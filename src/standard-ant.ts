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
import { AntPlugin, applyAntActions, spawnAnt } from "@dylanebert/shallot-gpu-physics";
import {
    antModel,
    BODY_LAYOUT as B,
    conjugate,
    qmul,
    rotate,
    UP,
} from "@dylanebert/shallot-gpu-physics/rows";
import { antTask, ANT_RESULT_LAYOUT as R } from "./ant-task";
import type { CPUPolicy } from "./cpu-policy";
import type { ControllerOptions, StandardWorld } from "./standard-controller";

type V = [number, number, number];
type Q = [number, number, number, number];
const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const cross = ([x, y, z]: V, [a, b, c]: V): V => [y * c - z * b, z * a - x * c, x * b - y * a];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vec = ([x, y, z]: V) => ({ x, y, z });
const zero: V = [0, 0, 0];
const axisAngle = ([x, y, z]: V, angle: number): Q => {
    const s = Math.sin(angle / 2);
    return [x * s, y * s, z * s, Math.cos(angle / 2)];
};
function hash(x: number) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
}

/** Seeded standard-physics rollout, recording the scored pose before reset. */
export async function runStandardAnt(
    policy: CPUPolicy,
    episodes: number,
    seed: number,
    record: (frame: Uint8Array) => void,
    deployment = false,
) {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, AntPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnStandardAnt(world, policy.scale);
        },
    });
    const world = app.world;
    try {
        for (const system of StandardPhysicsPlugin.systems!) {
            if (system === StepPhysicsSystem) break;
            if (system === SyncPhysicsConstraintsSystem)
                for (const init of AntPlugin.systems!) init.update?.(world);
            system.update?.(world);
        }
        const controller = controlStandardAnt(
            world,
            entities,
            policy,
            episodes,
            seed,
            { restore: true },
            deployment,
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

export function spawnStandardAnt(world: StandardWorld, scale: number) {
    return spawnAnt(world, scale);
}

/** Advance to the next action (undefined) or to the scored post-step frame. */
export function* controlStandardAnt(
    world: StandardWorld,
    entities: number[],
    policy: CPUPolicy,
    episodes: number,
    seed: number,
    options: ControllerOptions = {},
    deployment = false,
): Generator<Uint8Array | undefined, number[]> {
    const p = antTask(policy.scale),
        model = antModel(policy.scale);
    const snapshot = options.restore ? world.snapshot() : undefined;
    const t = world.storage(GlobalTransform);
    const sample = () =>
        entities.map((e) => {
            const origin: V = [
                t.translation.x.get(e),
                t.translation.y.get(e),
                t.translation.z.get(e),
            ];
            const q: Q = [
                t.rotation.x.get(e),
                t.rotation.y.get(e),
                t.rotation.z.get(e),
                t.rotation.w.get(e),
            ];
            const v: V = [
                t.linearVelocity.x.get(e),
                t.linearVelocity.y.get(e),
                t.linearVelocity.z.get(e),
            ];
            const spin = getAngularVelocity(world, e);
            const w: V = spin ? [spin.x, spin.y, spin.z] : zero;
            return { origin, q, v, w };
        });
    const observe = (state: ReturnType<typeof sample>) => {
        const root = state[1];
        const invUp = conjugate(UP);
        const [x, y, z, w] = qmul(invUp, root.q);
        const pos = [root.origin[1], w, x, y, z];
        const vel = [...rotate(invUp, root.v), ...rotate(conjugate(root.q), root.w)];
        for (const { a, b, axis } of model.joints) {
            const parent = state[a],
                child = state[b];
            const [x, y, z, w] = qmul(conjugate(parent.q), child.q);
            pos.push(2 * Math.atan2((w < 0 ? -1 : 1) * dot([x, y, z], axis), Math.abs(w)));
            const dir = rotate(parent.q, axis);
            vel.push(dot(child.w, dir) - dot(parent.w, dir));
        }
        return Float32Array.from([...pos, ...vel]);
    };
    let rng = hash(seed);
    const uniform = () => (hash((rng = (rng + 0x9e3779b9) >>> 0)) + 0.5) / 2 ** 32;
    const noise = (s: number) => (2 * uniform() - 1) * s;
    const normal = (s: number) =>
        s * Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
    const reset = () => {
        if (snapshot) world.restore(snapshot);
        const x = noise(p.positionNoise);
        const y = noise(p.positionNoise);
        const z = noise(p.positionNoise);
        const [tx, tz] = options.point ?? [x, z];
        const origin = [zero, add(model.bodies[0].position, [tx, y, tz])];
        const jitter: Q = [
            noise(p.angleNoise),
            noise(p.angleNoise),
            noise(p.angleNoise),
            1 + noise(p.angleNoise),
        ];
        const norm = Math.hypot(...jitter);
        let root = qmul(UP, jitter.map((x) => x / norm) as Q);
        if (options.heading !== undefined) {
            const [forwardX, , forwardZ] = rotate(root, [1, 0, 0]);
            const half = (Math.atan2(forwardZ, forwardX) - options.heading) / 2;
            root = qmul([0, Math.sin(half), 0, Math.cos(half)], root);
        }
        const q = [[0, 0, 0, 1] as Q, root];
        const v: V[] = [
            zero,
            [normal(p.linearNoise), normal(p.linearNoise), normal(p.linearNoise)],
        ];
        const w = [
            zero,
            rotate(q[1], [normal(p.angularNoise), normal(p.angularNoise), normal(p.angularNoise)]),
        ];
        for (const { a, b, axis, anchorA } of model.joints) {
            const [x0, y0, z0, w0] = qmul(
                conjugate(model.bodies[a - 1].rotation),
                model.bodies[b - 1].rotation,
            );
            const home = 2 * Math.atan2(dot([x0, y0, z0], axis), w0);
            q[b] = qmul(q[a], axisAngle(axis, home + noise(p.angleNoise)));
            const offset = rotate(q[a], anchorA);
            origin[b] = add(origin[a], offset);
            v[b] = add(v[a], cross(w[a], offset));
            const rate = normal(p.angularNoise);
            const [x, y, z] = rotate(q[a], axis);
            w[b] = add(w[a], [x * rate, y * rate, z * rate]);
        }
        for (let b = 1; b < entities.length; b++) {
            const entity = entities[b];
            setTransform(world, entity, origin[b], q[b]);
            setLinearVelocity(
                world,
                entity,
                vec(add(v[b], cross(w[b], rotate(q[b], model.bodies[b - 1].center)))),
            );
            setAngularVelocity(world, entity, vec(w[b]));
        }
        return sample();
    };
    const returns: number[] = [];
    for (let episode = 0; episode < episodes; episode++) {
        if (deployment) rng = hash(seed ^ hash(episode));
        let state = reset();
        let steps = 0,
            total = 0;
        let passive = false;
        const idle = new Float32Array(policy.shape.actions);
        while (options.continuous || steps < p.episodeSteps) {
            const action = passive ? idle : policy.actions(observe(state));
            if (!passive) applyAntActions(world, entities, action, policy.scale);
            yield;
            const now = sample();
            const [x, y] = now[1].origin;
            const forward = (x - state[1].origin[0]) * p.forwardPerDisplacement;
            const control = -p.controlWeight * action.reduce((sum, a) => sum + a * a, 0);
            const reward = forward + p.surviveReward + control + p.contactReward;
            const ended = y < p.minHeight || y > p.maxHeight;
            passive ||= Boolean(options.continuous && options.passiveOnTermination && ended);
            const truncated = ++steps === p.episodeSteps && !ended;
            const result = entities.length * B.stride + p.actions;
            const out = new Float32Array(result + R.stride);
            now.forEach(({ origin, q, v, w }, i) => {
                const center = i ? rotate(q, model.bodies[i - 1].center) : zero;
                out.set(add(origin, center), i * B.stride + B.position);
                out.set(q, i * B.stride + B.rotation);
                out.set(v, i * B.stride + B.linearVelocity);
                out.set(w, i * B.stride + B.angularVelocity);
            });
            out.set(action, entities.length * B.stride);
            const observation = observe(now);
            out.set(observation, result + R.observation);
            out.set(observation, result + R.finalObservation);
            out[result + R.reward] = reward;
            new Uint32Array(out.buffer).set(
                [Number(ended), Number(truncated), steps],
                result + R.terminated,
            );
            out.set([forward, p.surviveReward, control, p.contactReward, x], result + R.forward);
            yield new Uint8Array(out.buffer);
            state = now;
            total += reward;
            if (!options.continuous && ended) break;
        }
        returns.push(total / (deployment ? p.episodeSteps : steps));
    }
    return returns;
}
