import {
    applyForceToCenter,
    createApp,
    GlobalTransform,
    StandardPhysicsPlugin,
    StepPhysicsSystem,
    setAngularVelocity,
    setLinearVelocity,
    setTransform,
    Transform,
} from "@dylanebert/shallot";
import { getAngularVelocity, PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import { BODY_LAYOUT, spawnCartpole } from "@dylanebert/shallot-gpu-physics";
import type { CPUPolicy } from "./cpu-policy";
import { gaussianTolerance } from "./math";

export type InitialState = readonly [number, number, number, number];
/** Task reset draws, in the same order as CartpoleBalance world zero. */
export function initialState(seed: number): InitialState {
    const hash = (input: number) => {
        let x = input >>> 0;
        x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
        x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
        return (x ^ (x >>> 16)) >>> 0;
    };
    let state = hash(seed ^ hash(1));
    const f = Math.fround;
    const u = () => {
        state = (state + 0x9e3779b9) >>> 0;
        return f(f((hash(state) >>> 9) + 0.5) / 8388608);
    };
    const x = f(f(f(0.2) * u()) - f(0.1));
    const angle = f(f(f(0.068) * u()) - f(0.034));
    const radius = f(f(0.01) * f(Math.sqrt(f(-2 * f(Math.log(u()))))));
    const phase = f(f(2 * Math.PI) * u());
    return [x, angle, f(radius * f(Math.cos(phase))), f(radius * f(Math.sin(phase)))];
}

export async function createStandardCartpole() {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnCartpole(world);
        },
    });
    const world = app.world;
    for (const system of StandardPhysicsPlugin.systems!) {
        if (system === StepPhysicsSystem) break;
        system.update?.(world);
    }
    const snapshot = world.snapshot();
    const observation = () => {
        const t = world.storage(Transform),
            r = t.rotation,
            e = entities[2];
        const qx = r.x.get(e),
            qy = r.y.get(e),
            qz = r.z.get(e),
            qw = r.w.get(e);
        return Float32Array.of(
            t.translation.x.get(entities[1]),
            1 - 2 * (qx * qx + qz * qz),
            2 * (qx * qy - qz * qw),
            world.storage(GlobalTransform).linearVelocity.x.get(entities[1]),
            getAngularVelocity(world, e)!.z - getAngularVelocity(world, entities[1])!.z,
        );
    };
    return {
        app,
        entities,
        observation,
        reset([x, angle, velocity, omega]: InitialState) {
            world.restore(snapshot);
            setTransform(world, entities[1], [x, 1, 0], [0, 0, 0, 1]);
            setTransform(
                world,
                entities[2],
                [x - 0.5 * Math.sin(angle), 1 + 0.5 * Math.cos(angle), 0],
                [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
            );
            setLinearVelocity(world, entities[1], { x: velocity, y: 0, z: 0 });
            setLinearVelocity(world, entities[2], {
                x: velocity - 0.5 * Math.cos(angle) * omega,
                y: -0.5 * Math.sin(angle) * omega,
                z: 0,
            });
            setAngularVelocity(world, entities[2], { x: 0, y: 0, z: omega });
        },
        step(action: number) {
            applyForceToCenter(world, entities[1], {
                x: 10 * Math.max(-1, Math.min(1, action)),
                y: 0,
                z: 0,
            });
            world.tick();
            const o = observation();
            return (
                ((o[1] + 1) / 2) *
                ((1 + gaussianTolerance(o[0] / 2)) / 2) *
                ((4 + Math.max(0, 1 - action * action)) / 5) *
                ((1 + gaussianTolerance(o[4] / 5)) / 2)
            );
        },
        frame(action: number, reward: number, step: number) {
            const floats = new Float32Array(3 * BODY_LAYOUT.stride + 1 + 15);
            const t = world.storage(Transform);
            entities.forEach((e, b) => {
                const base = b * BODY_LAYOUT.stride;
                floats.set(
                    [t.translation.x.get(e), t.translation.y.get(e), t.translation.z.get(e)],
                    base + BODY_LAYOUT.position,
                );
                floats.set(
                    [
                        t.rotation.x.get(e),
                        t.rotation.y.get(e),
                        t.rotation.z.get(e),
                        t.rotation.w.get(e),
                    ],
                    base + BODY_LAYOUT.rotation,
                );
            });
            const base = 3 * BODY_LAYOUT.stride;
            floats[base] = action;
            floats.set(observation(), base + 1);
            floats[base + 11] = reward;
            const ints = new Uint32Array(floats.buffer);
            ints[base + 13] = Number(step === 600);
            ints[base + 14] = step;
            return new Uint8Array(floats.buffer);
        },
    };
}

export async function runStandard(
    policy: CPUPolicy,
    episodes: number,
    seed: number,
    record?: (frame: Uint8Array) => void,
) {
    const scene = await createStandardCartpole();
    const returns: number[] = [];
    try {
        for (let episode = 0; episode < episodes; episode++) {
            scene.reset(initialState((seed + episode) >>> 0));
            let total = 0;
            for (let step = 1; step <= 600; step++) {
                const action = policy.action(scene.observation());
                const reward = scene.step(action);
                total += reward;
                record?.(scene.frame(action, reward, step));
            }
            returns.push(total / 600);
        }
        return returns;
    } finally {
        scene.app.dispose();
    }
}
