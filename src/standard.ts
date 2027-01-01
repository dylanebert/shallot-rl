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
import { BODY_LAYOUT, cartpole, spawnCartpole } from "@dylanebert/shallot-gpu-physics";
import { CARTPOLE_RANDOM, CARTPOLE_RESULT_LAYOUT, CARTPOLE_TASK } from "./cartpole-task";
import type { CPUPolicy } from "./cpu-policy";
import { gaussianTolerance } from "./math";

const { reset, action: actionSpec, observation: obs, reward: terms, episodeLength } = CARTPOLE_TASK;
const result = CARTPOLE_RESULT_LAYOUT;

export type InitialState = readonly [number, number, number, number];
/** Task reset draws, in the same order as CartpoleBalance world zero. */
export function initialState(seed: number): InitialState {
    const hash = (input: number) => {
        let x = input >>> 0;
        x = Math.imul(x ^ (x >>> 16), CARTPOLE_RANDOM.hashA);
        x = Math.imul(x ^ (x >>> 15), CARTPOLE_RANDOM.hashB);
        return (x ^ (x >>> 16)) >>> 0;
    };
    let state = hash(seed ^ hash(1));
    const f = Math.fround;
    const u = () => {
        state = (state + CARTPOLE_RANDOM.increment) >>> 0;
        return f(
            f((hash(state) >>> CARTPOLE_RANDOM.uniformShift) + 0.5) / CARTPOLE_RANDOM.uniformScale,
        );
    };
    const x = f(f(f(2 * reset.positionRange) * u()) - f(reset.positionRange));
    const angle = f(f(f(2 * reset.angleRange) * u()) - f(reset.angleRange));
    const radius = f(f(reset.velocityStddev) * f(Math.sqrt(f(-2 * f(Math.log(u()))))));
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
    // The public scene supplies the home height and hinge-to-pole center distance.
    const home = world.storage(Transform).translation;
    const cartY = home.y.get(entities[1]);
    const cartZ = home.z.get(entities[1]);
    const poleOffset = (home.y.get(entities[2]) - cartY) / Math.cos(cartpole.angle);
    const observation = () => {
        const t = world.storage(Transform),
            r = t.rotation,
            e = entities[2];
        const qx = r.x.get(e),
            qy = r.y.get(e),
            qz = r.z.get(e),
            qw = r.w.get(e);
        const row = new Float32Array(obs.size);
        row[obs.position] = t.translation.x.get(entities[1]);
        row[obs.cosine] = 1 - 2 * (qx * qx + qz * qz);
        row[obs.sine] = 2 * (qx * qy - qz * qw);
        row[obs.velocity] = world.storage(GlobalTransform).linearVelocity.x.get(entities[1]);
        row[obs.hingeVelocity] =
            getAngularVelocity(world, e)!.z - getAngularVelocity(world, entities[1])!.z;
        return row;
    };
    return {
        app,
        entities,
        observation,
        reset([x, angle, velocity, omega]: InitialState) {
            world.restore(snapshot);
            setTransform(world, entities[1], [x, cartY, cartZ], [0, 0, 0, 1]);
            setTransform(
                world,
                entities[2],
                [x - poleOffset * Math.sin(angle), cartY + poleOffset * Math.cos(angle), cartZ],
                [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
            );
            setLinearVelocity(world, entities[1], { x: velocity, y: 0, z: 0 });
            setLinearVelocity(world, entities[2], {
                x: velocity - poleOffset * Math.cos(angle) * omega,
                y: -poleOffset * Math.sin(angle) * omega,
                z: 0,
            });
            setAngularVelocity(world, entities[2], { x: 0, y: 0, z: omega });
        },
        step(action: number) {
            applyForceToCenter(world, entities[1], {
                x:
                    actionSpec.forceScale *
                    Math.max(actionSpec.low, Math.min(actionSpec.high, action)),
                y: 0,
                z: 0,
            });
            world.tick();
            const o = observation();
            return (
                ((o[obs.cosine] + 1) / 2) *
                ((1 + gaussianTolerance(o[obs.position] / terms.positionMargin)) / 2) *
                ((terms.controlBaseline + Math.max(0, 1 - action * action)) /
                    (terms.controlBaseline + 1)) *
                ((1 + gaussianTolerance(o[obs.hingeVelocity] / terms.velocityMargin)) / 2)
            );
        },
        frame(action: number, reward: number, step: number) {
            const floats = new Float32Array(
                3 * BODY_LAYOUT.stride + actionSpec.size + result.stride,
            );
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
            const o = observation();
            floats.set(o, base + actionSpec.size + result.observation);
            floats.set(o, base + actionSpec.size + result.finalObservation);
            floats[base + actionSpec.size + result.reward] = reward;
            const ints = new Uint32Array(floats.buffer);
            ints[base + actionSpec.size + result.truncated] = Number(step === episodeLength);
            ints[base + actionSpec.size + result.steps] = step;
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
            for (let step = 1; step <= episodeLength; step++) {
                const action = policy.action(scene.observation());
                const reward = scene.step(action);
                total += reward;
                record?.(scene.frame(action, reward, step));
            }
            returns.push(total / episodeLength);
        }
        return returns;
    } finally {
        scene.app.dispose();
    }
}
