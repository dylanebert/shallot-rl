import {
    createApp,
    GlobalTransform,
    StandardPhysicsPlugin,
    StepPhysicsSystem,
    Transform,
} from "@dylanebert/shallot";
import { getAngularVelocity, PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import {
    applyHumanoidActions,
    BODY_LAYOUT,
    HumanoidPlugin,
    humanoidModel,
    spawnHumanoid,
} from "@dylanebert/shallot-gpu-physics";
import type { CPUPolicy } from "./cpu-policy";
import { evaluateHumanoidCPU } from "./humanoid-cpu";
import { HUMANOID_RESULT as R, HUMANOID_TASK as T } from "./humanoid-task";

export async function runStandardHumanoid(
    policy: CPUPolicy,
    episodes: number,
    _seed: number,
    record?: (frame: Uint8Array) => void,
) {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, HumanoidPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = spawnHumanoid(world);
        },
    });
    const world = app.world;
    for (const system of StandardPhysicsPlugin.systems!) {
        if (system === StepPhysicsSystem) break;
        system.update?.(world);
    }
    const snapshot = world.snapshot();
    const model = humanoidModel();
    const rows = () => {
        const out = new Float32Array(model.bodies.length * BODY_LAYOUT.stride);
        const t = world.storage(Transform);
        entities.forEach((e, b) => {
            const q = [
                t.rotation.x.get(e),
                t.rotation.y.get(e),
                t.rotation.z.get(e),
                t.rotation.w.get(e),
            ];
            const [x, y, z, w] = q,
                c = model.bodies[b].center;
            const cross = [y * c[2] - z * c[1], z * c[0] - x * c[2], x * c[1] - y * c[0]];
            const rotated = c.map(
                (v, i) =>
                    v +
                    2 * w * cross[i] +
                    2 *
                        [
                            y * cross[2] - z * cross[1],
                            z * cross[0] - x * cross[2],
                            x * cross[1] - y * cross[0],
                        ][i],
            );
            const base = b * BODY_LAYOUT.stride;
            out.set(
                [
                    t.translation.x.get(e) + rotated[0],
                    t.translation.y.get(e) + rotated[1],
                    t.translation.z.get(e) + rotated[2],
                ],
                base + BODY_LAYOUT.position,
            );
            out.set(q, base + BODY_LAYOUT.rotation);
            const v = world.storage(GlobalTransform).linearVelocity;
            const a = getAngularVelocity(world, e);
            out.set([v.x.get(e), v.y.get(e), v.z.get(e)], base + BODY_LAYOUT.linearVelocity);
            if (a) out.set([a.x, a.y, a.z], base + BODY_LAYOUT.angularVelocity);
        });
        return out;
    };
    const returns: number[] = [];
    try {
        for (let episode = 0; episode < episodes; episode++) {
            world.restore(snapshot);
            let total = 0;
            for (let step = 1; step <= T.episodeLength; step++) {
                const obs = evaluateHumanoidCPU(rows(), new Float32Array(T.actions)).obs;
                const action = policy.actions(obs);
                applyHumanoidActions(world, entities, action);
                world.tick();
                const body = rows();
                const result = evaluateHumanoidCPU(body, action);
                total += result.reward;
                const frame = new Float32Array(body.length + T.actions + R.stride);
                frame.set(body);
                frame.set(action, body.length);
                const base = body.length + T.actions;
                frame.set(result.obs, base);
                frame.set(result.obs, base + R.finalObservation);
                frame[base + R.reward] = result.reward;
                const ints = new Uint32Array(frame.buffer);
                ints[base + R.terminated] = Number(result.invalid);
                ints[base + R.truncated] = Number(step === T.episodeLength && !result.invalid);
                ints[base + R.steps] = step;
                record?.(new Uint8Array(frame.buffer));
                if (result.invalid) world.restore(snapshot);
            }
            returns.push(total / T.episodeLength);
        }
        return returns;
    } finally {
        app.dispose();
    }
}
