import { berkeleyModel } from "@dylanebert/shallot-gpu-physics/rows";
import { loadPolicy } from "@dylanebert/shallot-rl";
import { BERKELEY_RESULT, BERKELEY_TASK } from "@dylanebert/shallot-rl/tasks";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { CUDALearner } from "../src/learner";
import { createEvaluator } from "../src/training-backend";

type Vector = [number, number, number];
const dot = ([x, y, z]: Vector, [a, b, c]: Vector) => x * a + y * b + z * c;
function rotate([x, y, z]: Vector, q: ArrayLike<number>, i: number): Vector {
    const a = q[i],
        b = q[i + 1],
        c = q[i + 2],
        w = q[i + 3];
    const u = 2 * (b * z - c * y),
        v = 2 * (c * x - a * z),
        t = 2 * (a * y - b * x);
    return [x + w * u + b * t - c * v, y + w * v + c * u - a * t, z + w * t + a * v - b * u];
}

const model = berkeleyModel();
const joints = BERKELEY_TASK.joints.map((joint) => ({
    ...joint,
    parentAxis: rotate([0, 0, 1], joint.frameA, 0),
    childAxis: rotate([0, 0, 1], joint.frameB, 0),
}));
function homeInertia() {
    const mass = model.reduce((sum, b) => sum + b.mass, 0);
    const centers = model.map((b) =>
        rotate(b.center, b.rotation, 0).map((x, k) => x + b.position[k]),
    );
    const com = [0, 1, 2].map(
        (k) => model.reduce((sum, b, i) => sum + b.mass * centers[i][k], 0) / mass,
    );
    // Whole robot locked in its home pose. Subtract only the child-axis armature, retaining the floor.
    return ([0, 1, 2] as const).map((k) => {
        let carried = 0,
            rotor = 0;
        for (const [i, b] of model.entries()) {
            const axis = [0, 0, 0] as Vector;
            axis[k] = 1;
            const [x, y, z, w] = b.rotation;
            const local = rotate(axis, [-x, -y, -z, w], 0);
            carried += local.reduce((s, v, r) => s + v * dot(b.inertia[r] as Vector, local), 0);
            carried +=
                b.mass * centers[i].reduce((s, c, j) => s + (j === k ? 0 : (c - com[j]) ** 2), 0);
            const joint = joints[i - 1];
            if (joint) rotor += joint.armature * dot(local, joint.childAxis) ** 2;
        }
        return {
            axis: "xyz"[k],
            carried,
            withoutArmature: carried - rotor,
            ratio: carried / (carried - rotor),
        };
    });
}

const [checkpoint] = Bun.argv.slice(2);
if (!checkpoint) throw new Error("Usage: bun bench/berkeley-brax-rollout.ts checkpoint-base");
const { shape, layout, values } = await loadPolicy(checkpoint);
if (
    shape.actions !== 12 ||
    shape.observations !== BERKELEY_RESULT.observations ||
    shape.valueObservations !== BERKELEY_RESULT.valueObservations ||
    !layout.valueNormalizer
)
    throw new Error("Expected a Berkeley checkpoint");
const worlds = 8192;
const seed = 42;
const n = shape.observations;
const norm = layout.valueNormalizer;
const learner = new CUDALearner(
    { ...shape, trajectories: worlds, steps: 1, minibatches: 1, epochs: 1 },
    {
        weights: values.subarray(0, layout.parameters),
        mean: values.subarray(layout.mean, layout.mean + n),
        variance: values.subarray(layout.variance, layout.variance + n),
        deviation: values.subarray(layout.deviation, layout.deviation + n),
        valueNormalizer: {
            mean: values.subarray(norm.mean, norm.mean + norm.size),
            variance: values.subarray(norm.variance, norm.variance + norm.size),
            deviation: values.subarray(norm.deviation, norm.deviation + norm.size),
        },
        counters: new Uint32Array(3),
    },
);
const env = new CudaBerkeleyTask(worlds);
const evaluator = createEvaluator(env, seed, true);
const horizon = env.episodeSteps;
const dead = new Uint8Array(worlds);
const trace: {
    step: number;
    terminated: number;
    active: number;
    linear: number;
    angular: number;
    hinge: number;
    bendRate: number;
    nonFinite: number;
}[] = [];
let count = worlds,
    terminated = 0;
try {
    evaluator.reset(0);
    const R = env.resultLayout;
    const P = BERKELEY_TASK.physics;
    for (let step = 0; step < horizon && count; step++) {
        evaluator.step(learner, 0, step, () => {
            const flags = env.readResults();
            const bodies = env.readBodies();
            let falls = 0,
                nonFinite = 0,
                linear = 0,
                angular = 0,
                hinge = 0,
                bendRate = 0;
            const active = count;
            for (let w = 0; w < worlds; w++) {
                if (dead[w]) continue;
                const base = (w * P.bodyCount + 1) * P.stride;
                let finite = true;
                for (let i = 0; i < model.length; i++) {
                    const row = base + i * P.stride;
                    const v = row + P.linearVelocity,
                        a = row + P.angularVelocity;
                    const speed = Math.hypot(bodies[v], bodies[v + 1], bodies[v + 2]);
                    const spin = Math.hypot(bodies[a], bodies[a + 1], bodies[a + 2]);
                    if (Number.isFinite(speed)) linear = Math.max(linear, speed);
                    else finite = false;
                    if (Number.isFinite(spin)) angular = Math.max(angular, spin);
                    else finite = false;
                    const joint = joints[i - 1];
                    if (!joint) continue;
                    const parent = (w * P.bodyCount + joint.parent) * P.stride;
                    const u = rotate(joint.parentAxis, bodies, parent + P.rotation);
                    const [x, y, z] = rotate(joint.childAxis, bodies, row + P.rotation);
                    const [p, q, r] = u;
                    const angle = Math.atan2(
                        Math.hypot(q * z - r * y, r * x - p * z, p * y - q * x),
                        dot(u, [x, y, z]),
                    );
                    if (Number.isFinite(angle)) hinge = Math.max(hinge, angle);
                    else finite = false;
                    const aa = parent + P.angularVelocity;
                    const dw: Vector = [
                        bodies[a] - bodies[aa],
                        bodies[a + 1] - bodies[aa + 1],
                        bodies[a + 2] - bodies[aa + 2],
                    ];
                    const along = dot(u, dw);
                    const bend = Math.hypot(
                        dw[0] - along * p,
                        dw[1] - along * q,
                        dw[2] - along * r,
                    );
                    if (Number.isFinite(bend)) bendRate = Math.max(bendRate, bend);
                    else finite = false;
                }
                if (!finite) nonFinite++;
                const done = flags[w * R.stride + R.terminated];
                if (done || flags[w * R.stride + R.truncated]) {
                    dead[w] = 1;
                    count--;
                    falls += done;
                }
            }
            terminated += falls;
            trace.push({
                step: step + 1,
                terminated: falls,
                active,
                linear,
                angular,
                hinge,
                bendRate,
                nonFinite,
            });
        });
    }
    const { lengths, returns } = evaluator.read();
    const steps = lengths.reduce((sum, length) => sum + length, 0);
    const rewardPerStep = returns.reduce((sum, reward) => sum + reward, 0) / steps;
    if (count || !Number.isFinite(rewardPerStep))
        throw new Error("Invalid or incomplete Berkeley rollout");
    console.log(
        JSON.stringify({
            worlds,
            horizon,
            seed,
            healthy: worlds - terminated,
            terminated,
            terminationRate: terminated / worlds,
            steps,
            meanLength: steps / worlds,
            rewardPerStep,
            inertia: homeInertia(),
            trace,
        }),
    );
} finally {
    evaluator.dispose();
    env.dispose();
    learner.dispose();
}
