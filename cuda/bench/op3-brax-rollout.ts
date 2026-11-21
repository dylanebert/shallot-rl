import { op3Model } from "@dylanebert/shallot-gpu-physics/rows";
import { loadPolicy } from "@dylanebert/shallot-rl";
import { OP3_ACTIONS, OP3_OBSERVATIONS } from "@dylanebert/shallot-rl/tasks";
import { CUDALearner } from "../src/learner";
import { CudaOp3Task } from "../src/op3-task";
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

const model = op3Model();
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
            if (b.axis) rotor += 0.045 * dot(local, b.axis as Vector) ** 2;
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
if (!checkpoint) throw new Error("Usage: bun bench/op3-brax-rollout.ts checkpoint-base");
const { shape, layout, values } = await loadPolicy(checkpoint);
if (
    shape.actions !== OP3_ACTIONS ||
    shape.observations !== OP3_OBSERVATIONS ||
    layout.valueNormalizer
)
    throw new Error("Expected an OP3 checkpoint");
const worlds = 8192;
const seed = 42;
const n = shape.observations;
const learner = new CUDALearner(
    { ...shape, trajectories: worlds, steps: 1, minibatches: 1, epochs: 1 },
    {
        weights: values.subarray(0, layout.parameters),
        mean: values.subarray(layout.mean, layout.mean + n),
        variance: values.subarray(layout.variance, layout.variance + n),
        deviation: values.subarray(layout.deviation, layout.deviation + n),
        counters: new Uint32Array(3),
    },
);
const env = new CudaOp3Task(worlds);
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
}[] = [];
let count = worlds,
    terminated = 0;
try {
    evaluator.reset(0);
    const R = env.resultLayout;
    const P = env.params.physics;
    for (let step = 0; step < horizon && count; step++) {
        evaluator.step(learner, 0, step, () => {
            const rows = env.readResults();
            const flags = new Uint32Array(rows.buffer, rows.byteOffset, rows.length);
            const bodies = env.readBodies();
            let falls = 0,
                linear = 0,
                angular = 0,
                hinge = 0,
                bendRate = 0;
            const active = count;
            for (let w = 0; w < worlds; w++) {
                if (dead[w]) continue;
                const base = (w * P.bodyCount + 1) * P.stride;
                for (const [i, b] of model.entries()) {
                    const row = base + i * P.stride;
                    const v = row + P.linearVelocity,
                        a = row + P.angularVelocity;
                    linear = Math.max(linear, Math.hypot(bodies[v], bodies[v + 1], bodies[v + 2]));
                    angular = Math.max(
                        angular,
                        Math.hypot(bodies[a], bodies[a + 1], bodies[a + 2]),
                    );
                    if (!b.axis) continue;
                    const parent = base + b.parent * P.stride;
                    const u = rotate(b.axis as Vector, bodies, parent + P.rotation);
                    const [x, y, z] = rotate(b.axis as Vector, bodies, row + P.rotation);
                    const [p, q, r] = u;
                    hinge = Math.max(
                        hinge,
                        Math.atan2(
                            Math.hypot(q * z - r * y, r * x - p * z, p * y - q * x),
                            dot(u, [x, y, z]),
                        ),
                    );
                    const aa = parent + P.angularVelocity;
                    const dw: Vector = [
                        bodies[a] - bodies[aa],
                        bodies[a + 1] - bodies[aa + 1],
                        bodies[a + 2] - bodies[aa + 2],
                    ];
                    const along = dot(u, dw);
                    bendRate = Math.max(
                        bendRate,
                        Math.hypot(dw[0] - along * p, dw[1] - along * q, dw[2] - along * r),
                    );
                }
                const done = flags[w * R.stride + R.terminated];
                if (done || flags[w * R.stride + R.truncated]) {
                    dead[w] = 1;
                    count--;
                    falls += done;
                }
            }
            terminated += falls;
            if (![linear, angular, hinge, bendRate].every(Number.isFinite))
                throw new Error(`Non-finite OP3 diagnostic at step ${step + 1}`);
            trace.push({
                step: step + 1,
                terminated: falls,
                active,
                linear,
                angular,
                hinge,
                bendRate,
            });
        });
    }
    const { lengths, returns } = evaluator.read();
    const steps = lengths.reduce((sum, length) => sum + length, 0);
    const rewardPerStep = returns.reduce((sum, reward) => sum + reward, 0) / steps;
    if (count || !Number.isFinite(rewardPerStep))
        throw new Error("Invalid or incomplete OP3 rollout");
    console.log(
        JSON.stringify({
            worlds,
            horizon,
            seed,
            healthy: worlds - terminated,
            terminated,
            terminationRate: terminated / worlds,
            steps,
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
