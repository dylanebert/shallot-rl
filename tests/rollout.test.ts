import { test as bunTest, expect } from "bun:test";
import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    GO1_PPO_SHAPE,
    GO1_TASK,
    GO1_HISTORY_LAYOUT as H,
    ppoLayout,
    GO1_RESULT_LAYOUT as R,
} from "@dylanebert/shallot-rl";
import { flatten, ppoFixture } from "@dylanebert/shallot-rl/reference";

const test = bunTest.skipIf(!cudaAvailable());

function bits(a: Float32Array | Uint32Array) {
    return new Uint32Array(a.buffer, a.byteOffset, a.length);
}

function same(
    name: string,
    actual: Float32Array | Uint32Array,
    expected: Float32Array | Uint32Array,
) {
    expect(actual.length).toBe(expected.length);
    const a = bits(actual),
        b = bits(expected);
    for (let i = 0; i < a.length; ++i)
        if (a[i] !== b[i]) throw new Error(`${name}: word ${i} differs (${a[i]} != ${b[i]})`);
}

function hash(x: number) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return x ^ (x >>> 16);
}

function permutations(n: number, epochs: number, seed: number, counter: number) {
    const out = new Uint32Array(n * epochs);
    const f = Math.fround;
    for (let epoch = 0; epoch < epochs; epoch++) {
        const p = out.subarray(epoch * n, (epoch + 1) * n);
        for (let j = 0; j < n; j++) p[j] = j;
        for (let j = n - 1; j > 0; j--) {
            const uniform = f(
                f((hash(hash(seed ^ counter) ^ hash(epoch) ^ j) >>> 8) + 0.5) / 16777216,
            );
            const k = Math.min(Math.trunc(f(uniform * f(j + 1))), j);
            [p[k], p[j]] = [p[j], p[k]];
        }
    }
    return out;
}

for (const worlds of [1, 8192]) {
    test(`CUDA device Go1 rollout and update: ${worlds} worlds`, async () => {
        const { CUDALearner, CudaGo1Task } = await import("../src");
        const { native } = await import("../src/native");
        const shape =
            worlds === 1 ? { ...GO1_PPO_SHAPE, trajectories: 1, minibatches: 1 } : GO1_PPO_SHAPE;
        const layout = ppoLayout(shape);
        const { observations: o, actions: a, valueObservations: v, steps, epochs } = shape;
        const { state } = ppoFixture(
            { ...shape, trajectories: 2, minibatches: 1, steps: 1, epochs: 1 },
            true,
        );
        const initial = {
            weights: new Float32Array(
                [state.policy, state.value].flatMap((n) => n.parameters.flatMap(flatten)),
            ),
            mean: Float32Array.from(state.statistics.mean),
            variance: Float32Array.from(state.statistics.variance),
            deviation: Float32Array.from(state.statistics.deviation),
            counters: new Uint32Array([state.statistics.count, 0, state.step]),
            valueNormalizer: {
                mean: Float32Array.from(state.valueStatistics!.mean),
                variance: Float32Array.from(state.valueStatistics!.variance),
                deviation: Float32Array.from(state.valueStatistics!.deviation),
            },
        };
        const learner = new CUDALearner(shape, initial);
        const twin = new CUDALearner(shape, initial);
        const task = new CudaGo1Task(worlds);
        const outputStride = 3 * a + 1;
        const output = native.actorTestBuffer(worlds * outputStride);
        const actions = native.actorTestBuffer(worlds * a);
        try {
            const { results, actions: taskActions } = task.devicePointers();
            const shard = learner.criticShard(worlds, 0);
            const rollout = new Float32Array(layout.oldDistribution + worlds * steps * 2 * a);
            const critic = new Float32Array(worlds * (steps + 1) * v);
            const seed = 0xcafe1945;
            const counter = 0xfedcb987;
            task.reset(seed);
            let before = task.readResult();
            let terminations = 0,
                timeouts = 0;
            for (let step = 0; step < steps; step++) {
                if (worlds > 1 && step === steps - 1) {
                    // World 0 times out; turn the torso of world 1 upside down.
                    task.writeHistory(H.steps, new Uint32Array([GO1_TASK.episodeSteps - 1]));
                    const model = go1Model();
                    const torso = model.findIndex((body) => body.parent < 0) + 1;
                    task.physics.writeBodies(
                        (model.length + 1 + torso) * BODY_LAYOUT.stride + BODY_LAYOUT.rotation,
                        new Float32Array([Math.SQRT1_2, 0, 0, Math.SQRT1_2]),
                    );
                }
                const fields = {
                    worlds,
                    results,
                    actions: taskActions,
                    step,
                    seed,
                    counter,
                    resultStride: R.stride,
                    observationOffset: R.observation,
                    rewardOffset: R.reward,
                    terminatedOffset: R.terminated,
                    truncatedOffset: R.truncated,
                };
                // Independent packed output, from the identical live policy and pre-step Results.
                twin.act({
                    worlds,
                    observations: results,
                    observationStride: R.stride,
                    observationOffset: R.observation,
                    actions,
                    output,
                    outputStride,
                    rawOffset: 0,
                    logProbabilityOffset: a,
                    meanOffset: a + 1,
                    logitOffset: 2 * a + 1,
                    deterministic: false,
                    seed,
                    counter,
                    step,
                });
                task.captureValueInto(step, steps, shard);
                learner.rolloutBefore(fields);
                task.step();
                learner.rolloutAfter(fields);
                if (step === steps - 1) task.captureValueInto(steps, steps, shard);
                const after = task.readResult();
                const flags = bits(after);
                const actor = native.actorTestBuffer(worlds * outputStride, output);
                for (let w = 0; w < worlds; w++) {
                    const r = w * R.stride,
                        f = w * outputStride;
                    const sample = w * steps + step,
                        row = sample * layout.row;
                    rollout.set(before.subarray(r + R.observation, r + R.observation + o), row);
                    rollout.set(actor.subarray(f, f + a + 1), row + o);
                    const terminated = flags[r + R.terminated],
                        truncated = flags[r + R.truncated];
                    rollout[row + o + a + 1] = after[r + R.reward];
                    rollout[row + o + a + 2] = 1 - terminated;
                    rollout[row + o + a + 3] = truncated;
                    rollout.set(
                        actor.subarray(f + a + 1, f + outputStride),
                        layout.oldDistribution + sample * 2 * a,
                    );
                    critic.set(
                        before.subarray(r + R.valueObservation, r + R.valueObservation + v),
                        sample * v,
                    );
                    if (step === steps - 1) {
                        terminations += terminated;
                        timeouts += truncated;
                        rollout.set(
                            after.subarray(r + R.observation, r + R.observation + o),
                            layout.terminal + w * o,
                        );
                        const bootstrap =
                            r +
                            (truncated && !terminated
                                ? R.finalValueObservation
                                : R.valueObservation);
                        critic.set(
                            after.subarray(bootstrap, bootstrap + v),
                            (worlds * steps + w) * v,
                        );
                    }
                }
                before = after;
            }
            const rng = { seed, counter };
            const noiseKey = learner.rolloutDraws(rng);
            // Update before reading the batch; the legacy-stream draw must be ordered by the event.
            learner.updateDevice(worlds, noiseKey);
            expect(rng.counter).toBe(0xfedcb988);
            const permutation = permutations(worlds, epochs, seed, counter);
            const batch = learner.readRolloutForTest(worlds);
            if (worlds > 1) {
                expect(terminations).toBeGreaterThan(0);
                expect(timeouts).toBeGreaterThan(0);
            }
            same(
                "trajectory rows",
                batch.rollout.subarray(0, layout.terminal),
                rollout.subarray(0, layout.terminal),
            );
            same(
                "terminal rows",
                batch.rollout.subarray(layout.terminal, layout.oldDistribution),
                rollout.subarray(layout.terminal, layout.oldDistribution),
            );
            same(
                "distribution rows",
                batch.rollout.subarray(layout.oldDistribution),
                rollout.subarray(layout.oldDistribution),
            );
            same(
                "critic rows",
                batch.critic![0].subarray(0, worlds * steps * v),
                critic.subarray(0, worlds * steps * v),
            );
            same(
                "critic bootstrap",
                batch.critic![0].subarray(worlds * steps * v),
                critic.subarray(worlds * steps * v),
            );
            for (let epoch = 0; epoch < epochs; epoch++) {
                const p = batch.permutation.subarray(epoch * worlds, (epoch + 1) * worlds);
                expect(p.every((j) => j < worlds) && new Set(p).size === worlds).toBe(true);
            }
            same("WGSL permutation draw", batch.permutation, permutation);
            await twin.update({
                shape,
                readHost: async () => ({
                    ...batch,
                    noiseKey: (seed + Math.imul(counter, 0x9e3779b9)) >>> 0,
                }),
                readValueObservations: async () => batch.critic,
            });
            const actual = learner.read(),
                expected = twin.read();
            for (const key of Object.keys(actual) as (keyof typeof actual)[]) {
                if (key === "valueNormalizer") {
                    for (const field of ["mean", "variance", "deviation"] as const)
                        same(`twin critic ${field}`, actual[key]![field], expected[key]![field]);
                } else same(`twin ${key}`, actual[key], expected[key]);
            }
            console.log(
                `Go1 ${worlds}: bitwise rollout, permutations and twin update; final step ${terminations} terminated, ${timeouts} truncated`,
            );
        } finally {
            native.actorTestBuffer(0, actions);
            native.actorTestBuffer(0, output);
            task.dispose();
            twin.dispose();
            learner.dispose();
        }
    }, 120000);
}
