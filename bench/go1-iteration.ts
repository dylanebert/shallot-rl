import os from "node:os";
import { ppoLayout, GO1_RESULT_LAYOUT as R, GO1_PPO_SHAPE as shape } from "@dylanebert/shallot-rl";
import { hash } from "@dylanebert/shallot-rl/reference";
import { hostLoad } from "../node_modules/@dylanebert/shallot-rl/bench/load";
import { CUDALearner, CudaGo1Task } from "../src";

// Run through the shallot-rl dependency's bench/gpu-run.ts for lock and idle gates.
const iterations = Number(process.env.BENCH_ITERATIONS ?? 7);
if (!Number.isSafeInteger(iterations) || iterations < 1)
    throw new Error("BENCH_ITERATIONS must be a positive integer");
const profiled = process.env.SHALLOT_RL_CUDA_PROFILE !== undefined;
const { trajectories: worlds, steps, observations, valueObservations } = shape;
const seed = 42;
const rng = { seed, counter: 0 };
const print = (record: object) => console.log(JSON.stringify(record));
function load(label: string) {
    const snapshot = hostLoad();
    print({ label, ...snapshot });
    if (snapshot.competingCpu > 100) throw new Error(`Load gate failed: ${label}`);
}

// Same seeded fan-in initialization as shallot-rl's learner-go1 bench.
const layout = ppoLayout(shape);
const weights = new Float32Array(layout.parameters);
let word = seed;
for (const net of [layout.p, layout.v]) {
    for (const layer of net.layers) {
        const scale = Math.sqrt(3 / layer.input);
        for (let i = 0; i < layer.input * layer.width; i++)
            weights[layer.weight + i] = (2 * (hash(word++) / 2 ** 32) - 1) * scale;
    }
}
const normalizer = (size: number) => ({
    mean: new Float32Array(size),
    variance: new Float32Array(size),
    deviation: new Float32Array(size).fill(1),
});

load("start");
const task = new CudaGo1Task(worlds);
try {
    const learner = new CUDALearner(shape, {
        weights,
        ...normalizer(observations),
        counters: new Uint32Array(3),
        valueNormalizer: normalizer(valueObservations),
    });
    try {
        const pointers = task.devicePointers();
        const shard = learner.criticShard(worlds, 0);
        const timing = profiled ? task.rolloutTiming(6 * steps + 1) : undefined;
        const fields = {
            worlds,
            ...pointers,
            resultStride: R.stride,
            observationOffset: R.observation,
            rewardOffset: R.reward,
            terminatedOffset: R.terminated,
            truncatedOffset: R.truncated,
            seed,
        };
        task.reset(seed);
        task.physics.synchronize();

        function iteration() {
            const start = performance.now();
            for (let step = 0; step < steps; step++) {
                const k = 6 * step;
                const args = {
                    ...fields,
                    step,
                    counter: rng.counter,
                    ...(timing && { actorStartEvent: timing.events[k + 1] }),
                };
                if (step === 0) timing?.mark(0);
                task.captureValueInto(step, steps, shard);
                learner.rolloutBefore(args);
                task.step(
                    undefined,
                    timing &&
                        ((i) => {
                            if (i !== 3) timing.mark(k + 2 + (i === 4 ? 3 : i));
                        }),
                );
                learner.rolloutAfter(args);
                if (step === steps - 1) task.captureValueInto(steps, steps, shard);
                timing?.mark(k + 6);
            }
            task.physics.synchronize();
            const rolloutEnd = performance.now();
            const ranges = timing?.read();
            const updateStart = performance.now();
            timing?.mark(0);
            const noiseKey = learner.rolloutDraws(rng);
            timing?.mark(1);
            learner.updateDevice(worlds, noiseKey);
            const updateEnd = performance.now();
            const rolloutMs = rolloutEnd - start;
            const updateMs = updateEnd - updateStart;
            return {
                rolloutMs,
                updateMs,
                iterationMs: rolloutMs + updateMs,
                parameterReturnMs: 0,
                ...(ranges &&
                    timing && {
                        rolloutGpuMs: rolloutProfile(ranges),
                        updateProfile: {
                            permutation: { ms: timing.read(1)[0], count: 1 },
                            ...learner.profile(),
                        },
                    }),
            };
        }

        print({ host: os.hostname(), bun: Bun.version, shape, seed, iterations, profiled });
        for (let i = 0; i < 2; i++) print({ warmup: i + 1, ...iteration() });
        load("before timing");
        const samples = Array.from({ length: iterations }, (_, i) => {
            const sample = iteration();
            print({ sample: i + 1, ...sample });
            return sample;
        });
        load("end");
        print({
            median: {
                rolloutMs: median(samples.map((s) => s.rolloutMs)),
                updateMs: median(samples.map((s) => s.updateMs)),
                iterationMs: median(samples.map((s) => s.iterationMs)),
                parameterReturnMs: 0,
            },
        });
    } finally {
        learner.dispose();
    }
} finally {
    task.dispose();
}

function median(values: number[]) {
    values.sort((a, b) => a - b);
    return (
        (values[Math.floor((values.length - 1) / 2)]! + values[Math.floor(values.length / 2)]!) / 2
    );
}

function rolloutProfile(ranges: Float32Array) {
    const labels = [
        "assemblyBefore",
        "actor",
        "taskControl",
        "physics",
        "taskTransitionReset",
        "assemblyAfter",
    ] as const;
    const ms = {
        assemblyBefore: 0,
        actor: 0,
        taskControl: 0,
        physics: 0,
        taskTransitionReset: 0,
        assemblyAfter: 0,
    };
    for (let i = 0; i < ranges.length; i++) ms[labels[i % labels.length]!] += ranges[i]!;
    return ms;
}
