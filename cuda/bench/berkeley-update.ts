import { BERKELEY_PPO_SHAPE as shape, trainingLosses } from "@dylanebert/shallot-rl";
import { hostLoad } from "../node_modules/@dylanebert/shallot-rl/bench/load";
import { CUDALearner } from "../src";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { native } from "../src/native";
import { initialTrainingState } from "../src/training-state";

// Run through bench/gpu-run.ts for GPU locking and idle gates.
function load(label: string) {
    const snapshot = hostLoad();
    console.log(JSON.stringify({ label, ...snapshot }));
    if (snapshot.competingCpu > 100) throw new Error(`Load gate failed: ${label}`);
}

const { trajectories: worlds, steps } = shape;
const rng = { seed: 0, counter: 0 };
load("start");
console.log(JSON.stringify({ shape, bun: Bun.version, ...native.deviceDescription() }));
const task = new CudaBerkeleyTask(worlds);
try {
    const learner = new CUDALearner(shape, initialTrainingState(shape, rng.seed));
    try {
        const r = task.resultLayout;
        const fields = {
            worlds,
            ...task.devicePointers(),
            seed: rng.seed,
            resultStride: r.stride,
            observationOffset: r.observation,
            rewardOffset: r.reward,
            terminatedOffset: r.terminated,
            truncatedOffset: r.truncated,
        };
        const shard = learner.criticShard(worlds, 0);
        task.reset(rng.seed);
        for (let step = 0; step < steps; step++) {
            const args = { ...fields, step, counter: rng.counter };
            task.captureValueInto(step, steps, shard);
            learner.rolloutBefore(args);
            task.step();
            learner.rolloutAfter(args);
        }
        task.captureValueInto(steps, steps, shard);
        task.physics.synchronize();
        const update = () => {
            const start = performance.now();
            learner.updateDevice(worlds, learner.rolloutDraws(rng));
            return performance.now() - start;
        };
        for (let i = 0; i < 4; i++) console.log(JSON.stringify({ warmup: i + 1, ms: update() }));
        load("before timing");
        const ms = update();
        console.log(
            JSON.stringify({ updateOnly: true, ms, ...trainingLosses(learner.readMetrics()) }),
        );
        load("end");
    } finally {
        learner.dispose();
    }
} finally {
    task.dispose();
}
