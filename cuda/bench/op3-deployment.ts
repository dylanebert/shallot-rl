import { loadPolicy } from "@dylanebert/shallot-rl";
import { CUDALearner } from "../src/learner";
import { CudaOp3Task } from "../src/op3-task";
import { createEvaluator } from "../src/training-backend";

const [checkpoint, seedArg] = Bun.argv.slice(2);
const seed = Number(seedArg);
if (!checkpoint || !seedArg || !Number.isInteger(seed))
    throw new Error("Usage: bun cuda/bench/op3-deployment.ts checkpoint seed");

const episodes = 100;
const { shape, layout, values, scale } = await loadPolicy(checkpoint);
const n = shape.observations;
const learner = new CUDALearner(
    { ...shape, trajectories: episodes, steps: 1, minibatches: 1, epochs: 1 },
    {
        weights: values.subarray(0, layout.parameters),
        mean: values.subarray(layout.mean, layout.mean + n),
        variance: values.subarray(layout.variance, layout.variance + n),
        deviation: values.subarray(layout.deviation, layout.deviation + n),
        counters: new Uint32Array(3),
    },
);
const task = new CudaOp3Task(episodes, scale);
const evaluator = createEvaluator(task, seed, true);
try {
    const horizon = task.episodeSteps;
    evaluator.reset(0);
    for (let step = 0; step < horizon; step++) evaluator.step(learner, 0, step);
    const { rewardPerStep } = evaluator.score(horizon);
    const earlyFalls = evaluator.read().lengths.filter((length) => length < horizon).length;
    console.log(JSON.stringify({ seed, episodes, rewardPerStep, earlyFalls }));
} finally {
    evaluator.dispose();
    task.dispose();
    learner.dispose();
}
