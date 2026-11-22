import { loadPolicy } from "@dylanebert/shallot-rl";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { CUDALearner } from "../src/learner";
import { createEvaluator } from "../src/training-backend";

const [checkpoint, seedArg] = Bun.argv.slice(2);
const seed = Number(seedArg);
if (!checkpoint || !seedArg || !Number.isInteger(seed))
    throw new Error("Usage: bun bench/berkeley-deployment.ts checkpoint seed");

const episodes = 100;
const { shape, layout, values } = await loadPolicy(checkpoint);
const norm = layout.valueNormalizer;
if (!norm) throw new Error("Expected a Berkeley checkpoint with a value normalizer");
const n = shape.observations;
const learner = new CUDALearner(
    { ...shape, trajectories: episodes, steps: 1, minibatches: 1, epochs: 1 },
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
const task = new CudaBerkeleyTask(episodes);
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
