import { loadPolicy } from "@dylanebert/shallot-rl";
import { CudaAntTask } from "../src/ant-task";
import { CUDALearner } from "../src/learner";
import { createEvaluator } from "../src/training-backend";

const [checkpoint, worldsArg, seedArg] = Bun.argv.slice(2);
const worlds = Number(worldsArg);
const seed = Number(seedArg);
if (
    !checkpoint ||
    !worldsArg?.trim() ||
    !seedArg?.trim() ||
    !Number.isSafeInteger(worlds) ||
    worlds < 1 ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed > 0xffffffff
)
    throw new Error("Usage: bun cuda/bench/ant-wide-score.ts checkpoint worlds eval-seed");

const { shape, values, layout, scale } = await loadPolicy(checkpoint);
const learner = new CUDALearner(shape, {
    weights: values.subarray(0, layout.parameters),
    mean: values.subarray(layout.mean, layout.mean + shape.observations),
    variance: values.subarray(layout.variance, layout.variance + shape.observations),
    deviation: values.subarray(layout.deviation, layout.deviation + shape.observations),
    counters: new Uint32Array(
        await Bun.file(checkpoint).arrayBuffer(),
        layout.checkpointEnd * 4,
        3,
    ),
});
const task = new CudaAntTask(worlds, scale);
const evaluator = createEvaluator(task, seed);
try {
    const horizon = task.episodeSteps;
    evaluator.reset(0);
    for (let step = 0; step < horizon; step++) evaluator.step(learner, 0, step);
    const braxUnits = evaluator.score(horizon).rewardPerStep * 3;
    console.log(JSON.stringify({ checkpoint, scale, worlds, seed, horizon, braxUnits }));
} finally {
    evaluator.dispose();
    task.dispose();
    learner.dispose();
}
