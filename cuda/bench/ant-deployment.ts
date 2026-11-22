import { loadPolicy } from "@dylanebert/shallot-rl";
import { antTask, ANT_RESULT_LAYOUT as R } from "@dylanebert/shallot-rl/tasks";
import { antDeploymentSummary, type Exit } from "../../bench/ant-deployment-summary";
import { CudaAntTask } from "../src/ant-task";
import { CUDALearner } from "../src/learner";
import { createEvaluator } from "../src/training-backend";

const [checkpoint, seedArg, episodesArg = "100"] = Bun.argv.slice(2);
const seed = Number(seedArg);
const episodes = Number(episodesArg);
if (
    !checkpoint ||
    !seedArg ||
    !Number.isInteger(seed) ||
    !Number.isInteger(episodes) ||
    episodes < 2
)
    throw new Error("Usage: bun cuda/bench/ant-deployment.ts checkpoint seed [episodes]");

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
const task = new CudaAntTask(episodes, scale);
const evaluator = createEvaluator(task, seed, true);
try {
    const horizon = task.episodeSteps;
    evaluator.reset(0);
    const exits = new Array<Exit | undefined>(episodes);
    const { maxHeight } = antTask(scale);
    for (let step = 0; step < horizon; step++) {
        evaluator.step(learner, 0, step, () => {
            const rows = task.readResults();
            const floats = new Float32Array(rows.buffer, rows.byteOffset, rows.length);
            for (let world = 0; world < episodes; world++) {
                if (exits[world]) continue;
                const base = world * R.stride;
                if (rows[base + R.terminated])
                    exits[world] = floats[base + R.finalObservation] > maxHeight ? "hop" : "low";
                else if (rows[base + R.truncated]) exits[world] = "horizon";
            }
        });
    }
    const { returns } = evaluator.read();
    const firstExits = Array.from(exits, (exit) => {
        if (!exit) throw new Error("Missing first-episode exit");
        return exit;
    });
    console.log(JSON.stringify({ seed, ...antDeploymentSummary(returns, firstExits, horizon) }));
} finally {
    evaluator.dispose();
    task.dispose();
    learner.dispose();
}
