import { loadPolicy } from "@dylanebert/shallot-rl";
import { CudaAntTask } from "../src/ant-task";
import { CUDALearner } from "../src/learner";
import { createEvaluator } from "../src/training-backend";
import { antSpin } from "./ant-spin";

const [checkpoint, diagnostic] = Bun.argv.slice(2);
if (!checkpoint || (diagnostic !== undefined && diagnostic !== "--spin"))
    throw new Error("Usage: bun bench/ant-brax-rollout.ts checkpoint-base [--spin]");
const { shape, layout, values } = await loadPolicy(checkpoint);
if (shape.actions !== 8 || shape.observations !== 27 || shape.valueObservations !== undefined)
    throw new Error("Expected an Ant checkpoint");
const worlds = 4096;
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
const env = new CudaAntTask(worlds);
const evaluator = createEvaluator(env, seed, true);
const spin = diagnostic ? antSpin(env) : undefined;
try {
    evaluator.reset(0);
    const horizon = env.episodeSteps;
    let finalTerminated = 0;
    for (let step = 0; step < horizon; step++) {
        evaluator.step(
            learner,
            0,
            step,
            step === horizon - 1
                ? () => {
                      const rows = env.readResults();
                      const { lengths } = evaluator.read();
                      const { stride, terminated } = env.resultLayout;
                      for (let w = 0; w < worlds; w++)
                          if (lengths[w] === horizon && rows[w * stride + terminated])
                              finalTerminated++;
                  }
                : spin && step < spin.steps
                  ? spin.sample
                  : undefined,
        );
    }
    const { lengths, returns } = evaluator.read();
    const steps = lengths.reduce((sum, length) => sum + length, 0);
    const healthy = lengths.filter((length) => length === horizon).length - finalTerminated;
    const rewardPerStep = returns.reduce((sum, reward) => sum + reward, 0) / steps;
    if (spin) console.log({ spin: spin.report() });
    if (!Number.isFinite(rewardPerStep)) throw new Error("Non-finite Ant rollout reward");
    console.log({
        worlds,
        horizon,
        seed,
        healthy,
        terminated: worlds - healthy,
        terminationRate: 1 - healthy / worlds,
        steps,
        rewardPerStep,
        rewardPerStepInBraxUnits: rewardPerStep * 3,
        minimumLength: Math.min(...lengths),
        medianLength: lengths.sort()[worlds / 2],
    });
} finally {
    evaluator.dispose();
    env.dispose();
    learner.dispose();
}
