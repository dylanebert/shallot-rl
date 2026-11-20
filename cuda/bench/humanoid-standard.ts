import { resolve } from "node:path";
import { ppoLayout } from "@dylanebert/shallot-rl";
import { HUMANOID_TASK as T } from "@dylanebert/shallot-rl/humanoid-task";
import { registerHumanoidDeployTest } from "@dylanebert/shallot-rl/testing/humanoid-deploy";
import { CudaHumanoidTask } from "../src/humanoid-task";
import { CUDALearner } from "../src/learner";
import { native } from "../src/native";
import { createEvaluator } from "../src/training-backend";

export function registerCudaHumanoidDeploy(name: string, path: string, sha256: string) {
    registerHumanoidDeployTest({
        name,
        checkpoint: resolve(path),
        sha256,
        async runPort({ shape, values }, episodes, seed) {
            const start = performance.now();
            if (shape.observations !== T.observations || shape.actions !== T.actions)
                throw new Error("Expected a HumanoidWalk checkpoint");
            const layout = ppoLayout(shape);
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
            const env = new CudaHumanoidTask(episodes);
            const evaluator = createEvaluator(env, seed, true);
            try {
                // Humanoid reset does not depend on the episode's seed.
                env.reset(seed);
                for (let step = 0; step < T.episodeLength; step++) evaluator.step(learner, 0, step);
                const { lengths, returns } = evaluator.read();
                if (lengths.some((length) => length !== T.episodeLength))
                    throw new Error(
                        "CUDA humanoid terminated before the standard comparison horizon",
                    );
                const device = native.deviceDescription();
                return {
                    port: Array.from(returns, (reward) => reward / T.episodeLength),
                    adapter: JSON.stringify(device),
                    portSeconds: (performance.now() - start) / 1000,
                };
            } finally {
                evaluator.dispose();
                env.dispose();
                learner.dispose();
            }
        },
    });
}

const path = process.env.HUMANOID_CHECKPOINT;
const sha256 = process.env.HUMANOID_CHECKPOINT_SHA256;
if (path && sha256) registerCudaHumanoidDeploy("CUDA humanoid", path, sha256);
else if (path || sha256)
    throw new Error("Set both HUMANOID_CHECKPOINT and HUMANOID_CHECKPOINT_SHA256");
