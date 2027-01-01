import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { GO1_RESULT_LAYOUT, loadPolicy, ppoLayout } from "@dylanebert/shallot-rl";
import type { Go1Episodes } from "./go1-episodes";

const fixtures = join(import.meta.dir, "../node_modules/@dylanebert/shallot-rl/tests/fixtures");
test.skipIf(!cudaAvailable())(
    "CUDA Go1 final checkpoint: 100 paired standard episodes within 5%",
    async () => {
        const { CUDALearner, CudaGo1Task } = await import("../src");
        const { createEvaluator } = await import("../src/training-backend");
        const episodes = 100;
        const horizon = 1200;
        const seed = 0;
        const checkpoint = join(fixtures, "go1/seed-0-final.bin");
        expect(
            createHash("sha256")
                .update(await Bun.file(checkpoint).bytes())
                .digest("hex"),
        ).toBe("588d0f872c832a794816994ac37d32e30fb39ecff15f9020a5bd9be64b40d8fe");
        const policy = await loadPolicy(checkpoint);
        const { shape, values } = policy;
        const layout = ppoLayout(shape);
        const stats = (
            offsets: Pick<typeof layout, "mean" | "variance" | "deviation">,
            width: number,
        ) => ({
            mean: values.subarray(offsets.mean, offsets.mean + width),
            variance: values.subarray(offsets.variance, offsets.variance + width),
            deviation: values.subarray(offsets.deviation, offsets.deviation + width),
        });
        const learner = new CUDALearner(
            { ...shape, trajectories: episodes, steps: 1, minibatches: 1, epochs: 1 },
            {
                weights: values.subarray(0, layout.parameters),
                ...stats(layout, shape.observations),
                valueNormalizer: stats(layout.valueNormalizer!, shape.valueObservations!),
                counters: new Uint32Array(3),
            },
        );
        const env = new CudaGo1Task(episodes);
        const evaluator = createEvaluator(env, seed, true);
        let portMean: number;
        let portFalls: number;
        try {
            evaluator.reset(0);
            for (let step = 0; step < horizon; step++) evaluator.step(learner, 0, step);
            const last = env.readResult();
            const flags = new Uint32Array(last.buffer, last.byteOffset, last.length);
            const { returns, lengths } = evaluator.read();
            portMean = returns.reduce((sum, reward) => sum + reward, 0) / (episodes * horizon);
            // A fall on the final step has the same length as a completed episode.
            portFalls = lengths.filter(
                (length, w) =>
                    length < horizon ||
                    flags[w * GO1_RESULT_LAYOUT.stride + GO1_RESULT_LAYOUT.terminated],
            ).length;
        } finally {
            evaluator.dispose();
            env.dispose();
            learner.dispose();
        }
        // The standard episodes are the time here, so four workers share them.
        const shares = await Promise.all(
            [0, 1, 2, 3].map(async (first) => {
                const worker = new Worker(new URL("./go1-episodes.ts", import.meta.url).href);
                try {
                    return await new Promise<Go1Episodes>((done, fail) => {
                        worker.onmessage = ({ data }) => done(data);
                        worker.onerror = (event) => fail(new Error(event.message));
                        const worlds = Array.from(
                            { length: episodes / 4 },
                            (_, i) => first + 4 * i,
                        );
                        worker.postMessage({ checkpoint, seed, worlds });
                    });
                } finally {
                    worker.terminate();
                }
            }),
        );
        const standardFalls = shares.reduce((sum, { falls }) => sum + falls, 0);
        const returns = shares.flatMap((share) => share.returns);
        expect(returns).toHaveLength(episodes);
        const standardMean = returns.reduce((sum, reward) => sum + reward, 0) / episodes;
        const gap = Math.abs(standardMean - portMean) / Math.abs(portMean);
        console.log({
            portMean,
            standardMean,
            portFallRate: portFalls / episodes,
            standardFallRate: standardFalls / episodes,
            gap,
        });
        expect(gap).toBeLessThanOrEqual(0.05);
    },
    600_000,
);
