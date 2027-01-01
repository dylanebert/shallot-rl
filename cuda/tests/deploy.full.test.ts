import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { loadPolicy } from "@dylanebert/shallot-rl";
import type { StandardEpisodes, StandardShare } from "./standard-episodes";

const fixtures = join(import.meta.dir, "../node_modules/@dylanebert/shallot-rl/tests/fixtures");
const bodies: [StandardShare["body"], string, string][] = [
    [
        "Go1",
        "go1/seed-0-final.bin",
        "588d0f872c832a794816994ac37d32e30fb39ecff15f9020a5bd9be64b40d8fe",
    ],
    [
        "Berkeley",
        "berkeley/seed-0-final.bin",
        "d5531550e5cf92c3db46f9aa422182c028536b545b2a5f0d703fca802fffe802",
    ],
    [
        "OP3",
        "op3/seed-0-final.bin",
        "2fefc5d26a305e5f804730bdfc4bcaaef46c8845eb58ec9ff452c7e9b5bb0bf0",
    ],
];
const seed = 0;
const episodes = 100;

/** The standard episodes are the time here, so four workers share them. */
async function standard(body: StandardShare["body"], checkpoint: string) {
    const shares = await Promise.all(
        [0, 1, 2, 3].map(async (first) => {
            const worker = new Worker(new URL("./standard-episodes.ts", import.meta.url).href);
            try {
                return await new Promise<StandardEpisodes>((done, fail) => {
                    worker.onmessage = ({ data }) => done(data);
                    worker.onerror = (event) => fail(new Error(event.message));
                    const worlds = Array.from({ length: episodes / 4 }, (_, i) => first + 4 * i);
                    worker.postMessage({ body, checkpoint, seed, worlds } satisfies StandardShare);
                });
            } finally {
                worker.terminate();
            }
        }),
    );
    const returns = shares.flatMap((share) => share.returns);
    expect(returns).toHaveLength(episodes);
    return {
        mean: returns.reduce((sum, reward) => sum + reward, 0) / episodes,
        falls: shares.reduce((sum, { falls }) => sum + falls, 0),
    };
}

for (const [body, file, sha256] of bodies)
    test.skipIf(!cudaAvailable())(
        `CUDA ${body} final checkpoint: 100 paired standard episodes within 5%`,
        async () => {
            const { CUDALearner } = await import("../src");
            const { createEvaluator } = await import("../src/training-backend");
            const checkpoint = join(fixtures, file);
            expect(
                createHash("sha256")
                    .update(await Bun.file(checkpoint).bytes())
                    .digest("hex"),
            ).toBe(sha256);
            const { shape, values, layout, scale } = await loadPolicy(checkpoint);
            const create = {
                Go1: async () => new (await import("../src/go1-task")).CudaGo1Task(episodes),
                Berkeley: async () =>
                    new (await import("../src/berkeley-task")).CudaBerkeleyTask(episodes),
                OP3: async () => new (await import("../src/op3-task")).CudaOp3Task(episodes, scale),
            }[body];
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
                    ...(layout.valueNormalizer && {
                        valueNormalizer: stats(layout.valueNormalizer, layout.valueNormalizer.size),
                    }),
                    counters: new Uint32Array(3),
                },
            );
            const env = await create();
            const evaluator = createEvaluator(env, seed, true);
            let port: { mean: number; falls: number };
            try {
                const horizon = env.episodeSteps;
                evaluator.reset(0);
                for (let step = 0; step < horizon; step++) evaluator.step(learner, 0, step);
                const { returns, endReasons } = evaluator.read();
                port = {
                    mean: returns.reduce((sum, reward) => sum + reward, 0) / (episodes * horizon),
                    falls: endReasons.filter((reason) => reason === 1).length,
                };
            } finally {
                evaluator.dispose();
                env.dispose();
                learner.dispose();
            }
            const game = await standard(body, checkpoint);
            const gap = Math.abs(game.mean - port.mean) / Math.abs(port.mean);
            console.log({ body, port, standard: game, gap });
            expect(gap).toBeLessThanOrEqual(0.05);
        },
        600_000,
    );
