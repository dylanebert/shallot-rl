import { expect, test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    ANT_PPO_SHAPE,
    BERKELEY_PPO_SHAPE,
    frameBytes,
    GO1_PPO_SHAPE,
    OP3_PPO_SHAPE,
    PPO_DEFAULTS,
    readFrame,
} from "@dylanebert/shallot-rl";

const networks = { policy: [32], value: [64], minibatches: 2, epochs: 2 };
const worlds = 4;
// A time limit falls inside a cartpole or humanoid rollout; the others are knocked down by noise.
const cases = [
    ["cartpole", { ...PPO_DEFAULTS, observations: 5, actions: 1 }, 30, 20],
    ["humanoid", { ...PPO_DEFAULTS, observations: 67, actions: 21 }, 30, 50],
    ["go1", GO1_PPO_SHAPE, 20, 1],
    ["op3", OP3_PPO_SHAPE, 20, 2],
    ["ant", ANT_PPO_SHAPE, 5, 2],
    ["berkeley-humanoid", BERKELEY_PPO_SHAPE, 20, 1],
] as const;
const words = (data: ArrayBuffer | Uint8Array) =>
    data instanceof Uint8Array ? Buffer.from(data) : Buffer.from(new Uint8Array(data));

for (const [task, base, steps, chunks] of cases)
    test.skipIf(!cudaAvailable())(
        `CUDA ${task} training is unmoved by evaluations, and a reset backend starts anew`,
        async () => {
            const { createTrainingBackend } = await import("../src");
            const backend = await createTrainingBackend({
                task,
                seed: 7,
                shape: { ...base, ...networks, steps, trajectories: worlds * chunks },
                schedule: {
                    worlds,
                    requestedSteps: 0,
                    updatesPerReset: 1,
                    resetsPerEval: 1,
                    iterations: 3,
                    rewardHorizon: 1200,
                },
            });
            // These two reach their time limit in a rollout and evaluate in a second. The code that
            // evaluates is every task's, and the others' 1,200 steps take ten.
            const legacy = task === "cartpole" || task === "humanoid";
            const idle: unknown[] = [];
            const scores: number[] = [];
            const train = async (watched: boolean) => {
                const evaluated = watched && legacy;
                const seen: Buffer[] = [];
                await backend.reset();
                for (let i = 0; i < 3; i++) {
                    if (i === 2) backend.resetEnvironment(99);
                    await backend.rollout();
                    if (evaluated && i === 1) idle.push(await backend.evaluateZeroAction());
                    await backend.learn();
                    if (evaluated && i !== 1)
                        scores.push((await backend.evaluate(i)).episodeReward);
                    if (watched) await backend.losses();
                    seen.push(words(await backend.drain()));
                    if (watched || i === 2) seen.push(words(await backend.checkpoint()));
                }
                return watched ? seen.filter((_, i) => i % 2 === 0 || i === 5) : seen;
            };
            try {
                const plain = await train(false);
                // Leave frames undrained and every buffer used before the reset.
                await backend.rollout();
                const watched = await train(true);
                expect(watched.map((data, i) => data.equals(plain[i]))).toEqual(
                    Array(plain.length).fill(true),
                );
                expect(plain[0].equals(plain[1])).toBe(false);
                expect(plain.slice(0, 3).map((data) => data.length)).toEqual(
                    Array(3).fill(frameBytes(backend.recordHeader) * steps * chunks),
                );
                if (!legacy) return;
                // An evaluation repeats for its index, and the zero action follows no policy.
                expect((await backend.evaluate(2)).episodeReward).toBe(scores[1]);
                expect(idle).toEqual([await backend.evaluateZeroAction()]);
                if (task !== "humanoid")
                    expect((await backend.evaluate(3)).episodeReward).not.toBe(scores[1]);

                const header = backend.recordHeader;
                const size = frameBytes(header);
                // The last frame of an episode holds its own pose, not the next one's start.
                const last = steps * chunks - 1;
                const [end, prior, earlier] = [0, 1, 2].map(
                    (back) =>
                        readFrame(
                            header,
                            plain[0].subarray((last - back) * size, (last - back + 1) * size),
                        )[0],
                );
                const moved = (a: typeof end, b: typeof end) =>
                    Math.hypot(
                        ...[0, 1, 2].map((i) => a.poses[1].position[i] - b.poses[1].position[i]),
                    );
                expect([earlier.ended, prior.ended, end.ended]).toEqual([false, false, true]);
                expect(moved(end, prior)).toBeLessThan(2 * moved(prior, earlier) + 0.005);
            } finally {
                backend.dispose();
            }
        },
        60_000,
    );
