import { expect, spyOn, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadPolicy } from "../src/cpu-policy";
import type { ForwardReward } from "../src/forward-reward";
import { ppoLayout } from "../src/ppo";
import { HEADER_BYTES, parseHeader, recordHeaderFromCounts } from "../src/record";
import { CARTPOLE } from "../src/task";
import { train } from "../src/train";
import type { TrainingBackend } from "../src/training-backend";

async function checkTrainingBackend(forwardReward?: ForwardReward, checkpointEvery?: number) {
    const out = await mkdtemp(join(tmpdir(), "training-backend-"));
    const events: string[] = [];
    let time = 0;
    const clock = spyOn(performance, "now").mockImplementation(() => {
        events.push("now");
        return time;
    });
    const log = spyOn(console, "log").mockImplementation(() => {});
    const warn = spyOn(console, "warn").mockImplementation(() => {});
    const shape = {
        observations: 5,
        actions: 1,
        policy: [2],
        value: [2],
        trajectories: 2,
        steps: 2,
        minibatches: 1,
        epochs: 1,
    };
    const schedule = {
        shape,
        worlds: 2,
        iterations: 3,
        requestedSteps: 12,
        updatesPerReset: 1,
        resetsPerEval: 2,
    };
    const header = recordHeaderFromCounts({
        resultBytes: 60,
        actions: 1,
        bodies: 3,
        numEnvs: 2,
        worlds: 2,
        policy: "ppo",
        seed: 3,
    });
    let frame = 0;
    function event(name: string) {
        events.push(name);
    }
    try {
        await train(3, out, 1, CARTPOLE, 3, schedule, {
            checkpointEvery,
            taskName: forwardReward ? "go1" : "cartpole",
            forwardReward,
            create(options): TrainingBackend {
                expect(options).toEqual({
                    seed: 3,
                    task: forwardReward ? "go1" : "cartpole",
                    ...(forwardReward === undefined ? {} : { forwardReward }),
                    schedule,
                    shape,
                });
                return {
                    description: { adapter: "fake" },
                    recordHeader: header,
                    reset: () => event("reset"),
                    rollout: () => event("rollout"),
                    learn: async () => {
                        event("learn");
                        time += 10;
                    },
                    losses: async () => {
                        event("losses");
                        return { loss: 1 };
                    },
                    drain: async () => {
                        event("drain");
                        return Uint8Array.of(++frame);
                    },
                    resetEnvironment: (seed) => event(`reset:${seed}`),
                    checkpoint: async () => {
                        event("checkpoint");
                        const layout = ppoLayout(shape);
                        const state = new Float32Array(layout.checkpointEnd + 4);
                        state.fill(1, layout.deviation, layout.deviation + shape.observations);
                        return state.buffer;
                    },
                    evaluateZeroAction: async () => {
                        event("zero-action");
                        return 1;
                    },
                    evaluate: async (index) => {
                        event(`evaluate:${index}`);
                        return {
                            episodeReward: index,
                            rewardPerStep: index,
                            meanEpisodeLength: 7,
                            fallShare: 0.25,
                            lateralBoundShare: 0.25,
                            timeLimitShare: 0.5,
                            losses: { loss: 2 },
                        };
                    },
                    synchronize: async () => {
                        await Promise.resolve();
                        event("synchronize");
                        time += 1000;
                    },
                    dispose: () => event("dispose"),
                };
            },
        });
        const reset = (epoch: number) => `reset:${(3 + Math.imul(epoch, 0x9e3779b9)) >>> 0}`;
        expect(events).toEqual([
            "now",
            "reset",
            "zero-action",
            "now",
            "now",
            "evaluate:0",
            "synchronize",
            "now",
            ...(checkpointEvery === undefined
                ? ["now", "rollout", "learn", "now", "losses", "drain", reset(1)]
                : []),
            ...(checkpointEvery === undefined ? [2, 3] : [1, 2, 3]).flatMap((epoch) => [
                "now",
                "rollout",
                "learn",
                "now",
                "now",
                "drain",
                reset(epoch),
                "checkpoint",
                "now",
                `evaluate:${checkpointEvery === undefined ? epoch - 1 : epoch}`,
                "synchronize",
                "now",
            ]),
            "dispose",
        ]);
        const bytes = new Uint8Array(await Bun.file(join(out, "train.slrl")).arrayBuffer());
        expect(parseHeader(bytes)).toEqual({ ...header, complete: true });
        expect(bytes.subarray(HEADER_BYTES)).toEqual(Uint8Array.of(1, 2, 3));
        expect(await Bun.file(join(out, "checkpoint-0.bin")).exists()).toBe(false);
        const metadata = await Bun.file(join(out, "checkpoint-8.json")).json();
        expect(Object.hasOwn(metadata, "forwardReward")).toBe(forwardReward !== undefined);
        expect((await loadPolicy(join(out, "checkpoint-8.bin"))).forwardReward).toEqual(
            forwardReward,
        );
        await loadPolicy(join(out, "checkpoint-12.bin"));
        const rows = async (name: string) =>
            (await Bun.file(join(out, name)).text())
                .trim()
                .split("\n")
                .map((line) => JSON.parse(line));
        const evaluations = await rows("evaluations.jsonl");
        for (const row of evaluations) {
            expect(row).toMatchObject({
                zeroActionEpisodeReward: 1,
                meanEpisodeLength: 7,
                fallShare: 0.25,
                lateralBoundShare: 0.25,
                timeLimitShare: 0.5,
            });
        }
        expect(evaluations.map(({ steps, wallSeconds }) => [steps, wallSeconds])).toEqual(
            checkpointEvery === undefined
                ? [
                      [0, 1],
                      [8, 2.02],
                      [12, 3.03],
                  ]
                : [
                      [0, 1],
                      [4, 2.01],
                      [8, 3.02],
                      [12, 4.03],
                  ],
        );
        expect(await Bun.file(join(out, "checkpoint-4.bin")).exists()).toBe(
            checkpointEvery !== undefined,
        );
        expect((await rows("metrics.jsonl")).map(({ loss }) => loss)).toEqual(
            checkpointEvery === undefined ? [1, 2, 2] : [2, 2, 2],
        );
        expect((await rows("metrics.jsonl")).at(-1)).toMatchObject({
            "eval/zero_action_episode_reward": 1,
            "eval/mean_episode_length": 7,
            "eval/fall_share": 0.25,
            "eval/lateral_bound_share": 0.25,
            "eval/time_limit_share": 0.5,
        });
        expect(warn.mock.calls).toEqual([
            ["Warning: evaluation 0 at 0 steps returned 0, below zero-action return 1"],
        ]);
        expect(JSON.parse(log.mock.calls.at(-1)?.[0])).toEqual({
            firstThreshold: evaluations[1],
            endSteps: 12,
            wallSeconds: checkpointEvery === undefined ? 3.03 : 4.03,
        });
    } finally {
        warn.mockRestore();
        log.mockRestore();
        clock.mockRestore();
        await rm(out, { recursive: true, force: true });
    }
}

test.each([undefined, { lateralBound: 0.72 }])(
    "train owns evaluation timing and file formats (forward: %j)",
    (forwardReward) => checkTrainingBackend(forwardReward),
);

test("step-based checkpoints evaluate without moving training resets", () =>
    checkTrainingBackend(undefined, 3));
