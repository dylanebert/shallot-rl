import { expect, spyOn, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadPolicy } from "../src/cpu-policy";
import type { ForwardReward } from "../src/forward-reward";
import { ppoLayout } from "../src/ppo";
import { HEADER_BYTES, parseHeader, recordHeaderFromCounts } from "../src/record";
import { CARTPOLE } from "../src/task";
import { train, trainCommand } from "../src/train";
import {
    summarizeCourseEpisodes,
    type TrainingBackend,
    type TrainingBackendFactory,
} from "../src/training-backend";
import { GO1_SCHEDULE } from "../src/training-schedule";
import { raceStarts } from "./race-starts";

async function raceTraining(
    speeds: number[],
    wallCap?: number,
    checkpointEvery = 4,
    lossMs = 0,
    snapshotEvery?: number,
) {
    const out = await mkdtemp(join(tmpdir(), "race-training-"));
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
        iterations: 6,
        requestedSteps: 24,
        updatesPerReset: 2,
        resetsPerEval: 1,
    };
    const events: [string, number][] = [];
    const lines: string[] = [];
    let time = 0;
    const clock = spyOn(performance, "now").mockImplementation(() => time);
    const log = spyOn(console, "log").mockImplementation((line: string) => {
        lines.push(line);
    });
    const warn = spyOn(console, "warn").mockImplementation(() => {});
    try {
        const score = (displacement: number, reward: number) =>
            summarizeCourseEpisodes([[displacement, reward]], 8);
        await train(0, out, undefined, CARTPOLE, schedule.iterations, schedule, {
            checkpointEvery,
            snapshotEvery,
            wallCap,
            taskName: "go1",
            forwardReward: { race: { target: 1.39, start: 0.5 } },
            create(options) {
                let target = options.forwardReward!.race!.target;
                let updates = 0;
                return {
                    description: {},
                    recordHeader: recordHeaderFromCounts({
                        resultBytes: 60,
                        actions: 1,
                        bodies: 3,
                        numEnvs: 2,
                        worlds: 2,
                        policy: "ppo",
                        seed: 0,
                    }),
                    reset() {},
                    rollout() {},
                    resetEnvironment() {},
                    dispose() {},
                    learn: async () => {
                        updates++;
                        time += 10;
                    },
                    losses: async () => {
                        time += lossMs;
                        return {};
                    },
                    drain: async () => new Uint8Array(),
                    synchronize: async () => {},
                    setRaceTarget(next) {
                        target = next;
                        events.push(["update", target]);
                    },
                    checkpoint: async () => {
                        events.push(["checkpoint", target]);
                        const layout = ppoLayout(shape);
                        const state = new Float32Array(layout.checkpointEnd + 4);
                        state[0] = updates * target;
                        state.fill(1, layout.deviation, layout.deviation + shape.observations);
                        return state.buffer;
                    },
                    evaluateZeroAction: async () => {
                        events.push(["baseline", target]);
                        return score(-target * 8, target * 10);
                    },
                    evaluate: async (i) => {
                        events.push(["evaluate", target]);
                        return {
                            ...score((speeds[i] ?? 0) * 8, 15),
                            rewardPerStep: 1,
                            meanEpisodeLength: 15,
                            fallShare: 0.25,
                            lateralBoundShare: 0.25,
                            timeLimitShare: 0.5,
                            losses: {},
                        };
                    },
                };
            },
        });
        const evaluations = (await Bun.file(join(out, "evaluations.jsonl")).text())
            .trim()
            .split("\n")
            .map((s) => JSON.parse(s));
        const checkpoints = await Promise.all(
            evaluations.slice(1).map(async ({ steps }) => {
                const path = join(out, `checkpoint-${steps}`);
                return {
                    metadata: await Bun.file(`${path}.json`).json(),
                    policy: await loadPolicy(`${path}.bin`),
                    bytes: await Bun.file(`${path}.bin`).bytes(),
                };
            }),
        );
        const snapshot = Bun.file(join(out, "checkpoint-12.json"));
        return {
            events,
            evaluations,
            checkpoints,
            snapshot: (await snapshot.exists()) ? await snapshot.json() : undefined,
            warningCount: warn.mock.calls.length,
            summary: JSON.parse(lines.at(-1)!),
        };
    } finally {
        clock.mockRestore();
        log.mockRestore();
        warn.mockRestore();
        await rm(out, { recursive: true, force: true });
    }
}

test("snapshots preserve race evaluations, target changes and evaluation checkpoints", async () => {
    const speeds = [0, 1.39, 0, 0];
    const sparse = await raceTraining(speeds, undefined, 8);
    const dense = await raceTraining(speeds, undefined, 8, 0, 4);
    expect(dense.evaluations).toEqual(sparse.evaluations);
    expect(dense.events.filter(([event]) => event !== "checkpoint")).toEqual(
        sparse.events.filter(([event]) => event !== "checkpoint"),
    );
    expect(dense.checkpoints.map(({ bytes }) => bytes)).toEqual(
        sparse.checkpoints.map(({ bytes }) => bytes),
    );
    expect(dense.snapshot.forwardReward.race.target).toBe(sparse.evaluations[2].target);
    expect(dense.snapshot.forwardReward.race.target).toBeGreaterThan(sparse.evaluations[1].target);
});

test("race target rises after evaluation, re-measures the baseline, and labels the trained checkpoint", async () => {
    const reached = 1.39 - 0.25;
    const next = 1.39 + 0.25;
    const { events, evaluations, checkpoints, warningCount } = await raceTraining([0, reached, 0]);
    expect(events.slice(0, 8)).toEqual([
        ["baseline", 1.39],
        ["evaluate", 1.39],
        ["checkpoint", 1.39],
        ["evaluate", 1.39],
        ["update", next],
        ["baseline", next],
        ["checkpoint", next],
        ["evaluate", next],
    ]);
    expect(
        evaluations
            .slice(1, 3)
            .map((e) => [
                e.target,
                e.forwardSpeed,
                e.zeroActionEpisodeReward,
                e.zeroActionForwardSpeed,
            ]),
    ).toEqual([
        [1.39, reached, 1.39 * 10, -1.39],
        [next, 0, next * 10, -next],
    ]);
    // Standard replay scores with the loaded policy's forwardReward, not the JSON directly.
    expect(checkpoints[1].policy.forwardReward).toEqual({
        race: { target: next, start: raceStarts.go1 },
    });
    expect(checkpoints.slice(0, 2).map((c) => c.metadata.forwardReward)).toEqual([
        { race: { target: 1.39, start: 0.5 } },
        { race: { target: next, start: 0.5 } },
    ]);
    expect(warningCount).toBe(5);
});

test("race checkpoints written before weight scaling keep their original weight", async () => {
    const out = await mkdtemp(join(tmpdir(), "race-legacy-checkpoint-"));
    try {
        const shape = GO1_SCHEDULE.shape;
        const layout = ppoLayout(shape);
        const state = new Float32Array(layout.checkpointEnd + 4).fill(1);
        const path = join(out, "checkpoint");
        await Bun.write(`${path}.bin`, state);
        await Bun.write(
            `${path}.json`,
            JSON.stringify({
                format: "shallot-ppo-1",
                bytes: state.byteLength - 16,
                shape,
                forwardReward: { race: { target: 1.39 } },
            }),
        );
        expect((await loadPolicy(path)).forwardReward).toEqual({
            race: { target: 1.39, start: 1.39 },
        });
    } finally {
        await rm(out, { recursive: true, force: true });
    }
});

test("plateau compares three evaluations with the earlier best and only stops after a rise", async () => {
    const stopped = await raceTraining([0.8, 1.39, 1.4, 1.4, 1.4, 1.8], 100);
    expect(stopped.summary).toMatchObject({ stopReason: "plateau", endSteps: 16 });
    expect(stopped.evaluations.map((e) => e.steps)).toEqual([0, 4, 8, 12, 16]);
    const unchanged = await raceTraining(Array(7).fill(1), 100);
    expect(unchanged.summary).toMatchObject({ stopReason: "iteration-limit", endSteps: 24 });
    const improved = await raceTraining([0.8, 1.39, 1.42, 1.4, 1.4, 1.4], 100);
    expect(improved.summary).toMatchObject({ stopReason: "plateau", endSteps: 20 });
});

test.each([
    ["during an update", 0.025, 0],
    ["after the checkpoint decision", 0.04, 6],
] as const)(
    "wall cap checkpoints and evaluates the final update when it expires %s",
    async (_, cap, lossMs) => {
        const stopped = await raceTraining([], cap, 8, lossMs);
        expect(stopped.summary).toMatchObject({ stopReason: "wall-cap", endSteps: 12 });
        expect(stopped.evaluations.map((e) => e.steps)).toEqual([0, 8, 12]);
        expect(stopped.checkpoints).toHaveLength(2);
    },
);

test.each([
    ["go1", [], raceStarts.go1],
    ["op3", ["--scale", "1.83"], raceStarts.op3],
    ["berkeley-humanoid", [], raceStarts.berkeley],
] as const)(
    "train %s --reward race passes the production start to the backend and requires a plateau cap",
    async (body, flags, start) => {
        const out = await mkdtemp(join(tmpdir(), "race-command-"));
        const done = new Error("checked backend options");
        const create: TrainingBackendFactory = (options) => {
            if (body === "go1") expect(options.schedule).toBe(GO1_SCHEDULE);
            expect(options.forwardReward).toEqual({
                lateralBound: 0.72,
                race: { target: start, start },
            });
            throw done;
        };
        try {
            await expect(
                trainCommand([body, ...flags, "--reward", "race", "--plateau"], create),
            ).rejects.toThrow("--wall-cap");
            await expect(
                trainCommand(
                    [
                        body,
                        ...flags,
                        "--reward",
                        "race",
                        "--plateau",
                        "--wall-cap",
                        "10",
                        "--lateral-bound",
                        "0.72",
                        "--out",
                        out,
                    ],
                    create,
                ),
            ).rejects.toThrow(done.message);
        } finally {
            await rm(out, { recursive: true, force: true });
        }
    },
);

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
                        return forwardReward ? { episodeReward: 1, forwardSpeed: -0.1 } : 1;
                    },
                    evaluate: async (index) => {
                        event(`evaluate:${index}`);
                        return {
                            episodeReward: index,
                            rewardPerStep: index,
                            ...(forwardReward ? { forwardSpeed: 0.5 } : {}),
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
                ...(forwardReward ? { forwardSpeed: 0.5, zeroActionForwardSpeed: -0.1 } : {}),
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
