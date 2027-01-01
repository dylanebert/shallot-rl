import { expect, spyOn, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ANT_PPO_SHAPE } from "../src/ant-task";
import { BERKELEY_TASK, berkeleyTask } from "../src/berkeley-task";
import { recordHeaderFromCounts } from "../src/record";
import { trainCommand } from "../src/train";
import {
    BERKELEY_SCHEDULE,
    GO1_SCHEDULE,
    LEGACY_SCHEDULE,
    op3Schedule,
} from "../src/training-schedule";

for (const [task, observations, actions, schedule] of [
    ["cartpole", 5, 1, LEGACY_SCHEDULE],
    ["humanoid", 67, 21, LEGACY_SCHEDULE],
    ["go1", 48, 12, GO1_SCHEDULE],
] as const) {
    test(`train command selects ${task}'s schedule and dimensions`, async () => {
        const out = await mkdtemp(join(tmpdir(), "train-command-"));
        try {
            const stop = new Error("stop after backend creation");
            await expect(
                trainCommand(
                    [
                        task,
                        "--seed",
                        "4294967295",
                        "--out",
                        out,
                        "--iterations",
                        "1",
                        "--threshold",
                        "0.5",
                    ],
                    (options) => {
                        expect(options).toEqual({
                            task,
                            seed: 0xffffffff,
                            schedule,
                            shape:
                                "shape" in schedule
                                    ? schedule.shape
                                    : {
                                          observations,
                                          actions,
                                          trajectories: 32768,
                                          minibatches: 32,
                                          epochs: 16,
                                          steps: 30,
                                          policy: [32, 32, 32, 32],
                                          value: [256, 256, 256, 256, 256],
                                      },
                        });
                        throw stop;
                    },
                ),
            ).rejects.toBe(stop);
        } finally {
            await rm(out, { recursive: true, force: true });
        }
    });
}

for (const [task, scale, schedule] of [
    ["go1", 1, GO1_SCHEDULE],
    ["op3", 1.83, op3Schedule(1.83, 1623)],
    ["berkeley-humanoid", 1, BERKELEY_SCHEDULE],
] as const) {
    test(`${task} forward training uses Ant's horizon in body time`, async () => {
        const out = await mkdtemp(join(tmpdir(), "train-forward-"));
        const stop = new Error("stop after backend creation");
        try {
            await expect(
                trainCommand(
                    [
                        task,
                        ...(scale === 1 ? [] : ["--scale", String(scale)]),
                        "--reward",
                        "forward",
                        "--lateral-bound",
                        "0.72",
                        "--out",
                        out,
                    ],
                    (options) => {
                        expect(options.forwardReward).toEqual({ lateralBound: 0.72 });
                        const shape = {
                            ...schedule.shape,
                            discounting: 0.9899 ** (1 / Math.sqrt(scale)),
                            gaeLambda: 0.98305 ** (1 / Math.sqrt(scale)),
                        };
                        expect(options.schedule).toEqual({ ...schedule, shape });
                        expect(options.shape).toEqual(shape);
                        throw stop;
                    },
                ),
            ).rejects.toBe(stop);
        } finally {
            await rm(out, { recursive: true, force: true });
        }
    });
}

for (const [task, scale, schedule] of [
    ["go1", 1, GO1_SCHEDULE],
    ["op3", 1.83, op3Schedule(1.83, 1623)],
    ["berkeley-humanoid", 1, BERKELEY_SCHEDULE],
] as const) {
    test(`${task} race training looks 2 s ahead in body time and prices facing`, async () => {
        const out = await mkdtemp(join(tmpdir(), "train-race-"));
        const stop = new Error("stop after backend creation");
        const flags = scale === 1 ? [] : ["--scale", String(scale)];
        try {
            await expect(
                trainCommand([task, ...flags, "--reward", "race", "--out", out], (options) => {
                    const discounting = 0.9917 ** (1 / Math.sqrt(scale));
                    expect(options.shape).toEqual({ ...schedule.shape, discounting });
                    expect(options.schedule).toEqual({ ...schedule, shape: options.shape });
                    expect(options.forwardReward?.race?.facing).toBe(0.25);
                    throw stop;
                }),
            ).rejects.toBe(stop);
        } finally {
            await rm(out, { recursive: true, force: true });
        }
    });
}

test("Ant training uses the race scale and the body's own time", async () => {
    const out = await mkdtemp(join(tmpdir(), "train-ant-scale-"));
    const stop = new Error("stop after backend creation");
    try {
        await expect(
            trainCommand(["ant", "--scale", "0.585", "--out", out], (options) => {
                const time = Math.sqrt(0.585);
                expect(options.scale).toBe(0.585);
                expect(options.schedule.rewardHorizon).toBe(2295);
                expect(options.schedule.requestedSteps).toBe(50_000_000);
                expect(options.shape.discounting).toBe(ANT_PPO_SHAPE.discounting ** (1 / time));
                expect(options.shape.gaeLambda).toBe(ANT_PPO_SHAPE.gaeLambda ** (1 / time));
                throw stop;
            }),
        ).rejects.toBe(stop);
    } finally {
        await rm(out, { recursive: true, force: true });
    }
});

test("OP3 race scale preserves the learner horizon and experience in body time", async () => {
    const out = await mkdtemp(join(tmpdir(), "train-op3-183-"));
    try {
        const stop = new Error("stop after backend creation");
        await expect(
            trainCommand(["op3", "--scale", "1.83", "--out", out], (options) => {
                expect(options.scale).toBe(1.83);
                expect(options.schedule.rewardHorizon).toBe(1623);
                expect(options.schedule.requestedSteps).toBe(270_554_985);
                expect(options.schedule.iterations).toBe(1710);
                expect(options.shape).toEqual({
                    ...op3Schedule().shape,
                    discounting: 0.97 ** (1 / Math.sqrt(1.83)),
                    gaeLambda: 0.95 ** (1 / Math.sqrt(1.83)),
                });
                throw stop;
            }),
        ).rejects.toBe(stop);
    } finally {
        await rm(out, { recursive: true, force: true });
    }
});

test("a smaller OP3 keeps the native PPO update budget", () => {
    expect(op3Schedule(0.585).iterations).toBe(op3Schedule().iterations);
});

test.each([undefined, GO1_SCHEDULE.iterations + 1])(
    "Go1 plateau training accepts iteration limit %s without the schedule cap",
    async (iterations) => {
        const out = await mkdtemp(join(tmpdir(), "train-plateau-"));
        const log = spyOn(console, "log").mockImplementation(() => {});
        const stop = new Error("stop before rollout");
        try {
            await expect(
                trainCommand(
                    [
                        "go1",
                        "--reward",
                        "race",
                        "--plateau",
                        "--wall-cap",
                        "10",
                        "--checkpoint-every",
                        "1",
                        "--out",
                        out,
                        ...(iterations === undefined ? [] : ["--iterations", String(iterations)]),
                    ],
                    () => ({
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
                        reset() {
                            throw stop;
                        },
                        setRaceTarget() {},
                        rollout() {},
                        resetEnvironment() {},
                        dispose() {},
                        learn: async () => {},
                        losses: async () => ({}),
                        drain: async () => new Uint8Array(),
                        synchronize: async () => {},
                        checkpoint: async () => {
                            throw stop;
                        },
                        evaluate: async () => {
                            throw stop;
                        },
                        evaluateZeroAction: async () => {
                            throw stop;
                        },
                    }),
                ),
            ).rejects.toBe(stop);
            const { configuration } = JSON.parse(log.mock.calls[0]![0]);
            const { trajectories, steps } = GO1_SCHEDULE.shape;
            const samples = trajectories * steps;
            const limit = iterations ?? Math.floor((Number.MAX_SAFE_INTEGER - 2) / samples);
            expect(configuration).toMatchObject({
                iterationLimit: limit,
                evaluationLimit: limit + 1,
                stepLimit: limit * samples,
            });
        } finally {
            log.mockRestore();
            await rm(out, { recursive: true, force: true });
        }
    },
);

test("train command rejects unknown tasks, removed options and invalid flags before backend creation", async () => {
    for (const [args, message] of [
        [["HumanoidRun"], "Expected a training task"],
        [["go1", "--backend", "package"], "Unknown training option"],
        [["go1", "--learner", "package"], "Unknown training option"],
        [["go1", "--out"], "Missing --out value"],
        [["go1", "--seed", "-1"], "Invalid --seed"],
        [["go1", "--seed", "4294967296"], "Seed must fit u32"],
        [["cartpole", "--iterations", "91"], "Iterations must be at most 90"],
        [["go1", "--checkpoint-every", "0"], "Invalid --checkpoint-every"],
        [["go1", "--threshold", "NaN"], "Threshold must be between zero and one"],
        [["go1", "--snapshot-every", "0"], "Invalid --snapshot-every"],
        [["go1", "--scale", "1.83"], "Unknown training option: --scale"],
        [["op3", "--scale", "0"], "Invalid OP3 scale"],
        [["ant", "--reward", "race"], "Unknown training option: --reward"],
        [["go1", "--reward", "walk"], "Expected --reward forward or race"],
        [["go1", "--lateral-bound", "1"], "--lateral-bound requires --reward"],
        [["go1", "--reward", "race", "--lateral-bound", "-1"], "--lateral-bound requires"],
        [["go1", "--reward", "race", "--wall-cap", "9"], "Use --plateau with --reward race"],
        [
            ["go1", "--reward", "forward", "--plateau", "--wall-cap", "9"],
            "Use --plateau with --reward race",
        ],
        [
            ["go1", "--reward", "race", "--plateau", "--wall-cap", "0"],
            "Use --plateau with --reward race",
        ],
    ] as const) {
        await expect(
            trainCommand([...args], () => {
                throw new Error("Unexpected backend creation");
            }),
        ).rejects.toThrow(message);
    }
});

test("Berkeley is pushed on the joystick task and not in the race", () => {
    expect(berkeleyTask({ race: { target: 1, start: 1 } }).pushes.magnitude).toEqual([0, 0]);
    expect(berkeleyTask().pushes).toEqual(BERKELEY_TASK.pushes);
    expect(berkeleyTask({ lateralBound: 1 }).pushes).toEqual(BERKELEY_TASK.pushes);
});
