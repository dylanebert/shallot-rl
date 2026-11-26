import { expect, test } from "bun:test";
import { createApp, GlobalTransform } from "@dylanebert/shallot";
import { getMassData, StandardPhysicsPlugin } from "@dylanebert/shallot/standard/physics";
import { BerkeleyHumanoidPlugin, Op3Plugin, op3Model } from "@dylanebert/shallot-gpu-physics";
import { ANT_PPO_SHAPE } from "../src/ant-task";
import { BERKELEY_RESULT, BERKELEY_TASK } from "../src/berkeley-task";
import type { RunnerPolicy } from "../src/cpu-policy";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import {
    controlStandardBerkeley,
    controlStandardOp3,
    runStandardAnt,
    runStandardBerkeley,
    runStandardGo1,
    runStandardOp3,
    spawnStandardBerkeley,
    spawnStandardOp3,
} from "../src/index";
import { OP3_ACTIONS, OP3_FRAME, OP3_RESULT, op3Task } from "../src/op3-task";

function zeroPolicy(actions: number, scale: number): RunnerPolicy {
    const zero = new Float32Array(actions);
    return { actions: () => zero, scale };
}

// SHA-256 of concatenated record bytes: one episode, seed 42, zero actions.
// Go1 and Berkeley use the full Menagerie collision geometry at d1f9ccf;
// the OP3 and Ant records still match 88aa78a.
for (const [run, policy, frames, golden] of [
    [
        runStandardGo1,
        zeroPolicy(12, 1),
        1200,
        "17c45f388603dcf225875dbf1a6f6352de01c5a56ea7c5e146bde0e8c21d2929",
    ],
    [
        runStandardOp3,
        zeroPolicy(OP3_ACTIONS, 1.83),
        1623,
        "5aa4e836d3b00b81d5a5cb5172f90f927770717cab21607b0a2bf52f6f12786d",
    ],
    [
        runStandardBerkeley,
        zeroPolicy(BERKELEY_TASK.joints.length, 1),
        1200,
        "c4ae770a92a9a45ad1ae6fabad4111a04337c2d818e14d84438618e59315b6ca",
    ],
    [
        runStandardAnt,
        zeroPolicy(ANT_PPO_SHAPE.actions, 0.585),
        2295,
        "900febe0adacf5f2b73e02325889cabceeb6169af60c2d2f00ba0ec3431285a1",
    ],
] as const) {
    test(`${run.name} is a root export and preserves its default seeded record`, async () => {
        const digest = new Bun.CryptoHasher("sha256");
        let count = 0;
        await run(policy, 1, 42, (frame) => {
            digest.update(frame);
            count++;
        });
        expect(count).toBe(frames);
        expect(digest.digest("hex")).toBe(golden);
    });
}

const command = [0.75, -0.375, 0.125] as const;
const go1 = GO1_RESULT_LAYOUT;
const berkeley = BERKELEY_RESULT;
for (const [run, policy, stride, observations, offset] of [
    [
        runStandardGo1,
        zeroPolicy(12, 1),
        go1.stride,
        [go1.observation, go1.finalObservation, go1.valueObservation, go1.finalValueObservation],
        go1.observations - 3,
    ],
    [
        runStandardBerkeley,
        zeroPolicy(BERKELEY_TASK.joints.length, 1),
        berkeley.stride,
        [
            berkeley.observation,
            berkeley.finalObservation,
            berkeley.valueObservation,
            berkeley.finalValueObservation,
        ],
        9,
    ],
] as const) {
    test(`${run.name} holds the command in every recorded observation`, async () => {
        let count = 0;
        await run(
            policy,
            1,
            42,
            (frame) => {
                const words = new Float32Array(
                    frame.buffer,
                    frame.byteOffset,
                    frame.byteLength / 4,
                );
                for (const observation of observations) {
                    // Go1 and Berkeley do not add noise to command entries.
                    const start = words.length - stride + observation + offset;
                    expect(Array.from(words.subarray(start, start + 3))).toEqual([...command]);
                }
                count++;
            },
            false,
            command,
        );
        expect(count).toBeGreaterThan(0);
    });
}

test("runStandardOp3 holds the command within training noise and rolls zero-padded history", async () => {
    const policy = zeroPolicy(OP3_ACTIONS, 1.83);
    const task = op3Task(policy.scale);
    const layout = OP3_RESULT;
    const zero = [0, 0, 0];
    let previous: number[][] | undefined;
    let count = 0;
    const expectNoisyCommand = (entries: number[]) => {
        expect(entries).not.toEqual([...command]);
        for (const [i, value] of entries.entries()) {
            const noise = task.noise * task.reward.commandUnits[i];
            expect(value).toBeGreaterThanOrEqual(Math.fround(command[i] - noise));
            expect(value).toBeLessThanOrEqual(Math.fround(command[i] + noise));
        }
    };
    await runStandardOp3(
        policy,
        1,
        42,
        (frame) => {
            const words = new Float32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
            const flags = new Uint32Array(frame.buffer, frame.byteOffset, words.length);
            const base = words.length - layout.stride;
            const history = (observation: number) =>
                [0, 1, 2].map((i) => {
                    const start = base + observation + i * OP3_FRAME + 6;
                    return Array.from(words.subarray(start, start + 3));
                });
            const final = history(layout.finalObservation);
            expectNoisyCommand(final[0]);
            if (previous) expect(final.slice(1)).toEqual(previous.slice(0, 2));
            else {
                expectNoisyCommand(final[1]);
                expect(final[2]).toEqual(zero);
            }
            const live = history(layout.observation);
            if (flags[base + layout.terminated] || flags[base + layout.truncated]) {
                expectNoisyCommand(live[0]);
                expect(live.slice(1)).toEqual([zero, zero]);
            } else expect(live).toEqual(final);
            previous = live;
            count++;
        },
        false,
        command,
    );
    expect(count).toBeGreaterThan(0);
});

test("Berkeley can suppress pushes without changing observations through the first push action", async () => {
    const maxPushSteps = Math.round(BERKELEY_TASK.pushes.interval[1] / BERKELEY_TASK.dt);
    const run = async (disablePerturbations?: boolean) => {
        const observations: Float32Array[] = [];
        const action = new Float32Array(BERKELEY_TASK.joints.length);
        const policy = {
            ...zeroPolicy(action.length, 1),
            actions: (obs: Float32Array) => {
                observations.push(obs.slice());
                return action;
            },
        };
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [StandardPhysicsPlugin, BerkeleyHumanoidPlugin],
            setup(world) {
                entities = spawnStandardBerkeley(world);
            },
        });
        try {
            const { world } = app;
            const actor = controlStandardBerkeley(world, entities, policy, 1, 0, {
                continuous: true,
                disablePerturbations,
            });
            expect(actor.next().done).toBe(false);
            world.tick();
            actor.next();
            const { linearVelocity: v } = world.storage(GlobalTransform);
            const velocities = () =>
                entities.slice(1).map((e) => [v.x.get(e), v.y.get(e), v.z.get(e)]);
            // The first action includes the initial reset. After that, sample across the
            // controller's action only, before physics can change the velocities.
            for (let step = 1; step <= maxPushSteps; step++) {
                const before = velocities();
                expect(actor.next().done).toBe(false);
                if (disablePerturbations) expect(velocities()).toEqual(before);
                else if (
                    velocities().some((velocity, i) => velocity.some((x, j) => x !== before[i][j]))
                ) {
                    return observations;
                }
                world.tick();
                actor.next();
            }
            return observations;
        } finally {
            app.dispose();
        }
    };
    const baseline = await run();
    expect(baseline.length).toBeLessThanOrEqual(maxPushSteps);
    const unperturbed = await run(true);
    expect(unperturbed.slice(0, baseline.length)).toEqual(baseline);
}, 10_000);

test("a passive Berkeley controller does not push any link", async () => {
    const action = new Float32Array(BERKELEY_TASK.joints.length).fill(1);
    const policy = { ...zeroPolicy(action.length, 1), actions: () => action };
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, BerkeleyHumanoidPlugin],
        setup(world) {
            entities = spawnStandardBerkeley(world);
        },
    });
    try {
        const { world } = app;
        const actor = controlStandardBerkeley(world, entities, policy, 1, 0, {
            continuous: true,
            passiveOnTermination: true,
        });
        const { linearVelocity: v } = world.storage(GlobalTransform);
        const velocities = () => entities.slice(1).map((e) => [v.x.get(e), v.y.get(e), v.z.get(e)]);
        let passive = false;
        let passiveSteps = 0;
        const maxPushSteps = Math.round(BERKELEY_TASK.pushes.interval[1] / BERKELEY_TASK.dt);
        for (let step = 0; step < BERKELEY_TASK.episodeSteps; step++) {
            const before = passive ? velocities() : undefined;
            expect(actor.next().value).toBeUndefined();
            // Compare before ticking physics so contacts and gravity cannot affect the result.
            if (before) {
                expect(velocities()).toEqual(before);
                if (++passiveSteps === maxPushSteps) return;
            }
            world.tick();
            const frame = actor.next().value as Uint8Array;
            const flags = new Uint32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
            passive ||= Boolean(flags[flags.length - berkeley.stride + berkeley.terminated]);
        }
        throw new Error("Did not advance a passive Berkeley for a full push interval");
    } finally {
        app.dispose();
    }
});

test("an OP3 controller releases armature on passive termination", async () => {
    const scale = 1.83;
    const policy = zeroPolicy(OP3_ACTIONS, scale);
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, Op3Plugin],
        setup(world) {
            entities = spawnStandardOp3(world, scale);
            world.destroy(entities[0]);
        },
    });
    try {
        const { world } = app;
        const actor = controlStandardOp3(world, entities, policy, 1, 0, {
            continuous: true,
            passiveOnTermination: true,
        });
        const withArmature = op3Model(scale);
        const withoutArmature = op3Model(scale, false);
        function checkInertia(model: typeof withArmature) {
            for (const [i, body] of model.entries()) {
                const { mass, center, inertia } = getMassData(world, entities[i + 1])!;
                expect(mass).toBeCloseTo(body.mass, 6);
                expect([center.x, center.y, center.z]).toEqual(body.center.map(Math.fround));
                for (const [col, axis] of (["cx", "cy", "cz"] as const).entries()) {
                    for (const [row, component] of (["x", "y", "z"] as const).entries()) {
                        expect(inertia[axis][component]).toBeCloseTo(body.inertia[col][row], 6);
                    }
                }
            }
        }
        for (let step = 1; step <= 180; step++) {
            expect(actor.next().value).toBeUndefined();
            world.tick();
            const frame = actor.next().value as Uint8Array;
            const flags = new Uint32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
            const terminated = flags[flags.length - OP3_RESULT.stride + OP3_RESULT.terminated];
            if (terminated) {
                expect(step).toBeGreaterThan(1);
                checkInertia(withoutArmature);
                return;
            }
            if (step === 1) checkInertia(withArmature);
        }
        throw new Error("OP3 did not terminate");
    } finally {
        app.dispose();
    }
});
