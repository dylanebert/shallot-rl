import { expect, test } from "bun:test";
import { createApp, GlobalTransform } from "@dylanebert/shallot";
import {
    getMassData,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
} from "@dylanebert/shallot/standard/physics";
import {
    AntPlugin,
    BerkeleyHumanoidPlugin,
    Go1Plugin,
    Op3Plugin,
    releaseBerkeleyHumanoidArmature,
    releaseGo1Armature,
    releaseOp3Armature,
} from "@dylanebert/shallot-gpu-physics";
import {
    berkeleyModel,
    go1Model,
    go1ModelWithoutArmature,
    op3Model,
} from "@dylanebert/shallot-gpu-physics/rows";
import { BERKELEY_RESULT, BERKELEY_TASK } from "../src/berkeley-task";
import type { CPUPolicy, RunnerPolicy } from "../src/cpu-policy";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import { HUMANOID_RESULT, HUMANOID_TASK } from "../src/humanoid-task";
import {
    type ControllerOptions,
    controlStandardAnt,
    controlStandardBerkeley,
    controlStandardGo1,
    controlStandardOp3,
    runStandard,
    runStandardAnt,
    runStandardBerkeley,
    runStandardGo1,
    runStandardOp3,
    spawnStandardAnt,
    spawnStandardBerkeley,
    spawnStandardGo1,
    spawnStandardOp3,
} from "../src/index";
import { OP3_ACTIONS, OP3_RESULT } from "../src/op3-task";
import { hash } from "../src/ppo-reference";
import { runStandardHumanoid } from "../src/standard-humanoid";

const kicks = (actions: number, scale = 1) => ({
    scale,
    actions: (observation: Float32Array) =>
        Float32Array.from({ length: actions }, (_, i) =>
            Math.sign(Math.sin(observation[i] * 9 + i)),
        ),
});

type Record = (frame: Uint8Array) => void;
/** The seed whose first episode is this one's second. */
const following = (seed: number) => (seed ^ hash(0) ^ hash(1)) >>> 0;
const successors: [
    string,
    (episodes: number, seed: number, record: Record) => unknown,
    typeof following,
][] = [
    ["Go1", (n, seed, record) => runStandardGo1(kicks(12), n, seed, record, true), following],
    [
        "OP3",
        (n, seed, record) => runStandardOp3(kicks(OP3_ACTIONS, 1.83), n, seed, record, true),
        following,
    ],
    [
        "Berkeley",
        (n, seed, record) => runStandardBerkeley(kicks(12), n, seed, record, true),
        following,
    ],
    ["Ant", (n, seed, record) => runStandardAnt(kicks(8, 0.585), n, seed, record, true), following],
    [
        "humanoid",
        (n, seed, record) =>
            runStandardHumanoid(kicks(21) as unknown as CPUPolicy, n, seed, record),
        (seed) => seed,
    ],
    [
        "cartpole",
        (n, seed, record) =>
            runStandard(
                { action: (o: Float32Array) => Math.tanh(5 * o[2]) } as unknown as CPUPolicy,
                n,
                seed,
                record,
            ),
        (seed) => seed + 1,
    ],
];
test.each(successors)("a %s episode leaves nothing for the next", async (_, run, next) => {
    const frames = async (episodes: number, seed: number) => {
        const all: Uint8Array[] = [];
        await run(episodes, seed, (frame) => void all.push(frame.slice()));
        return all;
    };
    const both = await frames(2, 7);
    // The humanoid draws nothing, so its second episode is its first again.
    const second = next(7) === 7 ? both.slice(0, both.length / 2) : await frames(1, next(7));
    expect(both.length).toBeGreaterThan(second.length);
    expect(Buffer.concat(both.slice(-second.length)).equals(Buffer.concat(second))).toBe(true);
});

test("a humanoid that breaks on its last step falls, and does not reach the time limit", async () => {
    let step = 0;
    let flags: number[] = [];
    const policy = {
        actions: () =>
            new Float32Array(21).fill(++step === HUMANOID_TASK.episodeLength ? Number.NaN : 0),
    };
    await runStandardHumanoid(policy as unknown as CPUPolicy, 1, 0, (frame) => {
        const result = new Uint32Array(frame.buffer).subarray(-HUMANOID_RESULT.stride);
        flags = [result[HUMANOID_RESULT.terminated], result[HUMANOID_RESULT.truncated]];
    });
    expect(step).toBe(HUMANOID_TASK.episodeLength);
    expect(flags).toEqual([1, 0]);
});

type World = Awaited<ReturnType<typeof createApp>>["world"];

interface Walker {
    actions: number;
    scale: number;
    layout: { stride: number; observation: number; finalObservation: number; terminated: number };
    plugin: typeof Go1Plugin;
    stand: (world: World) => number[];
    release: (world: World, entities: number[]) => void;
    control: typeof controlStandardGo1;
    /** Each link's mass and inertia, with the rotors' share or without. */
    model: (armature: boolean) => {
        mass: number;
        center: readonly number[];
        inertia: readonly (readonly number[])[];
    }[];
}
const walkers: { [name: string]: Walker } = {
    Go1: {
        actions: 12,
        scale: 1,
        layout: GO1_RESULT_LAYOUT,
        plugin: Go1Plugin,
        stand: spawnStandardGo1,
        release: releaseGo1Armature,
        control: controlStandardGo1,
        model: (armature) => (armature ? go1Model() : go1ModelWithoutArmature()),
    },
    OP3: {
        actions: OP3_ACTIONS,
        scale: 1.83,
        layout: OP3_RESULT,
        plugin: Op3Plugin,
        stand: (world) => spawnStandardOp3(world, 1.83),
        release: (world, entities) => releaseOp3Armature(world, entities, 1.83),
        control: controlStandardOp3,
        model: (armature) => op3Model(1.83, armature),
    },
    Berkeley: {
        actions: 12,
        scale: 1,
        layout: BERKELEY_RESULT,
        plugin: BerkeleyHumanoidPlugin,
        stand: spawnStandardBerkeley,
        release: releaseBerkeleyHumanoidArmature,
        control: controlStandardBerkeley,
        model: (armature) => berkeleyModel(undefined, undefined, undefined, armature),
    },
};

/** Steps a controller in a World it does not own, as a race does. */
async function drive(
    { plugin, stand, control, layout }: Walker,
    policy: RunnerPolicy,
    options: ControllerOptions,
    each: (
        phase: "acted" | "scored",
        state: {
            world: World;
            entities: number[];
            terminated: boolean;
            result: Float32Array;
        },
    ) => boolean | undefined,
) {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, plugin],
        setup(world) {
            // As the runners do: one body is too little work to share.
            world.resource(PhysicsWorldDefinition).workerCount = 0;
            entities = stand(world);
        },
    });
    try {
        const { world } = app;
        const actor = control(world, entities, policy, 1, 0, { continuous: true, ...options });
        let result: Float32Array = new Float32Array(layout.stride);
        let terminated = false;
        for (;;) {
            expect(actor.next()).toEqual({ done: false, value: undefined });
            if (each("acted", { world, entities, terminated, result })) return;
            world.tick();
            const frame = actor.next().value as Uint8Array;
            result = new Float32Array(frame.buffer as ArrayBuffer).subarray(-layout.stride);
            terminated = new Uint32Array(frame.buffer).at(layout.terminated - layout.stride) !== 0;
            if (each("scored", { world, entities, terminated, result })) return;
        }
    } finally {
        app.dispose();
    }
}

test.each(Object.entries(walkers))(
    "a continuous %s keeps showing its policy the body it has after a fall",
    async (_, walker) => {
        const { layout, actions, scale } = walker;
        const act = kicks(actions, scale).actions;
        let seen: Float32Array | undefined;
        let falls = 0;
        let frames = 0;
        const policy = {
            scale,
            actions(observation: Float32Array) {
                if (seen) expect(observation).toEqual(seen);
                return act(observation);
            },
        };
        await drive(walker, policy, {}, (phase, { result, terminated }) => {
            if (phase === "acted") return;
            seen = result
                .slice(layout.finalObservation)
                .slice(0, seen?.length ?? layout.finalObservation);
            falls += Number(terminated);
            return ++frames === 200;
        });
        expect(falls).toBeGreaterThan(0);
    },
);

test.each(Object.entries(walkers))(
    "a %s made passive by its fall is undriven, without rotor inertia, and asks its policy nothing",
    async (_, walker) => {
        const { actions, scale, model } = walker;
        const act = kicks(actions, scale).actions;
        let asked = 0;
        let passive = 0;
        let atFall = 0;
        const policy = {
            scale,
            actions(observation: Float32Array) {
                asked++;
                return act(observation);
            },
        };
        const options = { passiveOnTermination: true };
        await drive(walker, policy, options, (phase, { world, entities, terminated }) => {
            if (phase === "acted") return;
            if (!passive && terminated) atFall = asked;
            if (passive || terminated) passive++;
            for (const [i, body] of model(!passive).entries()) {
                const { mass, center, inertia } = getMassData(world, entities[i + 1])!;
                expect(mass).toBeCloseTo(body.mass, 5);
                expect([center.x, center.y, center.z]).toEqual(body.center.map(Math.fround));
                for (const [col, axis] of (["cx", "cy", "cz"] as const).entries())
                    for (const [row, lane] of (["x", "y", "z"] as const).entries())
                        expect(inertia[axis][lane]).toBeCloseTo(body.inertia[col][row], 6);
            }
            return passive === 30;
        });
        expect(atFall).toBeGreaterThan(1);
        expect(asked).toBe(atFall);
    },
);

const pushSteps = Math.round(BERKELEY_TASK.pushes.interval[1] / BERKELEY_TASK.dt);
const velocities = (world: World, entities: number[]): number[] => {
    const { linearVelocity: v } = world.storage(GlobalTransform);
    return entities.slice(1).flatMap((e) => [v.x.get(e), v.y.get(e), v.z.get(e)]);
};

test("Berkeley can suppress pushes without changing observations through the first push action", async () => {
    const run = async (disablePerturbations?: boolean) => {
        const observations: Float32Array[] = [];
        const policy = {
            scale: 1,
            actions(observation: Float32Array) {
                observations.push(observation.slice());
                return new Float32Array(12);
            },
        };
        let before: number[] | undefined;
        let steps = 0;
        // Sampled across the controller's action alone, before physics changes a velocity.
        await drive(walkers.Berkeley, policy, { disablePerturbations }, (phase, state) => {
            const now = velocities(state.world, state.entities);
            if (phase === "scored") before = now;
            else if (before) {
                if (disablePerturbations) expect(now).toEqual(before);
                else if (now.some((x, i) => x !== before![i])) return true;
                return ++steps === pushSteps;
            }
        });
        return observations;
    };
    const pushed = await run();
    expect(pushed.length).toBeLessThanOrEqual(pushSteps);
    expect((await run(true)).slice(0, pushed.length)).toEqual(pushed);
});

test.each(Object.entries(walkers))(
    "a passive %s moves as one no controller holds",
    async (_, walker) => {
        const policy = kicks(walker.actions, walker.scale);
        const poses = (world: World, entities: number[]) => {
            const { translation: p, rotation: q } = world.storage(GlobalTransform);
            return entities.map((e) => [p.x, p.y, p.z, q.x, q.y, q.z, q.w].map((x) => x.get(e)));
        };
        // A Berkeley would be pushed within its longest interval, were it still driven.
        const limp = walker === walkers.Berkeley ? pushSteps : 60;
        let passive = -1;
        let held: number[][] = [];
        await drive(walker, policy, { passiveOnTermination: true }, (phase, state) => {
            if (phase === "scored" && (passive >= 0 || state.terminated)) passive++;
            if (passive < limp) return;
            held = poses(state.world, state.entities);
            return true;
        });
        let free: number[][] = [];
        await drive(walker, policy, {}, (phase, { world, entities, terminated }) => {
            if (phase === "acted" || !terminated) return;
            walker.release(world, entities);
            for (let i = 0; i < limp; i++) world.tick();
            free = poses(world, entities);
            return true;
        });
        expect(held).toEqual(free);
    },
);

test("Ant turns its sampled pose to the heading and stands at the point", async () => {
    const at = async (heading: number) => {
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [StandardPhysicsPlugin, AntPlugin],
            setup(world) {
                entities = spawnStandardAnt(world, 0.585);
            },
        });
        try {
            const options = { continuous: true, heading, point: [3, -2] as const };
            const policy = { scale: 0.585, actions: () => new Float32Array(8) };
            controlStandardAnt(app.world, entities, policy, 1, 5, options).next();
            const { translation: p, rotation: q } = app.world.storage(GlobalTransform);
            const e = entities[1];
            const [x, y, z, w] = [q.x.get(e), q.y.get(e), q.z.get(e), q.w.get(e)];
            return {
                heading: Math.atan2(2 * (x * z - y * w), 1 - 2 * (y * y + z * z)),
                place: [p.x.get(e), p.z.get(e)],
                height: p.y.get(e),
            };
        } finally {
            app.dispose();
        }
    };
    const [east, turned] = [await at(0), await at(1.1)];
    expect(east.heading).toBeCloseTo(0, 5);
    expect(turned.heading).toBeCloseTo(1.1, 5);
    expect([east.place, turned.place]).toEqual([
        [3, -2],
        [3, -2],
    ]);
    expect(turned.height).toBe(east.height);
});
