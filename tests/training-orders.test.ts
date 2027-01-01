import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadPolicy } from "../src/cpu-policy";
import { encodeCheckpoint, initialPPOState } from "../src/initial-checkpoint";
import { HEADER_BYTES, parseHeader } from "../src/record";
import { CARTPOLE } from "../src/task";
import { train } from "../src/train";
import type { TrainingBackend } from "../src/training-backend";
import { random } from "./random";
import { taskHeader } from "./record-fixture";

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
const samples = 4;
/** Go1's race curriculum: what an evaluation at a target raises it to. */
const raised = (target: number, speed: number) =>
    speed >= target - 0.25 ? Math.min(5.56, target + 0.25) : target;

interface Plan {
    iterations: number;
    updatesPerReset: number;
    resetsPerEval: number;
    checkpointEvery?: number;
    snapshotEvery?: number;
    wallCap?: number;
    race: boolean;
    target: number;
    speeds: number[];
    /** Milliseconds of each call. */
    cost: number;
    /** The backend call that throws. */
    failAt?: number;
    /** Answers in place of the backend's own. */
    wrong?: Partial<TrainingBackend>;
}

let root: string;
let time = 0;
let log: ReturnType<typeof spyOn<Console, "log">>;
const quiet: { mockRestore(): void }[] = [];
beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "training-orders-"));
    time = 0;
    log = spyOn(console, "log").mockImplementation(() => {});
    quiet.push(
        log,
        spyOn(console, "warn").mockImplementation(() => {}),
        spyOn(performance, "now").mockImplementation(() => time),
    );
});
afterEach(() => {
    for (const spy of quiet.splice(0)) spy.mockRestore();
    rmSync(root, { recursive: true, force: true });
});

const broken = new Error("the device was lost");

async function run(plan: Plan, out: string) {
    const seen = {
        created: 0,
        disposed: 0,
        updates: 0,
        /** Updates whose frames no drain has taken, which an environment reset would overwrite. */
        pending: [] as number[],
        resets: [] as number[],
        starts: [] as number[],
        target: plan.target,
    };
    let calls = 0;
    const call = () => {
        expect(seen.disposed).toBe(0);
        time += plan.cost;
        if (calls++ === plan.failAt) throw broken;
    };
    const baseline = () => ({ episodeReward: 1, forwardSpeed: -seen.target });
    const backend: TrainingBackend = {
        description: {},
        recordHeader: taskHeader("cartpole", 2, "ppo"),
        reset: call,
        rollout() {
            seen.starts.push(time);
            call();
            seen.pending.push(seen.updates + 1);
        },
        async learn() {
            call();
            seen.updates++;
        },
        async losses() {
            call();
            // Long enough for the cap to pass after an update chose not to evaluate.
            time += 6 * plan.cost;
            return { loss: seen.updates };
        },
        async drain() {
            call();
            return Uint8Array.from(seen.pending.splice(0));
        },
        resetEnvironment() {
            call();
            expect(seen.pending).toEqual([]);
            seen.resets.push(seen.updates);
        },
        async checkpoint() {
            call();
            const state = initialPPOState(shape, 0);
            state.weights[0] = seen.updates;
            return encodeCheckpoint(shape, state);
        },
        async evaluateZeroAction() {
            call();
            return plan.race ? baseline() : 1;
        },
        async evaluate(index) {
            call();
            return {
                ...(plan.race ? { forwardSpeed: plan.speeds[index] ?? 0 } : {}),
                episodeReward: 2,
                rewardPerStep: 1,
                meanEpisodeLength: 1,
                fallShare: 0,
                lateralBoundShare: 0,
                timeLimitShare: 1,
                losses: { loss: seen.updates },
            };
        },
        setRaceTarget(target) {
            call();
            seen.target = target;
        },
        synchronize: async () => call(),
        dispose: () => void seen.disposed++,
        ...plan.wrong,
    };
    const { iterations, updatesPerReset, resetsPerEval } = plan;
    const schedule = {
        shape,
        worlds: 2,
        iterations,
        requestedSteps: 0,
        updatesPerReset,
        resetsPerEval,
    };
    log.mockClear();
    const error = await train(0, out, undefined, CARTPOLE, iterations, schedule, {
        taskName: plan.race ? "go1" : "cartpole",
        create() {
            seen.created++;
            return backend;
        },
        ...(plan.race ? { forwardReward: { race: { target: plan.target, start: 0.5 } } } : {}),
        checkpointEvery: plan.checkpointEvery,
        snapshotEvery: plan.snapshotEvery,
        wallCap: plan.wallCap,
    }).then(
        () => undefined,
        (error) => error,
    );
    const rows = (name: string) =>
        readFileSync(join(out, name), "utf8")
            .split("\n")
            .filter(Boolean)
            .map((line) => JSON.parse(line));
    const record = readFileSync(join(out, "train.slrl"));
    const checkpoints = new Map(
        await Promise.all(
            readdirSync(out)
                .filter((name) => name.endsWith(".bin"))
                .map(async (name) => {
                    const policy = await loadPolicy(join(out, name));
                    return [Number(name.slice(11, -4)), policy] as const;
                }),
        ),
    );
    return {
        seen,
        error,
        calls,
        complete: parseHeader(record).complete,
        frames: [...record.subarray(HEADER_BYTES)],
        evaluations: rows("evaluations.jsonl"),
        metrics: rows("metrics.jsonl"),
        checkpoints,
        printed: log.mock.calls.map(([line]) => JSON.parse(line)),
    };
}

/** Steps crossing a multiple of `every`, each at the end of its update. */
const crossings = (updates: number, every: number) =>
    Array.from({ length: updates }, (_, i) => (i + 1) * samples).filter(
        (steps) => Math.floor(steps / every) > Math.floor((steps - samples) / every),
    );
const multiples = (limit: number, of: number) =>
    Array.from({ length: Math.floor(limit / of) }, (_, i) => (i + 1) * of);

function planned(seed: number): Plan {
    const draw = random(seed);
    const race = draw(2) === 0;
    // Half the racers stop gaining, which is a plateau.
    const stalls = draw(2) === 0;
    // Some start a step from the curriculum's cap, fast enough to reach it.
    const [target, fast] = draw(3) ? [0.5, 1] : [5.2, 12];
    return {
        iterations: 1 + draw(12),
        updatesPerReset: 1 + draw(3),
        resetsPerEval: 1 + draw(3),
        checkpointEvery: draw(2) ? 1 + draw(14) : undefined,
        snapshotEvery: draw(2) ? 1 + draw(14) : undefined,
        wallCap: draw(2) ? (20 + draw(600)) / 1000 : undefined,
        race,
        target,
        speeds: Array.from(
            { length: 14 },
            (_, i) => (stalls ? Math.min(i, 2) / 2 : (i * draw(4)) / 8) * fast,
        ),
        cost: 1 + draw(3),
    };
}

test("whatever its schedule, a run keeps every frame, checkpoint and evaluation it owes", async () => {
    const reached = {
        topped: 0,
        capped: 0,
        late: 0,
        plateau: 0,
        raised: 0,
        snapshots: 0,
        limit: 0,
    };
    for (let seed = 0; seed < 150; seed++) {
        const plan = planned(seed);
        const { iterations, updatesPerReset, resetsPerEval, race, wallCap } = plan;
        const began = time;
        const got = await run(plan, join(root, `${seed}`));
        const { seen, evaluations, metrics, checkpoints, printed } = got;
        expect(got.error).toBeUndefined();
        expect({ created: seen.created, disposed: seen.disposed, complete: got.complete }).toEqual({
            created: 1,
            disposed: 1,
            complete: true,
        });
        const { updates } = seen;
        const end = updates * samples;
        const summary = printed.at(-1);
        expect(summary.endSteps).toBe(end);
        // It stops early only for the cap or a plateau, and starts no update past the cap.
        const reason = summary.stopReason ?? "iteration-limit";
        if (reason === "iteration-limit") expect(updates).toBe(iterations);
        else expect(wallCap).toBeDefined();
        for (const start of seen.starts)
            expect((start - began) / 1000).toBeLessThan(wallCap ?? Infinity);

        expect(got.frames).toEqual(Array.from({ length: updates }, (_, i) => i + 1));
        expect(seen.resets).toEqual(multiples(updates, updatesPerReset));
        expect(metrics.map(({ steps }) => steps)).toEqual(multiples(end, samples));

        const due = plan.checkpointEvery
            ? crossings(updates, plan.checkpointEvery)
            : multiples(end, updatesPerReset * resetsPerEval * samples);
        const steps = evaluations.map(({ steps }) => steps);
        expect(steps).toEqual([...new Set([0, ...due, end])]);
        expect(evaluations.map(({ index }) => index)).toEqual(steps.map((_, i) => i));
        const { configuration } = printed[0];
        const limit = configuration.evaluationLimit ?? configuration.numEvals;
        expect(steps.length).toBeLessThanOrEqual(limit);
        reached.limit += Number(steps.length === limit);

        // The metrics hold each evaluation but one made after its own update's row.
        const scored = metrics.filter((row) => "eval/episode_reward" in row);
        const late = steps.at(-1) !== 0 && scored.at(-1)?.steps !== steps.at(-1);
        expect(scored.map(({ steps }) => steps)).toEqual(steps.slice(1, late ? -1 : undefined));

        const snapshots = plan.snapshotEvery ? crossings(updates, plan.snapshotEvery) : [];
        expect([...checkpoints.keys()].toSorted((a, b) => a - b)).toEqual(
            [...new Set([...steps.slice(1), ...snapshots])].toSorted((a, b) => a - b),
        );
        let target = plan.target;
        for (const [i, evaluation] of evaluations.entries()) {
            if (!race) {
                expect(evaluation.target).toBeUndefined();
                continue;
            }
            expect(evaluation.target).toBe(target);
            expect(evaluation.zeroActionForwardSpeed).toBe(-target);
            // A snapshot after this evaluation trains on the target it raised.
            const next = i + 1 < evaluations.length ? raised(target, plan.speeds[i]) : target;
            for (const [at, policy] of checkpoints)
                if (at === evaluation.steps)
                    expect(policy.forwardReward?.race).toEqual({ target, start: 0.5 });
                else if (at > evaluation.steps && at < steps[i + 1])
                    expect(policy.forwardReward?.race).toEqual({ target: next, start: 0.5 });
            reached.raised += Number(next > target);
            reached.topped += Number(next > target && next === 5.56);
            target = next;
        }
        for (const [at, policy] of checkpoints) expect(policy.values[0]).toBe(at / samples);
        reached.capped += Number(reason === "wall-cap");
        reached.plateau += Number(reason === "plateau");
        reached.late += Number(late);
        reached.snapshots += snapshots.length;
    }
    for (const [path, count] of Object.entries(reached))
        expect([path, count > 5]).toEqual([path, true]);
}, 20_000);

test("a run that fails anywhere releases its backend and leaves a record marked incomplete", async () => {
    for (let seed = 0; seed < 60; seed++) {
        const plan = planned(seed);
        const whole = await run(plan, join(root, `whole-${seed}`));
        const failAt = random(seed + 1000)(whole.calls);
        time = 0;
        const got = await run({ ...plan, wallCap: undefined, failAt }, join(root, `${seed}`));
        // Without its cap the run is longer, so the call is always reached.
        expect(got.error).toBe(broken);
        expect(got.seen.disposed).toBe(1);
        expect(got.complete).toBe(false);
        expect(got.frames).toEqual(Array.from({ length: got.frames.length }, (_, i) => i + 1));
        for (const { steps } of got.evaluations.slice(1))
            expect(got.checkpoints.has(steps)).toBe(true);
    }
}, 20_000);

test("a run stops at an answer it could not score or save", async () => {
    const sound = {
        episodeReward: 2,
        rewardPerStep: 1,
        meanEpisodeLength: 1,
        fallShare: 0,
        lateralBoundShare: 0,
        timeLimitShare: 1,
        losses: {},
    };
    for (const [wrong, message] of [
        [{ evaluateZeroAction: async () => NaN }, "Non-finite zero-action episode reward"],
        [{ evaluateZeroAction: async () => 1 }, "Race requires finite zero-action forward speed"],
        [{ evaluate: async () => sound }, "Race requires finite evaluated forward speed"],
        [
            { evaluate: async () => ({ ...sound, forwardSpeed: 1, rewardPerStep: NaN }) },
            "Non-finite evaluation rewardPerStep; refusing to report evaluation reward",
        ],
        [{ checkpoint: async () => new ArrayBuffer(8) }, "Invalid checkpoint size"],
    ] as [Partial<TrainingBackend>, string][]) {
        const plan = { ...planned(1), race: true, wallCap: undefined, wrong };
        const got = await run(plan, join(root, message));
        expect(got.error).toEqual(new Error(message));
        expect({ disposed: got.seen.disposed, complete: got.complete }).toEqual({
            disposed: 1,
            complete: false,
        });
        expect(got.checkpoints.size).toBe(0);
    }
});

test("a directory that holds a run is refused before a backend is made, and kept", async () => {
    const plan = { ...planned(1), wallCap: undefined };
    for (const name of ["train.slrl", "evaluations.jsonl", "metrics.jsonl"]) {
        const out = join(root, name);
        await Bun.write(join(out, name), "kept");
        let made = false;
        const create = () => {
            made = true;
            throw broken;
        };
        const schedule = { ...plan, shape, worlds: 2, requestedSteps: 0 };
        const options = { taskName: "cartpole", create };
        await expect(train(0, out, undefined, CARTPOLE, 1, schedule, options)).rejects.toThrow(
            new Error(`${out} already holds a run`),
        );
        expect(made).toBe(false);
        expect(readdirSync(out)).toEqual([name]);
        expect(await Bun.file(join(out, name)).text()).toBe("kept");
    }
    // A backend that could not start leaves nothing in the way of the next try.
    const out = join(root, "retry");
    const schedule = { ...plan, shape, worlds: 2, requestedSteps: 0 };
    const create = () => {
        throw broken;
    };
    const options = { taskName: "cartpole", create };
    await expect(train(0, out, undefined, CARTPOLE, 1, schedule, options)).rejects.toBe(broken);
    expect(existsSync(join(out, "train.slrl"))).toBe(false);
    expect((await run(plan, out)).complete).toBe(true);
});

test("a backend whose run cannot be recorded, or that cannot race, is released", async () => {
    for (const [change, race, message] of [
        [
            { recordHeader: { ...taskHeader("cartpole", 2), policy: "x".repeat(256) } },
            false,
            "Record header too large",
        ],
        [{}, true, "Backend does not support race reward"],
    ] as const) {
        let disposed = 0;
        const backend = {
            description: {},
            recordHeader: taskHeader("cartpole", 2),
            ...change,
            dispose: () => void disposed++,
        } as unknown as TrainingBackend;
        const schedule = { ...planned(1), shape, worlds: 2, requestedSteps: 0 };
        await expect(
            train(0, join(root, message), undefined, CARTPOLE, 1, schedule, {
                taskName: race ? "go1" : "cartpole",
                create: () => backend,
                ...(race ? { forwardReward: { race: { target: 1, start: 1 } } } : {}),
            }),
        ).rejects.toThrow(new Error(message));
        expect(disposed).toBe(1);
    }
});
