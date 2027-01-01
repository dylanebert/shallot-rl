import { expect, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { CARTPOLE_TASK, CARTPOLE_RESULT_LAYOUT as result } from "../src/cartpole-task";
import { observation, reward } from "./reference";

type Awaitable<T> = T | Promise<T>;

/** Test adapter; returned arrays are host snapshots that survive subsequent calls. */
export interface CartpoleBackend {
    /** Reset task and physics without clearing the uploaded actions. */
    reset(seed: number): Awaitable<void>;
    setActions(actions: Float32Array): Awaitable<void>;
    step(): Awaitable<void>;
    /** Return the completed Result words and the body rows captured before autoreset. */
    stepWithTransition(): Awaitable<{ results: Uint32Array; terminalBodies: Float32Array }>;
    /** Packed Result words, including both observations and the task state. */
    results(): Awaitable<Uint32Array>;
    /** Current body rows, after any same-step autoreset. */
    bodies(): Awaitable<Float32Array>;
    /** From identical default physics states, step the task and bare physics with the given forces. */
    compareForceStep(
        actions: Float32Array,
        forces: Float32Array,
    ): Awaitable<{ taskBodies: Float32Array; referenceBodies: Float32Array }>;
    /** Evaluate supplied body rows without running the physics solver. */
    evaluateBodies(bodies: Float32Array): Awaitable<void>;
    /** Step normally but replace one body word after physics, before task evaluation. */
    stepWithBodyOverride(word: number, value: number): Awaitable<void>;
    dispose(): Awaitable<void>;
}

export type CreateCartpoleBackend = (
    worlds: number,
    options?: { forceReference?: boolean },
) => Awaitable<CartpoleBackend>;

function decode(words: Uint32Array) {
    const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
    const size = CARTPOLE_TASK.observation.size;
    return Array.from({ length: words.length / result.stride }, (_, world) => {
        const base = world * result.stride;
        return {
            observation: floats.subarray(
                base + result.observation,
                base + result.observation + size,
            ),
            finalObservation: floats.subarray(
                base + result.finalObservation,
                base + result.finalObservation + size,
            ),
            reward: floats[base + result.reward],
            terminated: words[base + result.terminated],
            truncated: words[base + result.truncated],
            steps: words[base + result.steps],
        };
    });
}

function closeTo(actual: number, expected: number, label: string) {
    if (!(Math.abs(actual - expected) <= 1e-5))
        throw new Error(`${label}: ${actual} != ${expected}`);
}

export function registerCartpoleTests(name: string, create: CreateCartpoleBackend): void {
    const check = (label: string, run: () => Promise<void>) =>
        test(`${name} ${label}`, run, 10 * TIMEOUT.gpu);
    // Preserve the original 1024-world case and cover the 2048-world training schedule.
    for (const worlds of [1, 1024, 2048]) {
        check(
            `${worlds} worlds: every observation and reward matches float64 Playground reference for 600 steps`,
            async () => {
                const env = await create(worlds);
                let maxObservation = 0,
                    maxReward = 0;
                try {
                    await env.reset(42);
                    const starts = decode(await env.results());
                    for (let step = 1; step <= 600; step++) {
                        const actions = Float32Array.from(
                            { length: worlds },
                            (_, w) =>
                                ((step <= 150 ? 1 : -1) * (w % 2 ? -1 : 1) * ((w % 4) + 1)) / 4,
                        );
                        await env.setActions(actions);
                        const { results, terminalBodies: bodies } = await env.stepWithTransition();
                        const rows = decode(results);
                        for (let w = 0; w < worlds; w++) {
                            const expected = observation(bodies, w);
                            const actual = rows[w].finalObservation;
                            for (let i = 0; i < 5; i++) {
                                maxObservation = Math.max(
                                    maxObservation,
                                    Math.abs(actual[i] - expected[i]),
                                );
                                closeTo(
                                    actual[i],
                                    expected[i],
                                    `observation step=${step} world=${w} lane=${i}`,
                                );
                                if (step < 600)
                                    closeTo(
                                        rows[w].observation[i],
                                        expected[i],
                                        "nonterminal observation",
                                    );
                            }
                            const expectedReward = reward(expected, actions[w]);
                            maxReward = Math.max(
                                maxReward,
                                Math.abs(rows[w].reward - expectedReward),
                            );
                            closeTo(
                                rows[w].reward,
                                expectedReward,
                                `reward step=${step} world=${w}`,
                            );
                            expect(rows[w].terminated).toBe(0);
                            expect(rows[w].truncated).toBe(Number(step === 600));
                            expect(rows[w].steps).toBe(step === 600 ? 0 : step);
                        }
                    }
                    const resetRows = decode(await env.results());
                    const resetBodies = await env.bodies();
                    for (let w = 0; w < worlds; w++) {
                        const expected = observation(resetBodies, w);
                        expect(resetRows[w].observation).not.toEqual(starts[w].observation);
                        for (let i = 0; i < 5; i++)
                            closeTo(
                                resetRows[w].observation[i],
                                expected[i],
                                "autoreset observation",
                            );
                        expect(Math.abs(expected[0])).toBeLessThanOrEqual(0.1);
                        expect(Math.abs(Math.atan2(expected[2], expected[1]))).toBeLessThanOrEqual(
                            0.034,
                        );
                    }
                    await env.step();
                    const next = decode(await env.results());
                    for (const row of next) {
                        expect(row.truncated).toBe(0);
                        expect(row.steps).toBe(1);
                    }
                    console.log({ maxObservation, maxReward });
                } finally {
                    await env.dispose();
                }
            },
        );
    }

    check(
        "seeded device reset repeats across runs, changes with seed, and has task randomization",
        async () => {
            const worlds = 4096;
            const env = await create(worlds);
            try {
                await env.step();
                await env.reset(123);
                const other = await create(worlds);
                try {
                    await other.reset(123);
                    expect(await other.results()).toEqual(await env.results());
                } finally {
                    await other.dispose();
                }
                const firstWords = await env.results();
                const first = decode(firstWords);
                await env.step();
                await env.reset(123);
                expect(await env.results()).toEqual(firstWords);
                await env.reset(124);
                const changedWords = await env.results();
                expect(changedWords).not.toEqual(firstWords);
                const changed = decode(changedWords);
                for (let w = 0; w < worlds; w++)
                    expect(changed[w].observation).not.toEqual(first[w].observation);
                const moments = [0, 0, 0, 0];
                const squares = [0, 0, 0, 0];
                const unique = new Set<string>();
                for (const row of first) {
                    const [x, cosine, sine, vx, omega] = row.observation;
                    const angle = Math.atan2(sine, cosine);
                    expect(Math.abs(x)).toBeLessThanOrEqual(0.1);
                    expect(Math.abs(angle)).toBeLessThanOrEqual(0.034);
                    unique.add(row.observation.join(","));
                    for (const [i, value] of [x, angle, vx, omega].entries()) {
                        moments[i] += value;
                        squares[i] += value * value;
                    }
                    expect(row.reward).toBe(0);
                    expect(row.terminated).toBe(0);
                    expect(row.truncated).toBe(0);
                    expect(row.steps).toBe(0);
                }
                expect(unique.size).toBe(worlds);
                // Distribution checks independently enforce +/- uniform ranges and
                // 0.01*N(0,1) velocities, not a duplicate of the device PRNG.
                for (const [i, variance] of [
                    0.1 ** 2 / 3,
                    0.034 ** 2 / 3,
                    0.01 ** 2,
                    0.01 ** 2,
                ].entries()) {
                    expect(Math.abs(moments[i] / worlds)).toBeLessThan(Math.sqrt(variance) * 0.06);
                    expect(squares[i] / worlds).toBeGreaterThan(variance * 0.9);
                    expect(squares[i] / worlds).toBeLessThan(variance * 1.1);
                }
            } finally {
                await env.dispose();
            }
        },
    );

    check("force scales and clamps actions independently per world", async () => {
        const env = await create(5, { forceReference: true });
        try {
            const { taskBodies, referenceBodies } = await env.compareForceStep(
                new Float32Array([-2, -0.25, 0, 0.5, 2]),
                new Float32Array([-10, -2.5, 0, 5, 10]),
            );
            expect(taskBodies).toEqual(referenceBodies);
        } finally {
            await env.dispose();
        }
    });

    check("hinge observation and reward use angular velocity relative to the cart", async () => {
        const env = await create(1);
        try {
            const bodies = await env.bodies();
            const cart = BODY_LAYOUT.stride;
            const pole = cart * 2;
            bodies[cart + BODY_LAYOUT.angularVelocity + 2] = 0.75;
            bodies[pole + BODY_LAYOUT.angularVelocity + 2] = -1.25;
            // Evaluate directly: the solver would constrain the cart's angular velocity to zero.
            await env.evaluateBodies(bodies);
            const [row] = decode(await env.results());
            const expected = observation(bodies, 0);
            for (let i = 0; i < 5; i++)
                closeTo(row.observation[i], expected[i], "relative hinge observation");
            closeTo(row.reward, reward(expected, 0), "relative hinge reward");
        } finally {
            await env.dispose();
        }
    });

    check("a nonfinite state on the last step is a fall, not a time limit", async () => {
        const env = await create(2);
        try {
            await env.reset(123);
            const bodies = await env.bodies();
            for (let step = 1; step < CARTPOLE_TASK.episodeLength; step++)
                await env.evaluateBodies(bodies);
            await env.stepWithBodyOverride(
                (3 + 2) * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity + 2,
                NaN,
            );
            const rows = decode(await env.results());
            expect(rows.map((r) => [r.terminated, r.truncated])).toEqual([
                [0, 1],
                [1, 0],
            ]);
        } finally {
            await env.dispose();
        }
    });

    check("nonfinite state terminates and resets only the finished world", async () => {
        const env = await create(3);
        try {
            // Poison after physics, immediately before environment evaluation, so
            // the test tests done detection rather than NaN propagation in physics.
            const word = (1 * 3 + 2) * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity + 2;
            for (const value of [Infinity, -Infinity, NaN]) {
                await env.reset(123);
                await env.stepWithBodyOverride(word, value);
                const rows = decode(await env.results());
                expect(rows.map((r) => r.terminated)).toEqual([0, 1, 0]);
                expect(rows.map((r) => r.truncated)).toEqual([0, 0, 0]);
                expect(rows.map((r) => r.steps)).toEqual([1, 0, 1]);
                expect(rows[1].reward).toBe(0);
                expect(rows[1].observation.every(Number.isFinite)).toBe(true);
                expect(Math.abs(rows[1].observation[0])).toBeLessThanOrEqual(0.1);
            }
        } finally {
            await env.dispose();
        }
    });
}
