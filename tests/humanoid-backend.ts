import { expect, test } from "bun:test";
import { BODY_LAYOUT, humanoidModel } from "@dylanebert/shallot-gpu-physics";
import { HUMANOID_RESULT as R, HUMANOID_TASK as T } from "../src/humanoid-task";
import rateFixtures from "./fixtures/humanoid-rates.json";
import { humanoidReference } from "./humanoid-reference";

const bodyWords = humanoidModel().bodies.length * BODY_LAYOUT.stride;
const floatView = (words: Uint32Array) =>
    new Float32Array(words.buffer, words.byteOffset, words.length);
const bytes = (rows: Float32Array | Uint32Array) =>
    new Uint8Array(rows.buffer, rows.byteOffset, rows.byteLength);

type Awaitable<T> = T | Promise<T>;

/** An initially reset task. World-major snapshots remain readable after later commands. */
export interface HumanoidBackend {
    adapter?: unknown;
    readBodies(): Awaitable<Float32Array>;
    /** Raw packed HUMANOID_RESULT words (including float bit patterns). */
    readResults(): Awaitable<Uint32Array>;
    reset(seed: number): Awaitable<void>;
    /** Captures bodies after physics and before autoreset, with results after autoreset. */
    step(actions: Float32Array): Awaitable<{ bodies: Float32Array; results: Uint32Array }>;
    /** Replaces body rows bit-for-bit and evaluates/autoresets without stepping physics. */
    transition(bodies: Float32Array): Awaitable<Uint32Array>;
    dispose(): Awaitable<void>;
}

// Keep the first failures, but visit every world and every observation even on a
// red run, like the learner parity tests' aggregate failure list.
function comparisons() {
    const failures: string[] = [];
    return {
        failures,
        check(ok: boolean, label: string) {
            if (!ok && failures.length < 32) failures.push(label);
        },
    };
}

type CreateHumanoidBackend = (worlds: number) => Awaitable<HumanoidBackend>;

/** The reference is slow and keeps no state, so each step scores one world in `stride`, and all
 * of them in turn. The flags, the clock and the next observation are checked in every world. */
function registerHumanoidScheduleTests(
    name: string,
    create: CreateHumanoidBackend,
    worldCounts: number[],
    stride = 1,
) {
    for (const worlds of worldCounts)
        test(`${name} at ${worlds} worlds: a ${T.episodeLength}-step torque schedule matches the float64 Playground reference`, async () => {
            const backend = await create(worlds);
            const { failures, check } = comparisons();
            let maxObservation = 0,
                maxReward = 0;
            try {
                const initial = await backend.readBodies();
                const initialResults = floatView(await backend.readResults());
                for (let w = 0; w < worlds; w++) {
                    const ref = humanoidReference(
                        initial.subarray(w * bodyWords, (w + 1) * bodyWords),
                        new Float32Array(T.actions),
                    );
                    check(ref.obs.length === T.observations, "reference observation size");
                    for (let j = 0; j < T.observations; j++)
                        check(
                            Math.abs(initialResults[w * R.stride + j] - ref.obs[j]) < 1e-5,
                            `reset world ${w}, observation ${j}`,
                        );
                }
                for (let step = 0; step < T.episodeLength; step++) {
                    const actions = Float32Array.from(
                        { length: worlds * T.actions },
                        (_, i) =>
                            Math.sin(
                                step * 0.071 +
                                    (i % T.actions) * 0.83 +
                                    Math.floor(i / T.actions) * 1.17,
                            ) * 1.3,
                    );
                    const { bodies: rows, results: ints } = await backend.step(actions);
                    const values = floatView(ints);
                    const last = step === T.episodeLength - 1;
                    for (let w = 0; w < worlds; w++) {
                        const base = w * R.stride;
                        for (let j = 0; j < T.observations; j++) {
                            const next = (last ? initialResults : values)[
                                base + (last ? j : R.finalObservation + j)
                            ];
                            if (values[base + j] !== next)
                                check(false, `step ${step}, world ${w}, next observation ${j}`);
                        }
                        if (ints[base + R.terminated] !== 0)
                            check(false, `step ${step}, world ${w}, termination`);
                        if (ints[base + R.truncated] !== Number(last))
                            check(false, `step ${step}, world ${w}, truncation`);
                        if (ints[base + R.steps] !== (last ? 0 : step + 1))
                            check(false, `step ${step}, world ${w}, episode step`);
                    }
                    for (let w = step % stride; w < worlds; w += stride) {
                        const ref = humanoidReference(
                            rows.subarray(w * bodyWords, (w + 1) * bodyWords),
                            actions.subarray(w * T.actions, (w + 1) * T.actions),
                        );
                        const base = w * R.stride;
                        for (let j = 0; j < T.observations; j++) {
                            const terminal = values[base + R.finalObservation + j];
                            const error = Math.abs(terminal - ref.obs[j]);
                            maxObservation = Math.max(maxObservation, error);
                            if (!(error < 1e-5))
                                check(
                                    false,
                                    `step ${step}, world ${w}, observation ${j}: reference ${ref.obs[j]}, port ${terminal}, error ${error}`,
                                );
                        }
                        const error = Math.abs(values[base + R.reward] - ref.reward);
                        maxReward = Math.max(maxReward, error);
                        if (!(error < 1e-5))
                            check(false, `step ${step}, world ${w}, reward: error ${error}`);
                    }
                }
                console.log({ maxObservation, maxReward, adapter: backend.adapter });
                expect(failures).toEqual([]);
            } finally {
                await backend.dispose();
            }
        }, 120_000);
}

export function registerHumanoidWideTests(name: string, create: CreateHumanoidBackend) {
    registerHumanoidScheduleTests(name, create, [2048], 16);
}

export function registerHumanoidTests(name: string, create: CreateHumanoidBackend) {
    registerHumanoidScheduleTests(name, create, [4, 1]);

    // Captured on the 4090 (64/1197) and A10G (1039) before the precision fix.
    // Only the two bodies read by each failing rate are needed to reproduce it.
    test(`${name}: captured NVIDIA motor-dual rates retain the 1e-5 bound`, async () => {
        const backend = await create(4);
        const { failures, check } = comparisons();
        try {
            const initial = await backend.readBodies();
            for (const fixture of rateFixtures) {
                await backend.reset(0);
                const rows = initial.slice();
                for (const body of fixture.bodies) {
                    rows.set(body.rotation, body.body * BODY_LAYOUT.stride + BODY_LAYOUT.rotation);
                    rows.set(
                        body.angularVelocity,
                        body.body * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity,
                    );
                }
                const values = floatView(await backend.transition(rows));
                const actual = values[R.finalObservation + fixture.observation];
                console.log({
                    step: fixture.step,
                    observation: fixture.observation,
                    reference: fixture.reference,
                    actual,
                });
                check(
                    Math.abs(actual - fixture.reference) < 1e-5,
                    `captured step ${fixture.step}, observation ${fixture.observation}: reference ${fixture.reference}, port ${actual}`,
                );
            }
            expect(failures).toEqual([]);
        } finally {
            await backend.dispose();
        }
    }, 120000);

    test(`${name}: a NaN on the last step is a fall, not a time limit`, async () => {
        const backend = await create(2);
        try {
            const bodies = await backend.readBodies();
            for (let step = 1; step < T.episodeLength; step++) await backend.transition(bodies);
            const broken = bodies.slice();
            broken[bodyWords + BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity] = Number.NaN;
            const words = await backend.transition(broken);
            const flags = [0, 1].map((w) =>
                [R.terminated, R.truncated].map((lane) => words[w * R.stride + lane]),
            );
            expect(flags).toEqual([
                [0, 1],
                [1, 0],
            ]);
        } finally {
            await backend.dispose();
        }
    }, 30_000);

    test(`${name}: NaN terminates with zero reward and resets only selected worlds; reset is deterministic`, async () => {
        const worlds = 4;
        const backend = await create(worlds);
        const { failures, check } = comparisons();
        try {
            const initial = await backend.readBodies();
            const expected = initial.slice();
            // A valid, moving world must remain untouched. The other worlds cover
            // root position, body rotation and velocity NaNs, without a physics step.
            expected[BODY_LAYOUT.stride + BODY_LAYOUT.linearVelocity] = 0.25;
            const input = expected.slice();
            const inputBits = new Uint32Array(input.buffer);
            for (const [w, lane] of [
                [1, BODY_LAYOUT.position],
                [2, BODY_LAYOUT.rotation],
                [3, BODY_LAYOUT.angularVelocity],
            ]) {
                inputBits[w * bodyWords + BODY_LAYOUT.stride + lane] = 0x7fc00001;
            }
            const ints = await backend.transition(input);
            const values = floatView(ints);
            for (let w = 0; w < worlds; w++) {
                check(
                    ints[w * R.stride + R.terminated] === Number(w !== 0),
                    `world ${w}, NaN termination`,
                );
                const reward =
                    w !== 0
                        ? 0
                        : humanoidReference(
                              expected.subarray(w * bodyWords, (w + 1) * bodyWords),
                              new Float32Array(T.actions),
                          ).reward;
                check(
                    Math.abs(values[w * R.stride + R.reward] - reward) < 1e-5,
                    `world ${w}, NaN reward`,
                );
                check(
                    ints[w * R.stride + R.steps] === (w !== 0 ? 0 : 1),
                    `world ${w}, NaN episode step`,
                );
            }
            const actual = bytes(await backend.readBodies());
            const expectedBytes = bytes(expected);
            check(
                actual.every((b, i) => b === expectedBytes[i]),
                "subset reset body rows",
            );
            await backend.reset(29);
            const a = bytes(await backend.readResults());
            await backend.reset(83);
            check(
                bytes(await backend.readResults()).every((b, i) => b === a[i]),
                "default reset is independent of seed",
            );
            expect(failures).toEqual([]);
        } finally {
            await backend.dispose();
        }
    }, 120000);
}
