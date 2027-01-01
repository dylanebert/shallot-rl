import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { GO1_HISTORY_LAYOUT as H, GO1_RESULT_LAYOUT as R } from "../src/go1-layout";
import { checkCommandMixture, checkDistributions } from "./go1-distribution";
import { JoystickReference } from "./go1-reference";

type Awaitable<T> = T | Promise<T>;

export interface Go1Snapshot {
    bodies: Float32Array;
    /** Mixed f32/u32 Result words, viewed as floats without conversion. */
    result: Float32Array;
    /** Mixed f32/u32 History words, viewed as integers without conversion. */
    info: Uint32Array;
}

export interface Go1Transition {
    before: Float32Array;
    /** Body rows after physics and transition, but before cached autoreset. */
    terminal: Float32Array;
    result: Float32Array;
}

export interface Go1ValueCapture {
    /** Capture current values at t < steps and timeout-aware bootstrap at t === steps. */
    capture(time: number): Awaitable<void>;
    /** One unroll: [world, time, lane], then [world, lane] bootstrap. */
    read(): Awaitable<Float32Array>;
}

/** Commands are ordered; returned snapshots stay readable after subsequent steps. */
export interface Go1Backend {
    /** Reset task and physics without clearing the uploaded action batch. */
    reset(seed: number): Awaitable<void>;
    setActions(actions: Float32Array): Awaitable<void>;
    step(): Awaitable<void>;
    /** Complete the same step, additionally returning the before/terminal rows and R. */
    stepWithTransition(): Awaitable<Go1Transition>;
    snapshot(): Awaitable<Go1Snapshot>;
    writeHistory(wordOffset: number, words: Uint32Array): Awaitable<void>;
    /** Present when valueSteps was requested at creation; disposed with the backend. */
    valueCapture?: Go1ValueCapture;
    dispose(): Awaitable<void>;
}

const bodyWords = 14 * BODY_LAYOUT.stride;

type CreateGo1Backend = (worlds: number, valueSteps?: number) => Awaitable<Go1Backend>;

/** The reference holds each world's history, so it follows one world in `stride` for the whole run. */
async function parity(create: CreateGo1Backend, worlds: number, steps: number, stride = 1) {
    const env = await create(worlds);
    const seed = 914852;
    const refs = Array.from({ length: worlds / stride }, (_, i) => {
        const world = i * stride + (i % stride);
        return { world, reference: new JoystickReference(seed, world) };
    });
    for (const { reference } of refs) reference.reset();
    const worst: Record<
        string,
        {
            error: number;
            step: number;
            world: number;
            lane: number;
            actual: number;
            expected: number;
        }
    > = {};
    const compare = (
        name: string,
        actual: ArrayLike<number>,
        expected: number[],
        step: number,
        world: number,
    ) => {
        for (let i = 0; i < expected.length; i++) {
            const error = Number.isFinite(actual[i]) ? Math.abs(actual[i] - expected[i]) : Infinity;
            if (!worst[name] || error > worst[name].error)
                worst[name] = {
                    error,
                    step,
                    world,
                    lane: i,
                    actual: actual[i],
                    expected: expected[i],
                };
        }
    };
    let falls = 0;
    try {
        await env.reset(seed);
        for (let step = 0; step < steps; step++) {
            const actions = Float32Array.from(
                { length: worlds * 12 },
                (_, i) => 0.55 * Math.sin(step * 0.19 + (i % 12) * 0.54 + ((i / 12) | 0) * 0.017),
            );
            await env.setActions(actions);
            const { before, terminal: after, result: values } = await env.stepWithTransition();
            const flags = new Uint32Array(values.buffer, values.byteOffset, values.length);
            for (const { world: w, reference } of refs) {
                const b = w * bodyWords,
                    r = w * R.stride;
                const ref = reference.step(
                    before.subarray(b, b + bodyWords),
                    after.subarray(b, b + bodyWords),
                    Array.from(actions.subarray(w * 12, w * 12 + 12)),
                );
                compare(
                    "policy",
                    values.subarray(r + R.finalObservation, r + R.reward),
                    ref.policy,
                    step,
                    w,
                );
                compare(
                    "value",
                    values.subarray(r + R.finalValueObservation, r + R.terms),
                    ref.value,
                    step,
                    w,
                );
                for (let i = 0; i < R.rewardTerms; i++)
                    compare(
                        `term ${i}`,
                        values.subarray(r + R.terms + i, r + R.terms + i + 1),
                        [ref.terms[i]],
                        step,
                        w,
                    );
                compare(
                    "reward",
                    values.subarray(r + R.reward, r + R.reward + 1),
                    [ref.reward],
                    step,
                    w,
                );
                if (ref.terminated) {
                    falls++;
                    compare(
                        "fall cost",
                        values.subarray(r + R.terms + 6, r + R.terms + 7),
                        [ref.terms[6]],
                        step,
                        w,
                    );
                    compare(
                        "fall reward",
                        values.subarray(r + R.reward, r + R.reward + 1),
                        [ref.reward],
                        step,
                        w,
                    );
                }
                compare(
                    "flags",
                    flags.subarray(r + R.terminated, r + R.steps),
                    [ref.terminated, ref.truncated],
                    step,
                    w,
                );
            }
        }
        const failures = Object.entries(worst).filter(
            ([name, result]) => result.error > (name === "flags" ? 0 : 1e-5),
        );
        console.log({
            worlds,
            steps,
            maxError: Object.fromEntries(
                Object.entries(worst).map(([name, result]) => [name, result.error]),
            ),
        });
        expect({ failures, sawFall: falls > 0 }).toEqual({ failures: [], sawFall: true });
    } finally {
        await env.dispose();
    }
}

export function registerGo1WideTests(name: string, create: CreateGo1Backend) {
    test(
        `Go1: 512 of 8192 worlds match float64 Playground task math (${name})`,
        () => parity(create, 8192, 180, 16),
        120_000,
    );
}

/** Register the same task checks for a backend named in each test report. */
export function registerGo1Tests(name: string, create: CreateGo1Backend) {
    test(
        `Go1: one world matches float64 Playground task math (${name})`,
        () => parity(create, 1, 180),
        120000,
    );

    test(`Go1: timeout preserves final value input separately from the next episode (${name})`, async () => {
        const env = await create(1, 2);
        const flags = (row: Float32Array) =>
            Array.from(new Uint32Array(row.buffer, row.byteOffset + R.terminated * 4, 3));
        try {
            const valueRollout = env.valueCapture!;
            await env.reset(0);
            const action = new Float32Array(12).fill(0.05);
            await env.setActions(action);
            const reference = new JoystickReference(0, 0);
            reference.reset();
            await valueRollout.capture(0);
            const start = await env.snapshot();
            const firstStep = await env.stepWithTransition();
            await valueRollout.capture(1);
            const first = await env.snapshot();
            reference.step(start.bodies, firstStep.terminal, Array.from(action));
            await env.writeHistory(H.steps, new Uint32Array([1199]));
            const lastStep = await env.stepWithTransition();
            await valueRollout.capture(2);
            const last = await env.snapshot();
            const expected = reference.step(
                first.bodies,
                lastStep.terminal,
                Array.from(action),
                1199,
            );
            const nextStep = await env.stepWithTransition();
            const next = await env.snapshot();
            const resumed = reference.step(last.bodies, nextStep.terminal, Array.from(action));
            const packed = await valueRollout.read();
            await env.reset(0);
            await env.step();
            await env.step();
            const continuing = await env.snapshot();
            const samples = [
                start.result.slice(R.valueObservation, R.finalValueObservation),
                first.result.slice(R.valueObservation, R.finalValueObservation),
                last.result.slice(R.finalValueObservation, R.terms),
            ];
            const failures = [];
            // The next episode's accelerometer knows nothing of the velocity before the reset.
            if (
                resumed.value.some(
                    (x, i) => !(Math.abs(next.result[R.finalValueObservation + i] - x) <= 1e-5),
                )
            )
                failures.push("the step after a timeout starts a new history");
            if (String(flags(first.result)) !== "0,0,1") failures.push("first transition flags");
            if (String(flags(last.result)) !== "0,1,1200")
                failures.push("step 1200 must truncate, not terminate");
            if (String(flags(next.result)) !== "0,0,1")
                failures.push("next episode must restart the clock");
            if (
                expected.terms[6] !== 0 ||
                Math.abs(last.result[R.terms + 6] - expected.terms[6]) > 1e-5
            )
                failures.push("upright timeout has no fall cost");
            console.log({
                timeoutReward: last.result[R.reward],
                reference: expected.reward,
                fallCost: last.result[R.terms + 6],
            });
            if (expected.reward <= 1e-5 || Math.abs(last.result[R.reward] - expected.reward) > 1e-5)
                failures.push(
                    `timeout keeps transition reward: ${last.result[R.reward]} versus ${expected.reward}`,
                );
            const equals = (a: Float32Array, b: Float32Array) =>
                a.every((v, i) => Object.is(v, b[i]));
            if (!equals(last.bodies, start.bodies))
                failures.push("timeout restores cached body rows");
            if (
                !equals(
                    last.result.slice(R.observation, R.finalObservation),
                    start.result.slice(R.observation, R.finalObservation),
                ) ||
                !equals(
                    last.result.slice(R.valueObservation, R.finalValueObservation),
                    start.result.slice(R.valueObservation, R.finalValueObservation),
                )
            )
                failures.push("timeout restores cached policy and value observations");
            // The clock and IMU's reset marker are wrapper state. The RNG, timer,
            // command, action/contact histories and held drive match the no-timeout run.
            if (
                last.info.some((v, i) => i !== H.steps && i !== H.fresh && v !== continuing.info[i])
            )
                failures.push("timeout preserves task info");
            for (let t = 0; t < samples.length; t++) {
                if (samples[t].some((x, i) => packed[t * R.valueObservations + i] !== x))
                    failures.push(`value rollout sample ${t}`);
            }
            expect(failures).toEqual([]);
        } finally {
            await env.dispose();
        }
    }, 120000);

    test(`Go1: 8192 device streams have Playground reset, noise and command distributions (${name})`, async () => {
        const env = await create(8192);
        try {
            await env.reset(172329);
            const reset = await env.snapshot();
            const failures = checkDistributions(reset.bodies, reset.result, reset.info);
            const armed = reset.info.slice();
            for (let w = 0; w < 8192; w++) armed[w * H.stride + H.wait] = 1;
            await env.writeHistory(0, armed);
            await env.setActions(new Float32Array(8192 * 12));
            await env.step();
            const update = await env.snapshot();
            const floats = (words: Uint32Array) =>
                new Float32Array(words.buffer, words.byteOffset, words.length);
            const mixture = checkCommandMixture(floats(reset.info), floats(update.info));
            expect([...failures, ...mixture]).toEqual([]);
        } finally {
            await env.dispose();
        }
    }, 120000);
}
