import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { BODY_LAYOUT, CartpoleBatch } from "@dylanebert/shallot-gpu-physics";
import { readFromArrayBuffer } from "typegpu";
import * as d from "typegpu/data";
import { CartpoleBalance } from "../src";
import { observation, reward } from "./reference";

setDefaultTimeout(10 * TIMEOUT.gpu);

async function snapshot(device: GPUDevice, buffer: GPUBuffer): Promise<ArrayBuffer> {
    const staging = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, 0, staging, 0, staging.size);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return staging.getMappedRange().slice(0);
    } finally {
        staging.unmap();
        staging.destroy();
    }
}
async function read(env: CartpoleBalance) {
    return readFromArrayBuffer(
        await snapshot(env.device, env.results),
        d.arrayOf(env.resultSchema, env.numEnvs),
    );
}
async function open(count: number, initialize?: (env: CartpoleBalance) => void) {
    let env!: CartpoleBalance;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "RL test",
                gpu: {},
                initialize(world) {
                    env = new CartpoleBalance(world.gpu.device, count);
                    initialize?.(env);
                },
            },
        ],
    });
    return { app, env };
}
function closeTo(actual: number, expected: number, label: string) {
    if (!(Math.abs(actual - expected) <= 1e-5))
        throw new Error(`${label}: ${actual} != ${expected}`);
}

test("1024 worlds: every observation and reward matches float64 Playground reference for 600 steps", async () => {
    const { app, env } = await open(1024);
    const device = env.device;
    device.pushErrorScope("validation");
    // Test-only copy BEFORE autoreset, so step 600's terminal body rows and
    // finalObservation are the same input. The production step has no copy/map.
    const captured = device.createBuffer({
        size: env.physics.bodies.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const reset = env.physics.encodeReset.bind(env.physics);
    env.physics.encodeReset = (encoder) => {
        encoder.copyBufferToBuffer(env.physics.bodies, 0, captured, 0, captured.size);
        reset(encoder);
    };
    let maxObservation = 0,
        maxReward = 0;
    try {
        env.reset(42);
        for (let step = 1; step <= 600; step++) {
            const actions = Float32Array.from(
                { length: env.numEnvs },
                (_, w) => ((step <= 150 ? 1 : -1) * (w % 2 ? -1 : 1) * ((w % 4) + 1)) / 4,
            );
            device.queue.writeBuffer(env.actions, 0, actions);
            env.step();
            const rows = await read(env);
            const bodies = new Float32Array(await snapshot(device, captured));
            for (let w = 0; w < env.numEnvs; w++) {
                const expected = observation(bodies, w);
                const actual = rows[w].finalObservation;
                for (let i = 0; i < 5; i++) {
                    maxObservation = Math.max(maxObservation, Math.abs(actual[i] - expected[i]));
                    closeTo(
                        actual[i],
                        expected[i],
                        `observation step=${step} world=${w} lane=${i}`,
                    );
                    if (step < 600)
                        closeTo(rows[w].observation[i], expected[i], "nonterminal observation");
                }
                const expectedReward = reward(expected, actions[w]);
                maxReward = Math.max(maxReward, Math.abs(rows[w].reward - expectedReward));
                closeTo(rows[w].reward, expectedReward, `reward step=${step} world=${w}`);
                expect(rows[w].terminated).toBe(0);
                expect(rows[w].truncated).toBe(Number(step === 600));
                expect(rows[w].steps).toBe(step === 600 ? 0 : step);
            }
        }
        const resetRows = await read(env);
        const resetBodies = await env.physics.values();
        for (let w = 0; w < env.numEnvs; w++) {
            const expected = observation(resetBodies, w);
            for (let i = 0; i < 5; i++)
                closeTo(resetRows[w].observation[i], expected[i], "autoreset observation");
            expect(Math.abs(expected[0])).toBeLessThanOrEqual(0.1);
            expect(Math.abs(Math.atan2(expected[2], expected[1]))).toBeLessThanOrEqual(0.034);
        }
        env.step();
        const next = await read(env);
        for (const row of next) {
            expect(row.truncated).toBe(0);
            expect(row.steps).toBe(1);
        }
        expect(await device.popErrorScope()).toBeNull();
        console.log({ maxObservation, maxReward, adapter: app.world.gpu.adapter });
    } finally {
        captured.destroy();
        env.dispose();
        app.dispose();
    }
});

test("seeded device reset repeats across runs, changes with seed, and has task randomization", async () => {
    let other!: CartpoleBalance;
    const { app, env } = await open(4096, (env) => {
        other = new CartpoleBalance(env.device, env.numEnvs);
    });
    try {
        env.step();
        env.reset(123);
        other.reset(123);
        const first = await read(env);
        expect(await read(other)).toEqual(first);
        env.step();
        env.reset(123);
        expect(await read(env)).toEqual(first);
        env.reset(124);
        const changed = await read(env);
        expect(changed).not.toEqual(first);
        for (let w = 0; w < env.numEnvs; w++)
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
        expect(unique.size).toBe(env.numEnvs);
        // Distribution checks independently enforce +/- uniform ranges and
        // 0.01*N(0,1) velocities, not a duplicate of the device PRNG.
        for (const [i, variance] of [
            0.1 ** 2 / 3,
            0.034 ** 2 / 3,
            0.01 ** 2,
            0.01 ** 2,
        ].entries()) {
            expect(Math.abs(moments[i] / env.numEnvs)).toBeLessThan(Math.sqrt(variance) * 0.06);
            expect(squares[i] / env.numEnvs).toBeGreaterThan(variance * 0.9);
            expect(squares[i] / env.numEnvs).toBeLessThan(variance * 1.1);
        }
    } finally {
        other.dispose();
        env.dispose();
        app.dispose();
    }
});

test("force scales and clamps actions independently per world", async () => {
    let reference!: CartpoleBatch;
    const { app, env } = await open(5, (env) => {
        reference = new CartpoleBatch(env.device, 5);
    });
    try {
        env.physics.reset();
        env.device.queue.writeBuffer(env.actions, 0, new Float32Array([-2, -0.25, 0, 0.5, 2]));
        env.device.queue.writeBuffer(reference.forces, 0, new Float32Array([-10, -2.5, 0, 5, 10]));
        env.step();
        reference.step();
        expect(await env.physics.values()).toEqual(await reference.values());
    } finally {
        reference.dispose();
        env.dispose();
        app.dispose();
    }
});

test("hinge observation and reward use angular velocity relative to the cart", async () => {
    const { app, env } = await open(1);
    try {
        const bodies = await env.physics.values();
        const cart = BODY_LAYOUT.stride;
        const pole = cart * 2;
        bodies[cart + BODY_LAYOUT.angularVelocity + 2] = 0.75;
        bodies[pole + BODY_LAYOUT.angularVelocity + 2] = -1.25;
        env.device.queue.writeBuffer(env.physics.bodies, 0, bodies);
        // Isolate observation evaluation from the constraint solver, which
        // otherwise constrains the cart's angular velocity to zero.
        env.physics.encode = () => {};
        env.step();
        const [row] = await read(env);
        const expected = observation(bodies, 0);
        for (let i = 0; i < 5; i++)
            closeTo(row.observation[i], expected[i], "relative hinge observation");
        closeTo(row.reward, reward(expected, 0), "relative hinge reward");
    } finally {
        env.dispose();
        app.dispose();
    }
});

test("nonfinite state terminates and resets only the finished world", async () => {
    const { app, env } = await open(3);
    try {
        // Poison after physics, immediately before environment evaluation, so
        // the test tests done detection rather than NaN propagation in physics.
        const encode = env.physics.encode.bind(env.physics);
        const poison = env.device.createBuffer({
            size: 4,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        env.physics.encode = (encoder) => {
            encode(encoder);
            encoder.copyBufferToBuffer(
                poison,
                0,
                env.physics.bodies,
                ((1 * 3 + 2) * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity + 2) * 4,
                4,
            );
        };
        try {
            for (const value of [Infinity, -Infinity, NaN]) {
                env.reset(123);
                env.device.queue.writeBuffer(poison, 0, new Float32Array([value]));
                env.step();
                const rows = await read(env);
                expect(rows.map((r) => r.terminated)).toEqual([0, 1, 0]);
                expect(rows.map((r) => r.truncated)).toEqual([0, 0, 0]);
                expect(rows.map((r) => r.steps)).toEqual([1, 0, 1]);
                expect(rows[1].reward).toBe(0);
                expect(rows[1].observation.every(Number.isFinite)).toBe(true);
                expect(Math.abs(rows[1].observation[0])).toBeLessThanOrEqual(0.1);
            }
        } finally {
            poison.destroy();
        }
    } finally {
        env.dispose();
        app.dispose();
    }
});
