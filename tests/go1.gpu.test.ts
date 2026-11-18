import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { GO1, Go1JoystickFlatTerrain } from "../src/go1";
import { ValueRollout } from "../src/value-rollout";
import { checkCommandMixture, checkDistributions } from "./go1-distribution";
import { JoystickReference } from "./go1-reference";

setDefaultTimeout(120000);
const bodyWords = 14 * BODY_LAYOUT.stride;
async function fixture(count: number, initialize?: (env: Go1JoystickFlatTerrain) => void) {
    let env!: Go1JoystickFlatTerrain;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "go1",
                gpu: {},
                initialize(world) {
                    world.gpu.device.addEventListener("uncapturederror", (e) =>
                        console.error(e.error.message),
                    );
                    env = new Go1JoystickFlatTerrain(world.gpu.device, count);
                    initialize?.(env);
                },
            },
        ],
    });
    return {
        env,
        dispose() {
            env.dispose();
            app.dispose();
        },
    };
}
function readback(env: Go1JoystickFlatTerrain, buffers: GPUBuffer[]) {
    const size = buffers.reduce((n, b) => n + b.size, 0);
    const buffer = env.device.createBuffer({
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    return {
        copy(e: GPUCommandEncoder) {
            let offset = 0;
            for (const b of buffers) {
                e.copyBufferToBuffer(b, 0, buffer, offset, b.size);
                offset += b.size;
            }
        },
        async read() {
            await buffer.mapAsync(GPUMapMode.READ);
            const result = buffer.getMappedRange().slice(0);
            buffer.unmap();
            return result;
        },
        dispose() {
            buffer.destroy();
        },
    };
}
async function parity(worlds: number, steps: number) {
    const { env, dispose } = await fixture(worlds);
    const pre = readback(env, [env.physics.bodies]);
    const post = readback(env, [env.physics.bodies, env.results]);
    const seed = 914852;
    env.reset(seed);
    const refs = Array.from({ length: worlds }, (_, i) => new JoystickReference(seed, i));
    for (const ref of refs) ref.reset();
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
    try {
        for (let step = 0; step < steps; step++) {
            const actions = Float32Array.from(
                { length: worlds * 12 },
                (_, i) => 0.55 * Math.sin(step * 0.19 + (i % 12) * 0.54 + ((i / 12) | 0) * 0.017),
            );
            env.device.queue.writeBuffer(env.actions, 0, actions);
            const e = env.device.createCommandEncoder();
            pre.copy(e);
            env.encode(e, (x) => post.copy(x));
            env.device.queue.submit([e.finish()]);
            const [prior, packed] = await Promise.all([pre.read(), post.read()]);
            const before = new Float32Array(prior),
                after = new Float32Array(packed, 0, worlds * bodyWords);
            const offset = env.physics.bodies.size;
            const values = new Float32Array(packed, offset),
                flags = new Uint32Array(packed, offset);
            for (let w = 0; w < worlds; w++) {
                const b = w * bodyWords,
                    r = w * 363;
                const ref = refs[w].step(
                    before.subarray(b, b + bodyWords),
                    after.subarray(b, b + bodyWords),
                    Array.from(actions.subarray(w * 12, w * 12 + 12)),
                );
                compare("policy", values.subarray(r + 48, r + 96), ref.policy, step, w);
                compare("value", values.subarray(r + 224, r + 347), ref.value, step, w);
                for (let i = 0; i < 16; i++)
                    compare(
                        `term ${i}`,
                        values.subarray(r + 347 + i, r + 348 + i),
                        [ref.terms[i]],
                        step,
                        w,
                    );
                compare("reward", values.subarray(r + 96, r + 97), [ref.reward], step, w);
                compare(
                    "flags",
                    flags.subarray(r + 97, r + 99),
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
        expect(failures).toEqual([]);
    } finally {
        pre.dispose();
        post.dispose();
        dispose();
    }
}
test("Go1: one world matches float64 Playground task math", () => parity(1, 180));

test("Go1: timeout preserves final value input separately from the next episode", async () => {
    let valueRollout!: ValueRollout;
    const { env, dispose } = await fixture(1, (env) => {
        valueRollout = new ValueRollout(
            env.device,
            env.results,
            1,
            2,
            1,
            GO1.valueObservation!,
            97,
        );
    });
    const read = readback(env, [env.results]);
    async function output(encode: (e: GPUCommandEncoder) => void) {
        const e = env.device.createCommandEncoder();
        encode(e);
        read.copy(e);
        env.device.queue.submit([e.finish()]);
        return new Float32Array(await read.read());
    }
    const flags = (result: Float32Array) => Array.from(new Uint32Array(result.buffer, 97 * 4, 3));
    try {
        const start = await output((e) => valueRollout.encode(e, 0, 0));
        const first = await output((e) => {
            env.encode(e);
            valueRollout.encode(e, 0, 1);
        });
        env.device.queue.writeBuffer(env.history, 2 * 4, new Uint32Array([1199]));
        const last = await output((e) => {
            env.encode(e);
            valueRollout.encode(e, 0, 2);
        });
        const next = await output((e) => env.encode(e));
        const [packed] = await valueRollout.read();
        const samples = [start.slice(101, 224), first.slice(101, 224), last.slice(224, 347)];
        const failures = [];
        if (String(flags(first)) !== "0,0,1") failures.push("first transition flags");
        if (String(flags(last)) !== "0,1,1200")
            failures.push("step 1200 must truncate, not terminate");
        if (String(flags(next)) !== "0,0,1") failures.push("next episode must restart the clock");
        if (last[45] === last[93])
            failures.push("autoreset must replace the command only in the next observation");
        for (let t = 0; t < samples.length; t++) {
            if (samples[t].some((x, i) => packed[t * 123 + i] !== x))
                failures.push(`value rollout sample ${t}`);
        }
        expect(failures).toEqual([]);
    } finally {
        read.dispose();
        valueRollout.dispose();
        dispose();
    }
});
test("Go1: 8192 worlds match float64 Playground task math", () => parity(8192, 180));

test("Go1: 8192 device streams have Playground reset, noise and command distributions", async () => {
    const { env, dispose } = await fixture(8192);
    const output = readback(env, [env.physics.bodies, env.results, env.history]);
    try {
        env.reset(172329);
        let e = env.device.createCommandEncoder();
        output.copy(e);
        env.device.queue.submit([e.finish()]);
        const reset = await output.read();
        const body = new Float32Array(reset, 0, env.physics.bodies.size / 4);
        const result = new Float32Array(reset, env.physics.bodies.size, env.results.size / 4);
        const history = reset.slice(env.physics.bodies.size + env.results.size);
        const failures = checkDistributions(body, result, history);
        const armed = history.slice(0);
        const timers = new Uint32Array(armed);
        for (let w = 0; w < 8192; w++) timers[w * 52 + 1] = 1;
        env.device.queue.writeBuffer(env.history, 0, armed);
        e = env.device.createCommandEncoder();
        env.encode(e);
        output.copy(e);
        env.device.queue.submit([e.finish()]);
        const update = await output.read();
        const mixture = checkCommandMixture(
            new Float32Array(history),
            new Float32Array(update, env.physics.bodies.size + env.results.size),
        );
        expect([...failures, ...mixture]).toEqual([]);
    } finally {
        output.dispose();
        dispose();
    }
});
