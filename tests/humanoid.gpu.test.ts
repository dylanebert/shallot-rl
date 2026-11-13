import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { BODY_LAYOUT, humanoidModel } from "@dylanebert/shallot-gpu-physics";
import { HumanoidWalk } from "../src/humanoid";
import rateFixtures from "./fixtures/humanoid-rates.json";
import { humanoidReference } from "./humanoid-reference";

setDefaultTimeout(120000);
const worlds = 4,
    bodyWords = humanoidModel().bodies.length * BODY_LAYOUT.stride;
async function fixture() {
    let env!: HumanoidWalk;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "humanoid",
                gpu: {},
                initialize(world) {
                    env = new HumanoidWalk(world.gpu.device, worlds);
                },
            },
        ],
    });
    return { app, env, device: env.device };
}
async function read(device: GPUDevice, buffer: GPUBuffer) {
    const staging = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
        device.queue.submit([e.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return staging.getMappedRange().slice(0);
    } finally {
        staging.unmap();
        staging.destroy();
    }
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

test("humanoid: every world at every step of 1500-step torque schedule matches float64 Playground reference", async () => {
    const { app, env, device } = await fixture();
    const bodies = device.createBuffer({
        size: worlds * bodyWords * 4,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const { failures, check } = comparisons();
    let maxObservation = 0,
        maxReward = 0;
    try {
        const initial = new Float32Array(await read(device, env.physics.bodies));
        const initialResults = new Float32Array(await read(device, env.results));
        for (let w = 0; w < worlds; w++) {
            const ref = humanoidReference(
                initial.subarray(w * bodyWords, (w + 1) * bodyWords),
                new Float32Array(21),
            );
            check(ref.obs.length === 67, "reference observation size");
            for (let j = 0; j < 67; j++)
                check(
                    Math.abs(initialResults[w * 139 + j] - ref.obs[j]) < 1e-5,
                    `reset world ${w}, observation ${j}`,
                );
        }
        for (let step = 0; step < 1500; step++) {
            const actions = Float32Array.from(
                { length: worlds * 21 },
                (_, i) =>
                    Math.sin(step * 0.071 + (i % 21) * 0.83 + Math.floor(i / 21) * 1.17) * 1.3,
            );
            device.queue.writeBuffer(env.actions, 0, actions);
            const e = device.createCommandEncoder();
            env.encode(e, (e) =>
                e.copyBufferToBuffer(env.physics.bodies, 0, bodies, 0, bodies.size),
            );
            device.queue.submit([e.finish()]);
            const rows = new Float32Array(await read(device, bodies));
            const bytes = await read(device, env.results),
                values = new Float32Array(bytes),
                ints = new Uint32Array(bytes);
            for (let w = 0; w < worlds; w++) {
                const ref = humanoidReference(
                    rows.subarray(w * bodyWords, (w + 1) * bodyWords),
                    actions.subarray(w * 21, (w + 1) * 21),
                );
                for (let j = 0; j < 67; j++) {
                    const error = Math.abs(values[w * 139 + 67 + j] - ref.obs[j]);
                    maxObservation = Math.max(maxObservation, error);
                    check(
                        error < 1e-5,
                        `step ${step}, world ${w}, observation ${j}: reference ${ref.obs[j]}, port ${values[w * 139 + 67 + j]}, error ${error}`,
                    );
                    const next =
                        step === 1499 ? initialResults[w * 139 + j] : values[w * 139 + 67 + j];
                    check(
                        values[w * 139 + j] === next,
                        `step ${step}, world ${w}, next observation ${j}`,
                    );
                }
                const error = Math.abs(values[w * 139 + 134] - ref.reward);
                maxReward = Math.max(maxReward, error);
                check(error < 1e-5, `step ${step}, world ${w}, reward: error ${error}`);
                check(ints[w * 139 + 135] === 0, `step ${step}, world ${w}, termination`);
                check(
                    ints[w * 139 + 136] === Number(step === 1499),
                    `step ${step}, world ${w}, truncation`,
                );
                check(
                    ints[w * 139 + 137] === (step === 1499 ? 0 : step + 1),
                    `step ${step}, world ${w}, episode step`,
                );
            }
        }
        console.log({ maxObservation, maxReward, adapter: device.adapterInfo });
        expect(failures).toEqual([]);
    } finally {
        bodies.destroy();
        env.dispose();
        await app.dispose();
    }
});

// Captured on the 4090 (64/1197) and A10G (1039) before the precision fix.
// Only the two bodies read by each failing rate are needed to reproduce it.
test("humanoid: captured NVIDIA motor-dual rates retain the 1e-5 bound", async () => {
    const { app, env, device } = await fixture();
    const { failures, check } = comparisons();
    try {
        const initial = new Float32Array(await read(device, env.physics.bodies));
        for (const fixture of rateFixtures) {
            env.reset();
            const rows = initial.slice();
            for (const body of fixture.bodies) {
                rows.set(body.rotation, body.body * BODY_LAYOUT.stride + BODY_LAYOUT.rotation);
                rows.set(
                    body.angularVelocity,
                    body.body * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity,
                );
            }
            device.queue.writeBuffer(env.physics.bodies, 0, rows);
            const e = device.createCommandEncoder();
            env.encodeTransition(e);
            device.queue.submit([e.finish()]);
            const values = new Float32Array(await read(device, env.results));
            const actual = values[67 + fixture.observation];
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
        env.dispose();
        await app.dispose();
    }
});

test("humanoid: NaN terminates with zero reward and resets only selected worlds; reset is deterministic", async () => {
    const { app, env, device } = await fixture();
    const { failures, check } = comparisons();
    try {
        const initial = new Float32Array(await read(device, env.physics.bodies));
        const expected = initial.slice();
        // A valid, moving world must remain untouched. The other worlds cover
        // root position, body rotation and velocity NaNs, without a physics step.
        expected[BODY_LAYOUT.stride + BODY_LAYOUT.linearVelocity] = 0.25;
        device.queue.writeBuffer(env.physics.bodies, 0, expected);
        for (const [w, lane] of [
            [1, BODY_LAYOUT.position],
            [2, BODY_LAYOUT.rotation],
            [3, BODY_LAYOUT.angularVelocity],
        ]) {
            device.queue.writeBuffer(
                env.physics.bodies,
                (w * bodyWords + BODY_LAYOUT.stride + lane) * 4,
                new Uint32Array([0x7fc00001]),
            );
        }
        const e = device.createCommandEncoder();
        env.encodeTransition(e);
        device.queue.submit([e.finish()]);
        const bytes = await read(device, env.results),
            values = new Float32Array(bytes),
            ints = new Uint32Array(bytes);
        for (let w = 0; w < worlds; w++) {
            check(ints[w * 139 + 135] === Number(w !== 0), `world ${w}, NaN termination`);
            const reward =
                w !== 0
                    ? 0
                    : humanoidReference(
                          expected.subarray(w * bodyWords, (w + 1) * bodyWords),
                          new Float32Array(21),
                      ).reward;
            check(Math.abs(values[w * 139 + 134] - reward) < 1e-5, `world ${w}, NaN reward`);
            check(ints[w * 139 + 137] === (w !== 0 ? 0 : 1), `world ${w}, NaN episode step`);
        }
        const actual = new Uint8Array(await read(device, env.physics.bodies));
        check(
            actual.every((b, i) => b === new Uint8Array(expected.buffer)[i]),
            "subset reset body rows",
        );
        env.reset(29);
        const a = new Uint8Array(await read(device, env.results));
        env.reset(83);
        check(
            new Uint8Array(await read(device, env.results)).every((b, i) => b === a[i]),
            "default reset is independent of seed",
        );
        expect(failures).toEqual([]);
    } finally {
        env.dispose();
        await app.dispose();
    }
});
