import { expect, setDefaultTimeout, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { EnvironmentRollout } from "../bench/environment-rollout";
import { CartpoleBalance, HumanoidWalk } from "../src";

setDefaultTimeout(120000);
async function read(device: GPUDevice, buffer: GPUBuffer) {
    const staging = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([e.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return data;
}
for (const humanoid of [false, true])
    test(`${humanoid ? "humanoid" : "cartpole"} retained 16x30 history equals every step`, async () => {
        const app = await openGpuApp({
            defaults: false,
            plugins: [{ name: "rollout-test", gpu: {} }],
        });
        const device = app.world.gpu.device;
        const env = humanoid ? new HumanoidWalk(device, 2) : new CartpoleBalance(device, 2);
        const o = humanoid ? 67 : 5,
            a = humanoid ? 21 : 1,
            r = 2 * o + 5,
            s = o + a + 4;
        const history = new EnvironmentRollout(device, env, 2, o, a);
        try {
            env.reset();
            const advance = device.createCommandEncoder();
            for (let i = 0; i < (humanoid ? 1490 : 590); i++) env.encode(advance);
            device.queue.submit([advance.finish()]);
            let before = await read(device, env.results);
            const expected: Uint32Array[] = [],
                terminals: Uint32Array[] = [];
            for (let outer = 0; outer < 16; outer++) {
                const rows = new Uint32Array(2 * 30 * s);
                for (let time = 0; time < 30; time++) {
                    const e = device.createCommandEncoder();
                    history.encode(e, outer * 30 + time, env);
                    device.queue.submit([e.finish()]);
                    const after = await read(device, env.results);
                    for (let world = 0; world < 2; world++) {
                        const row = (world * 30 + time) * s,
                            base = world * r;
                        rows.set(before.subarray(base, base + o), row);
                        rows[row + o + a + 1] = after[base + 2 * o];
                        const flags = new Float32Array([
                            1 - after[base + 2 * o + 1],
                            after[base + 2 * o + 2],
                        ]);
                        rows.set(new Uint32Array(flags.buffer), row + o + a + 2);
                    }
                    before = after;
                }
                expected.push(rows);
                terminals.push(
                    Uint32Array.from([...before.subarray(0, o), ...before.subarray(r, r + o)]),
                );
            }
            for (const shard of history.shards) {
                expect(Array.from(await read(device, shard.rows))).toEqual(
                    Array.from(expected[shard.outer]),
                );
                expect(Array.from(await read(device, shard.terminal))).toEqual(
                    Array.from(terminals[shard.outer]),
                );
            }
        } finally {
            history.dispose();
            env.dispose();
            await app.dispose();
        }
    });
