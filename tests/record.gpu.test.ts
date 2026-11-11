import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { CartpoleBalance } from "../src/cartpole";
import { frameBytes, headerBytes, parseHeader, RolloutRecorder, readFrame } from "../src/record";

// Also crosses an autoreset and a partial final drain.
test("batched recording preserves every body row, action and result; Node replays every pose", async () => {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const device = await adapter.requestDevice();
    const env = new CartpoleBalance(device, 4);
    const recorder = new RolloutRecorder(env, 2, 120);
    const size = frameBytes(recorder.header);
    const capture = device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const expected: Uint8Array[] = [];
    const batches: Uint8Array[] = [];
    const dir = mkdtempSync(join(tmpdir(), "shallot-replay-"));
    try {
        for (let step = 0; step < 605; step++) {
            device.queue.writeBuffer(
                env.actions,
                0,
                new Float32Array([Math.sin(step * 0.03), -0.25, 0, 0]),
            );
            const encoder = device.createCommandEncoder();
            env.encode(encoder);
            recorder.encode(encoder);
            const bodies = 2 * 3 * recorder.header.bodyStride * 4;
            encoder.copyBufferToBuffer(env.physics.bodies, 0, capture, 0, bodies);
            encoder.copyBufferToBuffer(env.actions, 0, capture, bodies, 8);
            encoder.copyBufferToBuffer(env.results, 0, capture, bodies + 8, 120);
            device.queue.submit([encoder.finish()]);
            await capture.mapAsync(GPUMapMode.READ);
            expected.push(new Uint8Array(capture.getMappedRange()).slice());
            capture.unmap();
            if ((step + 1) % recorder.interval === 0) batches.push(await recorder.drain());
        }
        batches.push(await recorder.drain());
        const bytes = Buffer.concat([headerBytes(recorder.header), ...batches]);
        expect(parseHeader(bytes)).toEqual(recorder.header);
        expect(bytes.length).toBe(256 + 605 * size);
        for (let step = 0; step < expected.length; step++) {
            const actual = bytes.subarray(256 + step * size, 256 + (step + 1) * size);
            expect(actual).toEqual(Buffer.from(expected[step]));
            const decoded = readFrame(recorder.header, actual);
            const raw = new DataView(expected[step].buffer);
            for (let w = 0; w < 2; w++) {
                for (let b = 0; b < 3; b++) {
                    const base = (w * 3 + b) * BODY_LAYOUT.stride * 4;
                    expect(decoded[w].poses[b].position).toEqual(
                        Array.from({ length: 3 }, (_, i) =>
                            raw.getFloat32(base + (BODY_LAYOUT.position + i) * 4, true),
                        ),
                    );
                    expect(decoded[w].poses[b].rotation).toEqual(
                        Array.from({ length: 4 }, (_, i) =>
                            raw.getFloat32(base + (BODY_LAYOUT.rotation + i) * 4, true),
                        ),
                    );
                }
                const bodies = 2 * 3 * BODY_LAYOUT.stride * 4;
                expect(decoded[w].action).toBe(raw.getFloat32(bodies + w * 4, true));
                expect(decoded[w].reward).toBe(raw.getFloat32(bodies + 8 + w * 60 + 40, true));
            }
        }
        expect(readFrame(recorder.header, expected[599])[0].ended).toBe(true);
        expect(readFrame(recorder.header, expected[600])[0].episodeStep).toBe(1);
        const file = join(dir, "rollout.slrl");
        writeFileSync(file, bytes);
        symlinkSync(join(import.meta.dir, "../node_modules"), join(dir, "node_modules"));
        const built = await Bun.build({
            external: ["webgpu"],
            entrypoints: [join(import.meta.dir, "replay.node.ts")],
            outdir: dir,
            target: "node",
            plugins: [shallot({ root: import.meta.dir })],
        });
        if (!built.success) throw new AggregateError(built.logs);
        const node = Bun.spawn(["node", join(dir, "replay.node.js"), file], {
            stdout: "pipe",
            stderr: "pipe",
        });
        const output = await new Response(node.stdout).text();
        const errors = (await new Response(node.stderr).text()).replace(
            /^Warning: maxDynamic(?:Uniform|Storage)BuffersPerPipelineLayout artificially reduced from 500000 to 16 to fit dynamic offset allocation limit\.\r?\n/gm,
            "",
        );
        expect({ code: await node.exited, errors }).toEqual({ code: 0, errors: "" });
        console.log(output.trim());
    } finally {
        rmSync(dir, { recursive: true, force: true });
        capture.destroy();
        recorder.dispose();
        env.dispose();
        device.destroy();
    }
}, 120000);
