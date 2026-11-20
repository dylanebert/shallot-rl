import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { frameBytes, parseHeader, readFrame, recordHeaderFromCounts } from "../src/record";
import { recordFixture } from "./record-fixture";

test("cartpole record decodes every pose, action and reward; Node replays every frame", async () => {
    const header = recordHeaderFromCounts({
        resultBytes: 60,
        actions: 1,
        bodies: 3,
        numEnvs: 4,
        worlds: 2,
        policy: "test",
        seed: 0,
    });
    const size = frameBytes(header);
    const [prefix, ...expected] = recordFixture(header, 605);
    const dir = mkdtempSync(join(tmpdir(), "shallot-replay-"));
    try {
        const bytes = Buffer.concat([prefix, ...expected]);
        expect(parseHeader(bytes)).toEqual(header);
        expect(bytes.length).toBe(256 + 605 * size);
        for (let step = 0; step < expected.length; step++) {
            const actual = bytes.subarray(256 + step * size, 256 + (step + 1) * size);
            const decoded = readFrame(header, actual);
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
        expect(readFrame(header, expected[599])[0].ended).toBe(true);
        expect(readFrame(header, expected[600])[0].episodeStep).toBe(1);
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
    }
}, 120000);
