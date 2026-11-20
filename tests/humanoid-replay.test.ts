import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";
import { recordHeaderFromCounts } from "../src/record";
import { recordFixture } from "./record-fixture";

test("Node recorded humanoid poses equal the record", async () => {
    const dir = mkdtempSync(join(tmpdir(), "humanoid-replay-"));
    try {
        const file = join(dir, "rollout.slrl");
        const header = recordHeaderFromCounts({
            resultBytes: 556,
            actions: 21,
            bodies: 14,
            numEnvs: 4,
            worlds: 4,
            policy: "test",
            seed: 0,
        });
        expect(await Bun.write(file, Buffer.concat(recordFixture(header, 125)))).toBeGreaterThan(
            256,
        );
        symlinkSync(join(import.meta.dir, "../node_modules"), join(dir, "node_modules"));
        const build = await Bun.build({
            entrypoints: [join(import.meta.dir, "replay.node.ts")],
            outdir: dir,
            target: "node",
            external: ["webgpu"],
            plugins: [shallot({ root: import.meta.dir })],
        });
        expect(build.success).toBe(true);
        const child = Bun.spawn(["node", join(dir, "replay.node.js"), file], {
            stdout: "pipe",
            stderr: "pipe",
        });
        const output = await new Response(child.stdout).text();
        const stderr = (await new Response(child.stderr).text()).replace(
            /^Warning: maxDynamic(?:Uniform|Storage)BuffersPerPipelineLayout artificially reduced from 500000 to 16 to fit dynamic offset allocation limit\.\r?\n/gm,
            "",
        );
        expect({ code: await child.exited, stderr }).toEqual({ code: 0, stderr: "" });
        console.log(output.trim());
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
}, 120000);
