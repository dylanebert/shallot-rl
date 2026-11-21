import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";
import { ANT_RESULT_LAYOUT } from "../src/ant-task";
import { BERKELEY_RESULT } from "../src/berkeley-task";
import { OP3_RESULT } from "../src/op3-task";
import {
    ANT_RECORD_SHAPE,
    BERKELEY_RECORD_SHAPE,
    GO1_RESULT_WORDS,
    OP3_RECORD_SHAPE,
    recordHeaderFromCounts,
} from "../src/record";
import { recordFixture } from "./record-fixture";

async function run(args: string[]) {
    const child = Bun.spawn(args, { stdout: "pipe", stderr: "pipe" });
    const [code, stdout, stderr] = await Promise.all([
        child.exited,
        new Response(child.stdout).text(),
        new Response(child.stderr).text(),
    ]);
    const errors = stderr.replace(
        /^Warning: maxDynamic(?:Uniform|Storage)BuffersPerPipelineLayout artificially reduced from 500000 to 16 to fit dynamic offset allocation limit\.\r?\n/gm,
        "",
    );
    expect({ code, errors }).toEqual({ code: 0, errors: "" });
    return stdout;
}

for (const [task, resultWords, actions, bodies] of [
    ["Berkeley", BERKELEY_RESULT.stride, BERKELEY_RECORD_SHAPE[1], BERKELEY_RECORD_SHAPE[2]],
    ["Go1", GO1_RESULT_WORDS, 12, 14],
    ["OP3", OP3_RESULT.stride, OP3_RECORD_SHAPE[1], OP3_RECORD_SHAPE[2]],
    ["Ant", ANT_RESULT_LAYOUT.stride, ANT_RECORD_SHAPE[1], ANT_RECORD_SHAPE[2]],
] as const)
    test(`Node recorded ${task} poses${task === "Ant" ? "" : " and commands"} equal the record`, async () => {
        const dir = mkdtempSync(join(tmpdir(), "go1-replay-"));
        try {
            const file = join(dir, "rollout.slrl");
            const header = recordHeaderFromCounts({
                resultBytes: resultWords * 4,
                actions,
                bodies,
                numEnvs: 4,
                worlds: 4,
                policy: "test",
                seed: 0,
            });
            expect(
                await Bun.write(file, Buffer.concat(recordFixture(header, 125))),
            ).toBeGreaterThan(256);
            symlinkSync(join(import.meta.dir, "../node_modules"), join(dir, "node_modules"));
            const build = await Bun.build({
                entrypoints: [join(import.meta.dir, "replay.node.ts")],
                outdir: dir,
                target: "node",
                external: ["webgpu"],
                plugins: [shallot({ root: import.meta.dir })],
            });
            expect(build.success).toBe(true);
            console.log((await run(["node", join(dir, "replay.node.js"), file])).trim());
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 120000);
