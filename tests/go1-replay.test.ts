import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";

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

test("Node recorded Go1 poses equal the rollout", async () => {
    const dir = mkdtempSync(join(tmpdir(), "go1-replay-"));
    try {
        const file = join(dir, "rollout.slrl");
        await run([
            process.execPath,
            "cli.ts",
            "run",
            "go1",
            "--worlds",
            "4",
            "--steps",
            "125",
            "--record",
            file,
        ]);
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
