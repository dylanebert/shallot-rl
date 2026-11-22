import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

for (const task of [
    "cartpole",
    "humanoid",
    "go1",
    "op3",
    "op3-183",
    "ant",
    "ant-scaled",
    "berkeley-humanoid",
])
    test(`Node ${task} training-page curves and standard replay equality`, async () => {
        const dir = mkdtempSync(join(tmpdir(), "training-node-"));
        try {
            symlinkSync(join(import.meta.dir, "../node_modules"), join(dir, "node_modules"));
            const build = await Bun.build({
                entrypoints: [join(import.meta.dir, "training-page.node.ts")],
                outdir: dir,
                target: "node",
            });
            expect(build.success).toBe(true);
            const child = Bun.spawn(
                ["node", join(dir, "training-page.node.js"), process.execPath, task],
                {
                    stdout: "pipe",
                    stderr: "pipe",
                },
            );
            const [output, errors] = await Promise.all([
                new Response(child.stdout).text(),
                new Response(child.stderr).text(),
            ]);
            expect({ code: await child.exited, errors }).toEqual({ code: 0, errors: "" });
            console.log(output);
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 120000);
