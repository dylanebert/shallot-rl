import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { recordFixture, taskHeader } from "./record-fixture";

const start = (...args: string[]) =>
    Bun.spawn([process.execPath, join(import.meta.dir, "../cli.ts"), ...args], {
        stdout: "pipe",
        stderr: "pipe",
    });

test("the command line watches a record at the address it prints, and explains what it cannot do", async () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const file = join(dir, "go1.slrl");
    writeFileSync(file, Buffer.concat(recordFixture(taskHeader("go1", 1), 2)));
    const watch = start("watch", file, "--port", "0");
    try {
        const ended = async (...args: string[]) => {
            const child = start(...args);
            const [out, error] = await Promise.all(
                [child.stdout, child.stderr].map((stream) => new Response(stream).text()),
            );
            return { code: await child.exited, out, error };
        };
        const [help, unknown] = await Promise.all([ended("--help"), ended("standard", "walker")]);
        expect(help).toMatchObject({ code: 0, error: "" });
        expect(help.out).toContain("bun run cli watch <record-or-run-directory>");
        expect(unknown).toEqual({ code: 1, out: "", error: help.out });
        let out = "";
        for await (const chunk of watch.stdout) {
            out += new TextDecoder().decode(chunk);
            if (out.includes("\n")) break;
        }
        const url = out.match(/^Replay (.*): (http:\/\/127\.0\.0\.1:\d+\/)\n$/);
        expect(url?.[1]).toBe(file);
        expect((await fetch(new URL("/record?length=1", url![2]))).status).toBe(200);
    } finally {
        watch.kill();
        rmSync(dir, { recursive: true, force: true });
    }
}, 20_000);
