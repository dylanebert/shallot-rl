import { expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { afterExit, idleSample } from "../bench/gpu-run";
import { fakeMonitor, own } from "./gpu-monitor";

test("after-window waits a full sample period after an empty app list", async () => {
    const waits: number[] = [];
    await afterExit("\n", async (ms) => {
        waits.push(ms);
    });
    expect(waits).toEqual([1000]);
});

test("listed app at exit rejects before the after-window delay", async () => {
    const waits: number[] = [];
    await expect(
        afterExit("123\n", async (ms) => {
            waits.push(ms);
        }),
    ).rejects.toThrow();
    expect(waits).toEqual([]);
});

test("headless idle gate rejects SM above five", () => {
    expect(idleSample("5\n", "")).toBe(true);
    expect(idleSample("6", "")).toBe(false);
});

test("headless idle gate rejects any listed compute app", () => {
    expect(idleSample("0", "123\n")).toBe(false);
});

test("headless idle gate rejects unavailable or malformed telemetry", () => {
    for (const sm of ["-", "", "N/A", "0\n0", "101"]) expect(() => idleSample(sm, "")).toThrow();
});

test("gpu-run ends as its command did, and is red for a run its monitor cannot vouch for", async () => {
    const { dir, monitor, remove } = fakeMonitor();
    try {
        const gpuRun = async (...command: string[]) => {
            const script = join(import.meta.dir, "../bench/gpu-run.ts");
            // The monitor's rows are in the test's clock, which Bun sets to UTC.
            const env = {
                ...process.env,
                TZ: "UTC",
                PATH: `${dir}:${process.env.PATH}`,
                SIBLING: "1",
            };
            const child = Bun.spawn([process.execPath, script, ...command], {
                env,
                stdout: "ignore",
                stderr: "ignore",
            });
            return await child.exited;
        };
        monitor(() => [own]);
        const codes = ["exit 0", "exit 3", "kill -9 $$"].map((line) => gpuRun("sh", "-c", line));
        expect(await Promise.all(codes)).toEqual([0, 3, 1]);
        monitor(() => [own, "77 C 6"]);
        expect(await gpuRun("true")).toBe(1);
        monitor(() => [], "");
        const ran = join(dir, "ran");
        expect(await gpuRun("touch", ran)).not.toBe(0);
        expect(existsSync(ran)).toBe(false);
    } finally {
        remove();
    }
});
