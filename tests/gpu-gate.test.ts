import { afterEach, beforeEach, expect, test } from "bun:test";
import { rmSync } from "node:fs";
import { join } from "node:path";
import { GpuLoadGate } from "../bench/gpu-load";
import { BENCH, fakeMonitor, own } from "./gpu-monitor";

const path = process.env.PATH;
let fake: ReturnType<typeof fakeMonitor>;
beforeEach(() => {
    fake = fakeMonitor();
    process.env.PATH = `${fake.dir}:${path}`;
});
afterEach(() => {
    process.env.PATH = path;
    fake.remove();
});

async function gated() {
    const logged: { label: string; covered?: boolean }[] = [];
    const gate = new GpuLoadGate(BENCH, (value) => logged.push(value as { label: string }));
    await gate.start();
    gate.window("timed", "begin", 1);
    gate.window("timed", "end", 1);
    const [result, again] = await Promise.all([gate.stop(), gate.stop()]);
    expect(again).toBe(result);
    return { ...result, logged };
}

test("a benchmark alone on the GPU, its window covered, is valid", async () => {
    fake.monitor(() => [own, "77 C 5"]);
    const { valid, errors, cycles, rows, maxForeignSm, logged } = await gated();
    expect({ valid, errors, cycles, rows, maxForeignSm }).toEqual({
        valid: true,
        errors: [],
        cycles: 12,
        rows: 24,
        maxForeignSm: 5,
    });
    expect(logged.filter(({ label }) => label === "gpu-window-coverage")).toEqual([
        expect.objectContaining({ boundary: "timed", covered: true }),
    ]);
});

test.each([
    ["another client's work", () => [own, "77 C 6"], undefined],
    ["a benchmark it never saw", () => ["77 C 1"], "pmon never reported numeric benchmark SM"],
    ["a benchmark it could not measure", () => [`${BENCH} C -`], "pmon never reported numeric"],
    ["a row it cannot read", (s: number) => [s === 5 ? `${BENCH} C x` : own], "Unrecognized pmon"],
    [
        "a window it could not measure",
        (s: number) => [s < 8 ? `${BENCH} C -` : own],
        "Missing GPU window coverage: timed",
    ],
    ["a gap in its samples", (s: number) => (s > 4 && s < 8 ? [] : [own]), "gap exceeds two"],
] as const)("a run is invalid for %s", async (_, rows, message) => {
    fake.monitor(rows as (second: number) => string[]);
    const { valid, errors } = await gated();
    expect(valid).toBe(false);
    if (message) expect(errors.join()).toContain(message);
    else expect(errors).toEqual([]);
});

test("a monitor that ends, or is missing, stops a run before it begins", async () => {
    fake.monitor((second) => (second < 2 ? [own] : []), "");
    await expect(gated()).rejects.toThrow("pmon did not establish interval coverage");
    rmSync(join(fake.dir, "nvidia-smi"));
    process.env.PATH = fake.dir;
    await expect(gated()).rejects.toThrow("nvidia-smi");
});

test("a window closed without opening, or never closed, is invalid", async () => {
    for (const edges of [["end"], ["begin"]] as const) {
        fake.monitor(() => [own]);
        const gate = new GpuLoadGate(BENCH, () => {});
        await gate.start();
        for (const edge of edges) gate.window("timed", edge, 1);
        expect((await gate.stop()).valid).toBe(false);
    }
});
