import { expect, test } from "bun:test";
import { afterExit, idleSample } from "../bench/gpu-run";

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
