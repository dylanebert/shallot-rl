import { expect, test } from "bun:test";
import { idleSample } from "../bench/gpu-run";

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
