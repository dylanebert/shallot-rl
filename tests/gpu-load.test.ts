import { expect, test } from "bun:test";
import {
    competingGpu,
    parseGpuSample,
    requireOuterGpuGate,
    usesExclusiveDeviceGate,
} from "../bench/gpu-load";

test("headless delegation requires a live supervisor command and lock contract", () => {
    expect(() =>
        requireOuterGpuGate("123", "1", "bun /scratch/bench/gpu-run.ts command"),
    ).not.toThrow();
    for (const [pid, held, command] of [
        [undefined, "1", "bun /scratch/bench/gpu-run.ts"],
        ["bad", "1", "bun /scratch/bench/gpu-run.ts"],
        ["123", undefined, "bun /scratch/bench/gpu-run.ts"],
        ["123", "1", "bun unrelated.ts"],
    ])
        expect(() => requireOuterGpuGate(pid, held, command!)).toThrow();
});

const row = (pid: string, sm: string, command = "client") =>
    ` 20261113 15:03:05 0 ${pid} C+G ${sm} 2 - - - - ${command}`;

test("pmon parses interval SM and preserves the raw row and command", () => {
    const raw = row("21", "37", "client with arguments");
    const sample = parseGpuSample(raw, 123)!;
    expect(sample).toMatchObject({
        pid: 21,
        sm: 37,
        gpu: 0,
        receivedMs: 123,
        raw,
        command: "client with arguments",
    });
    expect(sample.localTime).toBe("2026-11-13T15:03:05");
});

test("GPU gate excludes only the benchmark PID; foreign 6 rejects and 5 passes", () => {
    expect(competingGpu(parseGpuSample(row("21", "99"))!, 21)).toBe(false);
    expect(competingGpu(parseGpuSample(row("22", "6"))!, 21)).toBe(true);
    expect(competingGpu(parseGpuSample(row("22", "5"))!, 21)).toBe(false);
});

test("pmon dashes remain unavailable, not numeric zero", () => {
    const sample = parseGpuSample(row("-", "-", "-"))!;
    expect(sample.pid).toBeNull();
    expect(sample.sm).toBeNull();
    expect(competingGpu(sample, 21)).toBe(false);
    expect(parseGpuSample("# gpu pid type sm mem")).toBeUndefined();
});

test("malformed pmon metrics fail rather than qualifying an unreadable monitor", () => {
    expect(() => parseGpuSample(row("22", "unknown"))).toThrow();
    expect(() => parseGpuSample(row("22", "101"))).toThrow();
    expect(() => parseGpuSample("GPU process monitoring is not supported")).toThrow();
    expect(() => parseGpuSample(row("22", "7").replace("15:03:05 0", "15:03:05 1"))).toThrow();
});

test("every dylan-gpu-<n> A10G workspace takes the exclusive device gate, and no other host does", () => {
    for (const host of ["dylan-gpu", "dylan-gpu-2", "dylan-gpu-3", "dylan-gpu-12"])
        expect(usesExclusiveDeviceGate(host)).toBe(true);
    for (const host of ["dylan-sandbox", "dylan-judge", "dylan-gpu-x", "my-dylan-gpu"])
        expect(usesExclusiveDeviceGate(host)).toBe(false);
});
