import { expect, test } from "bun:test";
import { competingProcesses, intervalProcesses } from "../bench/load";

const process = (pid: number, ppid: number, cpuSeconds = 0, cpu = 0) => ({
    pid,
    ppid,
    cpuSeconds,
    cpu,
    key: `${pid}`,
    args: `p${pid}`,
});

test("only processes outside the benchmark's tree compete, busiest first", () => {
    // 12 descends from 10 through 11, and is listed before its parent.
    const all = [process(12, 11, 0, 90), process(11, 10, 0, 80), process(10, 1, 0, 70)];
    const others = [1, 2, 3, 4, 5, 6].map((i) => process(20 + i, 1, 0, i));
    expect(competingProcesses([...all, ...others], 10).map(({ pid }) => pid)).toEqual([
        26, 25, 24, 23, 22,
    ]);
});

test("a process is charged what it used in the interval, whether it began, ran through or ended", () => {
    const samples = [
        [process(10, 1, 5), process(20, 1, 100), process(21, 1, 7)],
        [process(10, 1, 6), process(20, 1, 100.5), process(22, 1, 0.25), process(30, 10, 3)],
        // 30's parent has gone, and it is still the benchmark's own.
        [process(20, 1, 101), process(30, 1, 9)],
    ];
    expect(intervalProcesses(samples, 2, 10).map(({ pid, cpu }) => [pid, cpu])).toEqual([
        [20, 50],
        [22, 12.5],
        [21, 0],
    ]);
});
