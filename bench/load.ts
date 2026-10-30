import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import os from "node:os";

export interface LoadProcess {
    pid: number;
    ppid: number;
    cpu: number;
    args: string;
}
interface CpuProcess extends LoadProcess {
    key: string;
    cpuSeconds: number;
}

function ownProcesses(processes: LoadProcess[], own: Set<number>) {
    let previous = 0;
    while (previous !== own.size) {
        previous = own.size;
        for (const p of processes) if (own.has(p.ppid)) own.add(p.pid);
    }
}

/** Exclude the explicitly identified benchmark wrapper and its complete process tree. */
export function competingProcesses(processes: LoadProcess[], rootPid: number): LoadProcess[] {
    const own = new Set([rootPid]);
    ownProcesses(processes, own);
    return processes
        .filter((p) => !own.has(p.pid))
        .toSorted((a, b) => b.cpu - a.cpu)
        .slice(0, 5);
}

/** Retain the last observation of exited processes; new processes start at zero CPU. */
export function intervalProcesses(
    samples: CpuProcess[][],
    elapsedSeconds: number,
    rootPid: number,
) {
    const own = new Set([rootPid]);
    const initial = new Map(samples[0]!.map((p) => [p.key, p.cpuSeconds]));
    const last = new Map<string, CpuProcess>();
    for (const sample of samples) {
        ownProcesses(sample, own);
        for (const p of sample) last.set(p.key, p);
    }
    return [...last.values()]
        .filter((p) => !own.has(p.pid))
        .map((p) => ({
            pid: p.pid,
            ppid: p.ppid,
            args: p.args,
            cpu: (Math.max(0, p.cpuSeconds - (initial.get(p.key) ?? 0)) / elapsedSeconds) * 100,
            lifetimeCpu: p.cpu,
        }))
        .toSorted((a, b) => b.cpu - a.cpu)
        .slice(0, 5);
}

function snapshot(ticks: number): CpuProcess[] {
    if (os.platform() === "linux") {
        const uptime = Number(readFileSync("/proc/uptime", "utf8").split(" ")[0]);
        const result: CpuProcess[] = [];
        for (const pid of readdirSync("/proc").filter((p) => /^\d+$/.test(p))) {
            try {
                const stat = readFileSync(`/proc/${pid}/stat`, "utf8");
                const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
                const cpuSeconds = (Number(fields[11]) + Number(fields[12])) / ticks;
                const start = Number(fields[19]);
                const age = uptime - start / ticks;
                result.push({
                    pid: Number(pid),
                    ppid: Number(fields[1]),
                    key: `${pid}/${start}`,
                    cpuSeconds,
                    cpu: age > 0 ? (100 * cpuSeconds) / age : 0,
                    args:
                        readFileSync(`/proc/${pid}/cmdline`, "utf8").replaceAll("\0", " ").trim() ||
                        stat.slice(stat.indexOf("(") + 1, stat.lastIndexOf(")")),
                });
            } catch (error) {
                if (
                    !["ENOENT", "ESRCH", "EACCES"].includes(
                        (error as NodeJS.ErrnoException).code ?? "",
                    )
                )
                    throw error;
            }
        }
        return result;
    }
    return execFileSync("ps", ["-axo", "pid=,ppid=,time=,%cpu=,args="])
        .toString()
        .trim()
        .split("\n")
        .map((line) => {
            const match = line.trim().match(/^(\d+)\s+(\d+)\s+([\d:.-]+)\s+([\d.]+)\s+(.+)$/)!;
            const [days, clock] = match[3]!.includes("-") ? match[3]!.split("-") : ["0", match[3]!];
            const time = clock!.split(":").map(Number);
            const cpuSeconds =
                Number(days) * 86400 + time.reduce((seconds, field) => seconds * 60 + field, 0);
            return {
                pid: Number(match[1]),
                ppid: Number(match[2]),
                key: match[1]!,
                cpuSeconds,
                cpu: Number(match[4]),
                args: match[5]!,
            };
        });
}

/** One-second CPU-time delta; 50ms polls retain the last-seen CPU of processes that exit. */
export function hostLoad() {
    const rootPid = Number(process.env.BENCH_ROOT_PID ?? process.pid);
    if (!Number.isSafeInteger(rootPid) || rootPid < 1) throw new Error("Invalid BENCH_ROOT_PID");
    const ticks =
        os.platform() === "linux" ? Number(execFileSync("getconf", ["CLK_TCK"]).toString()) : 1;
    const start = performance.now();
    const samples = [snapshot(ticks)];
    const wait = new Int32Array(new SharedArrayBuffer(4));
    do {
        Atomics.wait(wait, 0, 0, 50);
        samples.push(snapshot(ticks));
    } while (performance.now() - start < 1000);
    const intervalSeconds = (performance.now() - start) / 1000;
    const processes = intervalProcesses(samples, intervalSeconds, rootPid);
    const oldProcesses = samples.map((sample) => competingProcesses(sample, rootPid));
    const lifetimeProcesses = oldProcesses.toSorted(
        (a, b) => b.reduce((s, p) => s + p.cpu, 0) - a.reduce((s, p) => s + p.cpu, 0),
    )[0]!;
    return {
        time: new Date().toISOString(),
        load1: os.loadavg()[0],
        benchmarkRootPid: rootPid,
        intervalSeconds,
        pollCount: samples.length,
        processes,
        competingCpu: processes.reduce((sum, p) => sum + p.cpu, 0),
        lifetimeCompetingCpuPeak: lifetimeProcesses.reduce((sum, p) => sum + p.cpu, 0),
        lifetimeProcesses,
    };
}

if (import.meta.main) console.log(JSON.stringify(hostLoad()));
