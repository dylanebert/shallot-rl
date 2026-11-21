import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import os from "node:os";
import { setTimeout as sleep } from "node:timers/promises";

export interface GpuSample {
    localTime: string;
    timeMs: number;
    receivedMs: number;
    gpu: number;
    pid: number | null;
    type: string;
    sm: number | null;
    command: string;
    raw: string;
}

/** pmon -i 0 -s u -d 1 -o DT. A dash is unavailable, never imputed as zero. */
export function parseGpuSample(line: string, receivedMs = Date.now()): GpuSample | undefined {
    if (!line.trim() || line.trimStart().startsWith("#")) return;
    const fields = line.trim().split(/\s+/);
    const [date, time, gpu, pid, type, sm] = fields;
    if (fields.length < 12 || !/^\d{8}$/.test(date) || !/^\d\d:\d\d:\d\d$/.test(time))
        throw new Error(`Unrecognized pmon row: ${line}`);
    const localTime = `${date.slice(0, 4)}-${date.slice(4, 6)}-${date.slice(6)}T${time}`;
    const number = (value: string, dash: boolean) => {
        if (dash && value === "-") return null;
        if (!/^\d+$/.test(value)) throw new Error(`Unrecognized pmon number: ${line}`);
        return Number(value);
    };
    const result = {
        localTime,
        timeMs: new Date(localTime).getTime(),
        receivedMs,
        gpu: number(gpu, false)!,
        pid: number(pid, true),
        type,
        sm: number(sm, true),
        command: fields.slice(11).join(" "),
        raw: line,
    };
    if (!Number.isFinite(result.timeMs) || result.gpu !== 0 || (result.sm ?? 0) > 100)
        throw new Error(`Invalid pmon row: ${line}`);
    return result;
}

/** Only this process is the benchmark; a second GPU client, even a child, is foreign. */
export function competingGpu(sample: GpuSample, benchPid: number): boolean {
    return sample.pid !== benchPid && sample.sm !== null && sample.sm > 5;
}

export function usesExclusiveDeviceGate(host = os.hostname()): boolean {
    // Each dylan-gpu-<n> A10G workspace runs one GPU job at a time (strategy/harness/datadog.md).
    return /^dylan-gpu(-\d+)?$/.test(host);
}

export function requireOuterGpuGate(
    pid: string | undefined,
    held: string | undefined,
    command: string,
) {
    if (!pid || !/^[1-9]\d*$/.test(pid) || held !== "1" || !command.includes("/bench/gpu-run.ts"))
        throw new Error("This host requires the shared bench/gpu-run.ts supervisor");
}

interface GpuResult {
    valid: boolean;
    rows: number;
    cycles: number;
    maxForeignSm: number;
    errors: string[];
}

/** Port-only gate. Covers startup/warmup, every timed/profile window and a final drain.
 * pmon averages SM over its monitoring interval, not the process's lifetime. */
export class GpuLoadGate {
    private child?: ReturnType<typeof spawn>;
    private pending = "";
    private samples: GpuSample[] = [];
    private errors: string[] = [];
    private stopping?: Promise<GpuResult>;
    private closed = false;
    private delegated = false;
    private windows: { boundary: string; count: number; beginMs: number; endMs?: number }[] = [];

    constructor(
        private readonly benchPid: number,
        private readonly log: (value: unknown) => void,
    ) {}

    async start(): Promise<void> {
        if (usesExclusiveDeviceGate()) {
            const pid = process.env.GPU_RUN_SUPERVISOR_PID;
            const command =
                pid && /^[1-9]\d*$/.test(pid)
                    ? readFileSync(`/proc/${pid}/cmdline`, "utf8").replaceAll("\0", " ")
                    : "";
            requireOuterGpuGate(pid, process.env.GPU_FLOCK_HELD, command);
            this.delegated = true;
            this.log({
                label: "gpu-gate-delegated",
                supervisorPid: Number(pid),
                decision:
                    "outer supervisor exit determines GPU validity; no inner pmon on this headless host",
            });
            return;
        }
        this.log({
            label: "gpu-gate-policy",
            benchPid: this.benchPid,
            command: "nvidia-smi pmon -i 0 -s u -d 1 -o DT",
            foreignSmThresholdExclusive: 5,
            scope: "whole monitor lifetime: warmup, timed rollouts, profile, final drain",
            dash: "unavailable, not zero",
            warp: "not gated or remeasured; recorded referent unchanged",
        });
        this.child = spawn("nvidia-smi", ["pmon", "-i", "0", "-s", "u", "-d", "1", "-o", "DT"]);
        this.child.stdout!.setEncoding("utf8");
        this.child.stdout!.on("data", (chunk: string) => {
            this.pending += chunk;
            let end: number;
            while ((end = this.pending.indexOf("\n")) !== -1) {
                this.accept(this.pending.slice(0, end));
                this.pending = this.pending.slice(end + 1);
            }
        });
        this.child.stderr!.on("data", (chunk) =>
            this.error(`pmon stderr: ${chunk.toString().trim()}`),
        );
        this.child.on("error", (error) => this.error(error.message));
        this.child.on("close", (code, signal) => {
            if (this.pending.trim()) this.accept(this.pending);
            this.pending = "";
            this.closed = true;
            if (!this.stopping) this.error(`pmon exited early: ${code}/${signal}`);
        });
        const deadline = Date.now() + 10000;
        // The next timestamp closes the preceding cycle; wait for three timestamps
        // so at least two cycles have arrived before the first timed window.
        while (new Set(this.samples.map((s) => s.localTime)).size < 3) {
            if (this.errors.length || this.closed || Date.now() > deadline) {
                this.error("pmon did not establish interval coverage");
                this.child.kill();
                throw new Error(this.errors.join("; "));
            }
            await sleep(50);
        }
    }

    window(boundary: string, edge: "begin" | "end", count: number): void {
        const timeMs = Date.now();
        if (edge === "begin") this.windows.push({ boundary, count, beginMs: timeMs });
        else {
            const window = this.windows.findLast(
                (w) => w.boundary === boundary && w.count === count && w.endMs === undefined,
            );
            if (!window) this.error("GPU window end without begin");
            else window.endMs = timeMs;
        }
        this.log({ label: "gpu-window", boundary, edge, count, timeMs });
    }

    stop(): Promise<GpuResult> {
        if (this.delegated)
            return Promise.resolve({
                valid: true,
                rows: 0,
                cycles: 0,
                maxForeignSm: 0,
                errors: [],
            });
        this.stopping ??= this.finish();
        return this.stopping;
    }

    private async finish(): Promise<GpuResult> {
        const lastWindowEnd = Date.now();
        // Let an interval spanning the final window finish, plus a further timestamp
        // to close its group. No GPU work is timed during this drain.
        const deadline = Date.now() + 10000;
        while (!this.closed && !this.samples.some((s) => s.timeMs > lastWindowEnd + 2000)) {
            if (Date.now() > deadline) {
                this.error("pmon final interval coverage timed out");
                break;
            }
            await sleep(50);
        }
        this.child?.kill();
        while (this.child && !this.closed) await sleep(10);
        const times = [...new Set(this.samples.map((s) => s.timeMs))].sort((a, b) => a - b);
        for (let i = 1; i < times.length; i++)
            if (times[i] - times[i - 1] > 2000) this.error("pmon interval gap exceeds two seconds");
        if (!this.samples.some((s) => s.pid === this.benchPid && s.sm !== null))
            this.error("pmon never reported numeric benchmark SM utilization");
        for (const window of this.windows) {
            // pmon source timestamps have one-second resolution. Require bracketing
            // samples plus numeric benchmark attribution in the overlapping cycles.
            const covered =
                window.endMs !== undefined &&
                times[0] <= window.beginMs &&
                times.at(-1)! > window.endMs + 1000 &&
                this.samples.some(
                    (s) =>
                        s.pid === this.benchPid &&
                        s.sm !== null &&
                        s.timeMs >= window.beginMs - 1000 &&
                        s.timeMs <= window.endMs! + 1000,
                );
            this.log({ label: "gpu-window-coverage", ...window, covered });
            if (!covered) this.error(`Missing GPU window coverage: ${window.boundary}`);
        }
        const foreign = this.samples.filter((s) => s.pid !== this.benchPid && s.sm !== null);
        const result = {
            valid: !this.errors.length && !this.samples.some((s) => competingGpu(s, this.benchPid)),
            rows: this.samples.length,
            cycles: times.length,
            maxForeignSm: Math.max(0, ...foreign.map((s) => s.sm!)),
            errors: this.errors,
        };
        this.log({ label: "gpu-gate-result", ...result });
        return result;
    }

    private accept(line: string): void {
        try {
            const sample = parseGpuSample(line);
            if (!sample) return;
            this.samples.push(sample);
            this.log({
                label: "gpu-load",
                ...sample,
                foreignViolation: competingGpu(sample, this.benchPid),
            });
        } catch (error) {
            this.error(String(error));
        }
    }

    private error(message: string): void {
        this.errors.push(message);
        this.log({ label: "gpu-gate-error", message });
    }
}
