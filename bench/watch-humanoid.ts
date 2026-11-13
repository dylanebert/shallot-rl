import { spawn } from "node:child_process";
import { appendFileSync, createWriteStream, mkdirSync } from "node:fs";
import { setTimeout as sleep } from "node:timers/promises";
import { competingGpu, parseGpuSample } from "./gpu-load";
import { hostLoad } from "./load";

// No GPU work while waiting. Raw samples are retained by the benchmarks only.
const [physics, environment, output] = process.argv.slice(2);
if (!physics || !environment || !output)
    throw new Error("Expected physics repo, RL repo, output directory");
mkdirSync(output, { recursive: true });
process.env.BENCH_ROOT_PID = String(process.pid);
const log = (value: unknown) => console.log(JSON.stringify(value));
let quietSince = Date.now();
let lastGpu = 0;
let maxGpu = 0;
let maxCpu = 0;
let pending = "";
let failed = false;
const monitor = spawn("nvidia-smi", ["pmon", "-i", "0", "-s", "u", "-d", "1", "-o", "DT"]);
monitor.stdout.setEncoding("utf8");
monitor.stdout.on("data", (chunk: string) => {
    pending += chunk;
    let end: number;
    while ((end = pending.indexOf("\n")) !== -1) {
        const line = pending.slice(0, end);
        pending = pending.slice(end + 1);
        try {
            const sample = parseGpuSample(line);
            if (!sample) continue;
            const now = Date.now();
            if (lastGpu && now - lastGpu > 2500) quietSince = now;
            lastGpu = now;
            maxGpu = Math.max(maxGpu, sample.sm ?? 0);
            if (competingGpu(sample, process.pid)) quietSince = now;
        } catch {
            failed = true;
        }
    }
});
monitor.stderr.on("data", () => {
    failed = true;
});
monitor.on("error", () => {
    failed = true;
});
monitor.on("close", () => {
    failed = true;
});
const deadline = Date.now() + 12 * 3600000;
let nextSummary = Date.now();
let ready = false;
log({
    label: "watch-start",
    pid: process.pid,
    deadline: new Date(deadline).toISOString(),
    physics,
    environment,
    policy: "continuous 600s CPU<=100%, foreign GPU SM<=5%; exactly four physics then four environment attempts; no replacement",
});
while (Date.now() < deadline && !failed) {
    const cpu = hostLoad().competingCpu;
    maxCpu = Math.max(maxCpu, cpu);
    await sleep(10);
    const now = Date.now();
    if (cpu > 100 || !lastGpu || now - lastGpu > 2500) quietSince = now;
    if (now >= nextSummary) {
        log({
            label: "waiting",
            time: new Date(now).toISOString(),
            quietSeconds: (now - quietSince) / 1000,
            maxCpu,
            maxGpu,
        });
        maxCpu = 0;
        maxGpu = 0;
        nextSummary = now + 60000;
    }
    if (now - quietSince >= 600000) {
        ready = true;
        break;
    }
}
monitor.kill();
if (!ready) {
    log({
        label: "watch-ended",
        reason: failed ? "monitor failed" : "12-hour expiry",
        time: new Date().toISOString(),
    });
    process.exit(1);
}
log({ label: "fired", time: new Date().toISOString() });
for (const kind of ["physics", "environment"]) {
    for (let attempt = 1; attempt <= 4; attempt++) {
        const path = `${output}/${kind}-${attempt}.log`;
        const file = createWriteStream(path);
        const args =
            kind === "physics"
                ? ["bench/cartpole.ts", "humanoid", "2048"]
                : ["bench/environment.ts", "humanoid", "2048"];
        const start = new Date().toISOString();
        const child = spawn("timeout", ["3600", "bun", ...args], {
            cwd: kind === "physics" ? physics : environment,
            env: process.env,
            stdio: ["ignore", "pipe", "pipe"],
        });
        child.stdout.pipe(file, { end: false });
        child.stderr.pipe(file, { end: false });
        const code = await new Promise<number | null>((resolve) => child.on("close", resolve));
        file.end();
        const result = { kind, attempt, start, end: new Date().toISOString(), code, path };
        appendFileSync(`${output}/outcomes.jsonl`, `${JSON.stringify(result)}\n`);
        log(result);
    }
}
log({ label: "complete", time: new Date().toISOString() });
