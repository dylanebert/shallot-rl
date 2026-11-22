import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import os from "node:os";
import { setTimeout as sleep } from "node:timers/promises";
import { GpuLoadGate, usesExclusiveDeviceGate } from "./gpu-load";

export function idleSample(sm: string, apps: string): boolean {
    const value = sm.trim();
    if (!/^\d+$/.test(value) || Number(value) > 100)
        throw new Error(`Unreadable device SM: ${value}`);
    return Number(value) <= 5 && apps.trim() === "";
}

export async function afterExit(apps: string, wait: (ms: number) => Promise<unknown> = sleep) {
    if (apps.trim()) throw new Error("Compute app listed after benchmark exit");
    // utilization.gpu includes up to one second of past work (nvidia-smi manual).
    await wait(1000);
}

async function query(args: string[]): Promise<string> {
    const child = Bun.spawn(["nvidia-smi", ...args], {
        stdout: "pipe",
        stderr: "pipe",
        timeout: 5000,
    });
    const [stdout, stderr, code] = await Promise.all([
        new Response(child.stdout).text(),
        new Response(child.stderr).text(),
        child.exited,
    ]);
    if (code || stderr.trim()) throw new Error(`nvidia-smi failed: ${code}: ${stderr}`);
    return stdout;
}

const log = (value: unknown) => console.log(JSON.stringify(value));

async function idle(edge: string) {
    const start = performance.now();
    let samples = 0;
    // Ten seconds of device observations, including both boundary samples.
    for (;;) {
        const [sm, apps] = await Promise.all([
            query(["-i", "0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]),
            query(["-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]),
        ]);
        const valid = idleSample(sm, apps);
        log({
            label: "device-idle",
            edge,
            time: new Date().toISOString(),
            sm: sm.trim(),
            apps: apps.trim(),
            valid,
        });
        if (!valid) throw new Error(`Device not idle at ${edge}`);
        samples++;
        if (performance.now() - start >= 10000) break;
        await sleep(Math.min(1000, 10000 - (performance.now() - start)));
    }
    log({
        label: "device-idle-result",
        edge,
        samples,
        seconds: (performance.now() - start) / 1000,
    });
}

async function run(args: string[]): Promise<number> {
    // Other hosts require attributable pmon samples; unavailable telemetry fails closed.
    const headless = usesExclusiveDeviceGate();
    if (headless && process.env.GPU_FLOCK_HELD !== "1") {
        const child = spawn(
            "flock",
            // A run wrapped in its own `flock ~/.gpu.lock` would wait here forever on the lock its parent holds.
            [
                "-w",
                "1800",
                "-E",
                "75",
                os.homedir() + "/.gpu.lock",
                process.execPath,
                import.meta.path,
                ...args,
            ],
            {
                stdio: "inherit",
                env: { ...process.env, GPU_FLOCK_HELD: "1" },
            },
        );
        return await new Promise<number>((resolve, reject) => {
            child.on("error", reject);
            child.on("exit", (code) => {
                if (code === 75)
                    console.error(
                        "gpu-run: ~/.gpu.lock stayed held for 30 min; gpu-run.ts takes the lock itself, so do not wrap it in flock",
                    );
                resolve(code ?? 1);
            });
        });
    }
    log({
        label: "gpu-policy",
        host: os.hostname(),
        mode: headless ? "exclusive-device-idle" : "pmon",
        thresholdExclusive: 5,
        lock: headless ? os.homedir() + "/.gpu.lock" : null,
        after: headless
            ? "process exit, empty compute-app list, 1s delay, full 10s idle window"
            : null,
    });
    if (headless) await idle("before");
    const child = spawn("bash", ["-c", 'read -r ready; exec "$@"', "gpu-run", ...args], {
        stdio: ["pipe", "inherit", "inherit"],
        env: {
            ...process.env,
            BENCH_ROOT_PID: process.env.BENCH_ROOT_PID ?? String(process.pid),
            ...(headless ? { GPU_RUN_SUPERVISOR_PID: String(process.pid) } : {}),
        },
    });
    const exited = new Promise<number>((resolve, reject) => {
        child.on("error", reject);
        child.on("exit", (code) => resolve(code ?? 1));
    });
    const gate = headless ? undefined : new GpuLoadGate(child.pid!, log);
    try {
        await gate?.start();
        gate?.window("reference-process", "begin", 2048);
        const start = performance.now();
        child.stdin!.end("ready\n");
        const code = await exited;
        log({
            label: "gpu-process-wall",
            seconds: (performance.now() - start) / 1000,
            code,
            pid: child.pid,
            timeMs: Date.now(),
            procExists: os.platform() === "linux" ? existsSync(`/proc/${child.pid}`) : null,
        });
        gate?.window("reference-process", "end", 2048);
        if (headless) {
            const apps = await query([
                "-i",
                "0",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ]);
            log({ label: "after-exit-apps", timeMs: Date.now(), apps: apps.trim() });
            await afterExit(apps);
            await idle("after");
        }
        const result = await gate?.stop();
        return code || Number(result?.valid === false);
    } catch (error) {
        child.kill();
        await gate?.stop();
        throw error;
    }
}

if (import.meta.main) {
    const args = process.argv.slice(2);
    if (!args.length) throw new Error("Usage: bun bench/gpu-run.ts <command> [arguments...]");
    if (args.length === 1 && args[0] === "--idle-check") await idle("proof");
    else process.exitCode = await run(args);
}
