import { deepStrictEqual } from "node:assert";
import os from "node:os";
import { GO1_RESULT_LAYOUT as R } from "@dylanebert/shallot-rl";
import { hostLoad } from "../node_modules/@dylanebert/shallot-rl/bench/load";
import { CudaGo1Task } from "../src/go1-task";

// Wide runs: bun node_modules/@dylanebert/shallot-rl/bench/gpu-run.ts bun bench/go1-environment.ts
const mode = process.argv[2];
if (mode !== undefined && mode !== "--smoke" && mode !== "--profile")
    throw new Error("Expected --smoke or --profile");
const worlds = mode === "--smoke" ? 64 : 8192;
const unroll = 20;
const calls = mode === "--smoke" ? 3 : 66;
let invalid = false;
function load(label: string) {
    const sample = hostLoad();
    console.log(JSON.stringify({ label, ...sample }));
    invalid ||= sample.competingCpu > 100;
}
if (!mode) {
    load("start");
    if (invalid) throw new Error("Competing CPU exceeds 100%");
}
const env = new CudaGo1Task(worlds);
const timer = mode ? undefined : setInterval(() => load("interval"), 60_000);
function rollout(n: number) {
    for (let call = 0; call < n; call++) {
        for (let step = 0; step < unroll; step++) {
            env.step();
            env.retain(step);
        }
    }
    env.physics.synchronize();
}

function verifyHistory() {
    const expected: number[] = [];
    for (let step = 0; step < unroll; step++) {
        env.step();
        env.retain(step);
        const rows = new Uint32Array(env.readResult().buffer);
        for (let world = 0; world < worlds; world++) {
            const src = world * R.stride;
            expected.push(
                ...rows.subarray(src + R.observation, src + R.observation + R.observations),
                ...rows.subarray(
                    src + R.valueObservation,
                    src + R.valueObservation + R.valueObservations,
                ),
                rows[src + R.reward]!,
                rows[src + R.terminated]!,
                rows[src + R.truncated]!,
            );
        }
    }
    deepStrictEqual(env.readRollout(), Uint32Array.from(expected));
    console.log(`Retained history matches all ${expected.length} words`);
}

try {
    env.allocateRollout(unroll);
    const warm = performance.now();
    do {
        rollout(5);
    } while (performance.now() - warm < 2000);
    env.reset();
    env.physics.synchronize();
    if (mode === "--profile") {
        console.log(JSON.stringify({ worlds, gpuMs: env.profileRetainedStep() }));
    } else {
        const start = performance.now();
        rollout(calls);
        const ms = performance.now() - start;
        const worldStepsPerSecond = (worlds * unroll * calls * 1000) / ms;
        console.log(
            JSON.stringify({
                host: os.hostname(),
                bun: Bun.version,
                worlds,
                unroll,
                calls,
                dt: 1 / 60,
                ms,
                worldStepsPerSecond,
                simulatedSecondsPerSecond: worldStepsPerSecond / 60,
            }),
        );
        if (mode === "--smoke") verifyHistory();
        else load("end");
    }
} finally {
    clearInterval(timer);
    env.dispose();
}
if (!mode) console.log(invalid ? "Run INVALID" : "Run valid");
if (invalid) process.exitCode = 1;
