import { deepStrictEqual } from "node:assert";
import { CudaOp3Batch } from "@dylanebert/shallot-gpu-physics/cuda";
import { OP3_RESULT as R } from "@dylanebert/shallot-rl/tasks";
import { native } from "../src/native";
import { CudaOp3Task } from "../src/op3-task";

const mode = process.argv[2];
if (mode !== undefined && mode !== "--physics" && mode !== "--smoke") {
    throw new Error("Expected --physics or --smoke");
}
const worlds = mode === "--smoke" ? 64 : 8192;
const unroll = 20;
// Match the reference's 440 steps at 50 Hz: 8.8 simulated seconds per world.
const steps = mode === "--smoke" ? unroll : 528;
const dt = 1 / 60;
const rowWords = worlds * R.stride;

function measure(step: (slot: number) => void, sync: () => void, reset: () => void) {
    function rollout(count: number) {
        for (let i = 0; i < count; i++) step(i % unroll);
        sync();
    }
    const warm = performance.now();
    do rollout(100);
    while (performance.now() - warm < 2000);
    reset();
    sync();
    const start = performance.now();
    rollout(steps);
    const ms = performance.now() - start;
    console.log(
        JSON.stringify({
            mode: mode ?? "environment",
            worlds,
            steps,
            dt,
            ms,
            msPerBatchedStep: ms / steps,
            simulatedSecondsPerSecond: (worlds * steps * dt * 1000) / ms,
        }),
    );
}

if (mode === "--physics") {
    // New batch after warmup, so the timed run starts from home, not the warm trajectory.
    let physics = new CudaOp3Batch(worlds);
    try {
        measure(
            () => physics.step(),
            () => physics.synchronize(),
            () => {
                physics.dispose();
                physics = new CudaOp3Batch(worlds);
            },
        );
    } finally {
        physics.dispose();
    }
} else {
    const env = new CudaOp3Task(worlds);
    const history = native.deviceBuffer(unroll * rowWords);
    const { results } = env.devicePointers();
    function step(slot: number) {
        env.step();
        native.copyDevice(history, slot * rowWords, results, rowWords);
    }
    try {
        env.setActions(new Float32Array(worlds * env.actionWidth));
        measure(
            step,
            () => env.physics.synchronize(),
            () => env.reset(),
        );
        if (mode === undefined) {
            // Replay the timed seed and actions without charging flag readback to timing.
            const resets = new Uint32Array(worlds);
            env.reset();
            for (let s = 0; s < steps; s++) {
                env.step();
                const results = new Uint32Array(env.readResults().buffer);
                for (let w = 0; w < worlds; w++) {
                    resets[w] +=
                        results[w * R.stride + R.terminated] | results[w * R.stride + R.truncated];
                }
            }
            const totalResets = resets.reduce((sum, count) => sum + count, 0);
            console.log(
                JSON.stringify({
                    totalResets,
                    minResetsPerWorld: Math.min(...resets),
                    maxResetsPerWorld: Math.max(...resets),
                    resetsPerWorld: totalResets / worlds,
                    resetsPerWorldSimSecond: totalResets / (worlds * steps * dt),
                }),
            );
        }
        if (mode === "--smoke") {
            const retained = new Uint32Array(
                native.deviceBuffer(unroll * rowWords, history).buffer,
            );
            env.reset();
            for (let slot = 0; slot < unroll; slot++) {
                env.step();
                deepStrictEqual(
                    retained.subarray(slot * rowWords, (slot + 1) * rowWords),
                    new Uint32Array(env.readResults().buffer),
                );
            }
            console.log(`Retained history matches all ${retained.length} words`);
        }
    } finally {
        native.deviceBuffer(0, history);
        env.dispose();
    }
}
