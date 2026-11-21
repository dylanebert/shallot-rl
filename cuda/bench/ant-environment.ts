import { deepStrictEqual } from "node:assert";
import { CudaAntBatch } from "@dylanebert/shallot-gpu-physics/cuda";
import { ANT_RESULT_LAYOUT as R } from "@dylanebert/shallot-rl/tasks";
import { CudaAntTask } from "../src/ant-task";
import { native } from "../src/native";

const mode = process.argv[2];
if (mode !== undefined && mode !== "--physics" && mode !== "--smoke") {
    throw new Error("Expected --physics or --smoke");
}
const worlds = mode === "--smoke" ? 64 : 4096;
const unroll = 80;
// Match Brax: 1120 control steps at 20 Hz, beyond the 50 s time limit.
const steps = mode === "--smoke" ? unroll : 3360;
const dt = 1 / 60;
const rowWords = worlds * R.stride;

function measure(step: (slot: number) => void, sync: () => void, reset: () => void) {
    function rollout(count: number) {
        for (let i = 0; i < count; i++) step(i % unroll);
        sync();
    }
    const warm = performance.now();
    do rollout(unroll);
    while (performance.now() - warm < 2000);
    reset();
    sync();
    const start = performance.now();
    rollout(steps);
    const ms = performance.now() - start;
    console.log(
        JSON.stringify({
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
    let physics = new CudaAntBatch(worlds);
    try {
        measure(
            () => physics.step(),
            () => physics.synchronize(),
            () => {
                physics.dispose();
                physics = new CudaAntBatch(worlds);
            },
        );
    } finally {
        physics.dispose();
    }
} else {
    const env = new CudaAntTask(worlds);
    const history = native.deviceBuffer(unroll * rowWords);
    const { results } = env.devicePointers();
    function step(slot: number) {
        env.step();
        native.copyDevice(history, slot * rowWords, results, rowWords);
    }
    function readHistory() {
        return new Uint32Array(native.deviceBuffer(unroll * rowWords, history).buffer);
    }
    try {
        env.setActions(new Float32Array(worlds * env.actionWidth));
        measure(
            step,
            () => env.physics.synchronize(),
            () => env.reset(),
        );
        env.reset();
        if (mode === "--smoke") {
            const retained = readHistory();
            for (let slot = 0; slot < unroll; slot++) {
                env.step();
                deepStrictEqual(
                    retained.subarray(slot * rowWords, (slot + 1) * rowWords),
                    env.readResults(),
                );
            }
            console.log(`Retained history matches all ${retained.length} words`);
        } else {
            // Replay the timed schedule with readback outside the measurement.
            let terminated = 0;
            let truncated = 0;
            for (let i = 0; i < steps; i += unroll) {
                for (let slot = 0; slot < unroll; slot++) step(slot);
                const rows = readHistory();
                for (let offset = 0; offset < rows.length; offset += R.stride) {
                    terminated += rows[offset + R.terminated]!;
                    truncated += rows[offset + R.truncated]!;
                }
            }
            console.log(JSON.stringify({ terminated, truncated }));
        }
    } finally {
        native.deviceBuffer(0, history);
        env.dispose();
    }
}
