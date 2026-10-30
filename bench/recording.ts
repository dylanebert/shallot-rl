import { closeSync, openSync, unlinkSync, writeSync } from "node:fs";
import os from "node:os";
import { join } from "node:path";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { CartpoleBalance } from "../src/cartpole";
import { RunPolicy } from "../src/policy";
import { headerBytes, RolloutRecorder } from "../src/record";

if (os.platform() !== "darwin") throw new Error("Stage 5 recording comparison is Mac-only");
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
const device = await adapter.requestDevice();
const env = new CartpoleBalance(device, 2048);
const policy = new RunPolicy(env, "random", 0);
const recorder = new RolloutRecorder(env);
const steps = 10200;
const interval = recorder.interval;
console.log(
    JSON.stringify({
        host: os.hostname(),
        os: `${os.type()} ${os.release()}`,
        cpu: os.cpus()[0]?.model,
        bun: Bun.version,
        adapter: {
            vendor: adapter.info.vendor,
            architecture: adapter.info.architecture,
            device: adapter.info.device,
            description: adapter.info.description,
        },
        worlds: 2048,
        recordWorlds: 4,
        interval,
        steps,
    }),
);
console.log(
    "Asynchronous end-to-end: policy + encode + submit + batch completion; recording includes ring copies, mapping, CPU copy and append to a real file. Both boundaries wait at 120-step batches; reset/compilation excluded; 2s warmup per condition. Pairs alternate off/on then on/off. No per-step readback.",
);
async function rollout(recording: boolean): Promise<number> {
    const path = join(os.tmpdir(), `shallot-record-bench-${process.pid}.slrl`);
    const fd = recording ? openSync(path, "w") : -1;
    if (recording) writeSync(fd, headerBytes(recorder.header));
    env.reset(0);
    await device.queue.onSubmittedWorkDone();
    const start = performance.now();
    try {
        for (let batch = 0; batch < steps; batch += interval) {
            for (let step = batch; step < Math.min(batch + interval, steps); step++) {
                const encoder = device.createCommandEncoder();
                policy.encode(encoder, step);
                env.encode(encoder);
                if (recording) recorder.encode(encoder);
                device.queue.submit([encoder.finish()]);
            }
            if (recording) writeSync(fd, await recorder.drain());
            else await device.queue.onSubmittedWorkDone();
        }
        return performance.now() - start;
    } finally {
        if (recording) {
            closeSync(fd);
            unlinkSync(path);
        }
    }
}
try {
    for (const recording of [false, true]) {
        const start = performance.now();
        do {
            await rollout(recording);
        } while (performance.now() - start < 2000);
    }
    let pass = true;
    for (let pair = 0; pair < 4; pair++) {
        const ms: number[] = [];
        for (const on of pair % 2 ? [true, false] : [false, true]) {
            ms[Number(on)] = await rollout(on);
            console.log(
                JSON.stringify({
                    pair,
                    recording: on,
                    ms: ms[Number(on)],
                    worldStepsPerSecond: (2048 * steps * 1000) / ms[Number(on)],
                }),
            );
        }
        const ratio = ms[0] / ms[1];
        pass &&= ratio >= 0.95;
        console.log(
            JSON.stringify({
                pair,
                recordingThroughputRatio: ratio,
                withinFivePercent: ratio >= 0.95,
            }),
        );
    }
    if (!pass) process.exitCode = 1;
} finally {
    recorder.dispose();
    policy.dispose();
    env.dispose();
    device.destroy();
}
