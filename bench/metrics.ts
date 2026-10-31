import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { ITERATION_SHAPE, Iteration } from "../src/iteration";
import { ppoLayout } from "../src/ppo";
import { LOSS_METRICS } from "../src/ppo-metrics";

if (os.platform() !== "darwin") throw new Error("Metrics overhead check is Mac-only");
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
const layout = ppoLayout(ITERATION_SHAPE);
const size = Math.max(layout.size, 16 * 983040) * 4;
const device = await adapter.requestDevice({
    requiredLimits: { maxBufferSize: size, maxStorageBufferBindingSize: size },
});
device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
});
const iteration = new Iteration(device);
const read = device.createBuffer({
    size: LOSS_METRICS.length * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
console.log(
    JSON.stringify({ cpu: os.cpus()[0]?.model, adapter: adapter.info, environments: 2048 }),
);
async function run(metrics: boolean) {
    iteration.ppo.metrics = metrics;
    iteration.reset();
    await device.queue.onSubmittedWorkDone();
    const start = performance.now();
    for (let first = 0; first < 480; first += 30) {
        const e = device.createCommandEncoder();
        iteration.encodeRollout(e, first, first + 30);
        device.queue.submit([e.finish()]);
    }
    for (let first = 0; first < 512; first++) {
        const e = device.createCommandEncoder();
        iteration.encodeUpdate(e, first, first + 1);
        device.queue.submit([e.finish()]);
        void device.queue.onSubmittedWorkDone();
        await new Promise<void>((resolve) => setImmediate(resolve));
    }
    if (metrics) {
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(
            iteration.ppo.memory,
            layout.metrics * 4,
            read,
            0,
            LOSS_METRICS.length * 4,
        );
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        read.getMappedRange();
        read.unmap();
    } else await device.queue.onSubmittedWorkDone();
    return performance.now() - start;
}
try {
    for (let warmup = 0; warmup < 4; warmup++)
        console.log(JSON.stringify({ warmup, off: await run(false), on: await run(true) }));
    let totalOff = 0,
        totalOn = 0;
    for (let pair = 0; pair < 8; pair++) {
        const order = pair % 2 === 0 ? [false, true] : [true, false];
        const times = new Map<boolean, number>();
        for (const metrics of order) times.set(metrics, await run(metrics));
        const off = times.get(false)!;
        const on = times.get(true)!;
        totalOff += off;
        totalOn += on;
        console.log(JSON.stringify({ pair, order, off, on, overhead: on / off - 1 }));
    }
    const overhead = totalOn / totalOff - 1;
    console.log(
        JSON.stringify({ totalOff, totalOn, overhead, withinOnePercent: overhead <= 0.01 }),
    );
    if (overhead > 0.01) process.exitCode = 1;
} finally {
    read.destroy();
    iteration.dispose();
    device.destroy();
}
