import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { Go1JoystickFlatTerrain } from "../src/go1";
import { hostLoad } from "./load";

// Run under bench/gpu-run.ts. Keep both observations, reward, and masks for
// each step of a 20-step call. Reuse the history span across calls.
const worlds = 8192;
const unroll = 20;
const calls = 66; // Include the 1200-step cutoff as well as early autoresets.
let invalid = false;
function load(label: string) {
    const sample = hostLoad();
    console.log(JSON.stringify({ label, ...sample }));
    invalid ||= sample.competingCpu > 100;
}
load("start");
if (invalid) throw new Error("Competing CPU exceeds 100%");
const timer = setInterval(() => load("interval"), 60000);
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend" || adapter.info.isFallbackAdapter)
    throw new Error("Real adapter required");
const device = await adapter.requestDevice();
device.addEventListener("uncapturederror", ({ error }) => {
    throw new Error(error.message);
});
const env = new Go1JoystickFlatTerrain(device, worlds);
const history = device.createBuffer({
    size: worlds * unroll * 174 * 4,
    usage: GPUBufferUsage.STORAGE,
});
const retain = Array.from({ length: unroll }, (_, step) => {
    const pipeline = device.createComputePipeline({
        layout: "auto",
        compute: {
            module: device.createShaderModule({
                code: `
@group(0) @binding(0) var<storage,read> result:array<u32>;
@group(0) @binding(1) var<storage,read_write> history:array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
    let src = id.x * 363u;
    let dst = (${step}u * ${worlds}u + id.x) * 174u;
    for (var j=0u; j<48u; j++) { history[dst+j] = result[src+j]; }
    for (var j=0u; j<123u; j++) { history[dst+48u+j] = result[src+101u+j]; }
    for (var j=0u; j<3u; j++) { history[dst+171u+j] = result[src+96u+j]; }
}`,
            }),
            entryPoint: "main",
        },
    });
    const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [env.results, history].map((buffer, binding) => ({
            binding,
            resource: { buffer },
        })),
    });
    return { pipeline, group };
});
async function rollout(n: number) {
    const start = performance.now();
    for (let call = 0; call < n; call++) {
        const encoder = device.createCommandEncoder();
        for (const { pipeline, group } of retain) {
            env.encode(encoder);
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(worlds / 64);
            pass.end();
        }
        device.queue.submit([encoder.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    return performance.now() - start;
}
try {
    const warm = performance.now();
    do {
        await rollout(5);
    } while (performance.now() - warm < 2000);
    env.reset();
    await device.queue.onSubmittedWorkDone();
    const ms = await rollout(calls);
    const worldStepsPerSecond = (worlds * unroll * calls * 1000) / ms;
    console.log(
        JSON.stringify({
            host: os.hostname(),
            adapter: adapter.info.device,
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
    load("end");
} finally {
    clearInterval(timer);
    env.dispose();
    history.destroy();
    device.destroy();
}
console.log(invalid ? "Run INVALID" : "Run valid");
if (invalid) process.exitCode = 1;
