import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { BODY_LAYOUT, go1Model, type StageStop } from "@dylanebert/shallot-gpu-physics";
import { Go1JoystickFlatTerrain } from "../src/go1";

const [source, output] = Bun.argv.slice(2);
if (!source || !output)
    throw new Error("Usage: bun bench/go1-policy-substep.ts trace.json phases.json");
const { diagnostics } = await Bun.file(source).json();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("No GPU adapter");
const device = await adapter.requestDevice();
const env = new Go1JoystickFlatTerrain(device, 1);
const phases: Record<string, number[][]> = {};
for (const stage of ["velocities", "solve", "relax"] as const satisfies StageStop["stage"][]) {
    env.reset(42);
    device.queue.writeBuffer(env.physics.targets, 0, Float32Array.from(diagnostics[0].targets));
    const encoder = device.createCommandEncoder();
    env.physics.encode(encoder, undefined, { substep: 0, stage });
    device.queue.submit([encoder.finish()]);
    const bodies = await env.physics.values();
    phases[stage] = go1Model().map((_, i) => {
        const base = (i + 1) * BODY_LAYOUT.stride + BODY_LAYOUT.angularVelocity;
        return Array.from(bodies.slice(base, base + 3));
    });
}
await Bun.write(output, JSON.stringify(phases));
device.destroy();
