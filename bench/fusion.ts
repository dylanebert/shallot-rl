import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { advantageFixture } from "./advantage-case";
import { gpuTime } from "./gpu-time";
import { hostLoad } from "./load";
import { lossFixture } from "./loss-case";
import { optimizerFixture } from "./optimizer-case";

const diagnostic = process.argv.includes("--diagnostic");
function load() {
    const sample = hostLoad();
    console.log(JSON.stringify({ load: sample }));
    if (sample.competingCpu > 100) throw Error("Load gate refused fusion run");
}
if (!diagnostic) load();
const monitor = diagnostic ? undefined : setInterval(load, 60000);
monitor?.unref();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw Error("Real GPU required");
const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
device.addEventListener("uncapturederror", (e) => {
    throw Error(e.error.message);
});
console.log(
    JSON.stringify({
        adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture },
        diagnostic,
        boundary:
            "GPU interval over repeated operation sequences; resident synthetic fixtures; host encoding and parity readback excluded; two-second warmup before each case",
    }),
);
type Fixture = {
    encode: (encoder: GPUCommandEncoder) => void;
    parity: () => Promise<number[]>;
    destroy: () => void;
};
const cases: { name: string; make: (fused: boolean) => Fixture; repeats: number }[] = [
    {
        name: "optimizer/training",
        make: (fused) => optimizerFixture(device, fused, true),
        repeats: 16,
    },
    {
        name: "optimizer/ragged",
        make: (fused) => optimizerFixture(device, fused, false),
        repeats: 512,
    },
    ...[30, 1, 129].map((chunks) => ({
        name: `loss/${chunks}`,
        make: (fused: boolean) => lossFixture(device, fused, chunks),
        repeats: 512,
    })),
    { name: "advantage/training", make: (fused) => advantageFixture(device, fused), repeats: 512 },
    {
        name: "advantage/ragged",
        make: (fused) => advantageFixture(device, fused, 129, 3),
        repeats: 512,
    },
];
for (const entry of cases) {
    const base = entry.make(false),
        fused = entry.make(true);
    for (const fixture of [base, fused]) {
        const errors = await fixture.parity();
        if (errors.some((x) => !(x <= 1e-4))) throw Error(`${entry.name} float64 parity ${errors}`);
    }
    const warmUntil = performance.now() + 2000;
    while (performance.now() < warmUntil) {
        const encoder = device.createCommandEncoder();
        for (let repeat = 0; repeat < 16; repeat++) {
            base.encode(encoder);
            fused.encode(encoder);
        }
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
    }
    for (let pair = 0; pair < 3; pair++)
        for (const [variant, fixture] of pair % 2
            ? ([
                  ["fused", fused],
                  ["base", base],
              ] as const)
            : ([
                  ["base", base],
                  ["fused", fused],
              ] as const)) {
            console.log(
                JSON.stringify({
                    shape: entry.name,
                    repeats: entry.repeats,
                    pair,
                    variant,
                    ms: await gpuTime(device, fixture.encode, entry.repeats),
                }),
            );
        }
    base.destroy();
    fused.destroy();
}
if (!diagnostic) load();
clearInterval(monitor);
device.destroy();
