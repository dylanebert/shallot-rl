import { expect, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { advantageFixture } from "../bench/advantage-case";
import { lossFixture } from "../bench/loss-case";
import { optimizerFixture } from "../bench/optimizer-case";

type Fixture = { parity: () => Promise<number[]>; destroy: () => void };
const cases: { name: string; make: (device: GPUDevice, fused: boolean) => Fixture }[] = [
    ...[true, false].map((training) => ({
        name: `gradient finish/Adam ${training ? "training" : "ragged"}`,
        make: (device: GPUDevice, fused: boolean) => optimizerFixture(device, fused, training),
    })),
    ...[30, 1, 129].map((chunks) => ({
        name: `loss sums/total/step ${chunks}`,
        make: (device: GPUDevice, fused: boolean) => lossFixture(device, fused, chunks),
    })),
    { name: "GAE/mean training", make: (device, fused) => advantageFixture(device, fused) },
    { name: "GAE/mean ragged", make: (device, fused) => advantageFixture(device, fused, 129, 3) },
];
for (const entry of cases)
    test(`fused float64 parity: ${entry.name}`, async () => {
        await setupGlobals();
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter || adapter.info.device === "null-backend") throw Error("Real GPU required");
        const device = await adapter.requestDevice();
        device.addEventListener("uncapturederror", (event) => {
            throw Error(event.error.message);
        });
        try {
            for (const fused of [false, true]) {
                const fixture = entry.make(device, fused);
                try {
                    for (const error of await fixture.parity())
                        expect(error).toBeLessThanOrEqual(1e-4);
                } finally {
                    fixture.destroy();
                }
            }
        } finally {
            device.destroy();
        }
    }, 30000);
