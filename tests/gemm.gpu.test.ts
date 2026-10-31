import { expect, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { gemmCases, gemmFixture } from "../bench/gemm-cases";
import { packedTiles } from "../src/ppo-tiles";

for (const shape of gemmCases) {
    test(`GEMM float64 parity: ${shape.name}`, async () => {
        await setupGlobals();
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter || adapter.info.device === "null-backend")
            throw new Error("Real GPU required");
        const device = await adapter.requestDevice();
        device.addEventListener("uncapturederror", (event) => {
            throw new Error(event.error.message);
        });
        try {
            for (const tile of packedTiles) {
                for (const fused of [false, true]) {
                    const fixture = gemmFixture(device, shape, fused, tile);
                    try {
                        const result = await fixture.parity();
                        expect(result.relative).toBeLessThanOrEqual(1e-4);
                        expect(result.biasError).toBeLessThanOrEqual(1e-4);
                    } finally {
                        fixture.destroy();
                    }
                }
            }
        } finally {
            device.destroy();
        }
    }, 30000);
}
