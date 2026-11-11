import { expect, test } from "bun:test";
import { packedTileFor } from "../src/ppo-tiles";

const wide = { m: 30720, n: 256, k: 256 };
const weight = { m: 256, n: 256, k: 30720, transposeLeft: true };
for (const [vendor, architecture, small, expectedDense, expectedWeight] of [
    ["apple", "metal-3", "portable32", "64x64k32", "64x64k32"],
    ["nvidia", "lovelace", "swizzle32", "64x64k32", "64x64k16"],
    ["nvidia", "ampere", "swizzle32", "128x64r8", "128x64r8"],
] as const) {
    test(`measured GEMM table: ${vendor}/${architecture}`, () => {
        const adapter = { vendor, architecture };
        expect(packedTileFor(adapter, wide).name).toBe(expectedDense);
        expect(packedTileFor(adapter, { ...wide, transposeRight: true }).name).toBe(expectedDense);
        expect(packedTileFor(adapter, weight).name).toBe(expectedWeight);
        expect(packedTileFor(adapter, { m: 30720, n: 32, k: 32, transposeRight: true }).name).toBe(
            small,
        );
    });
}
test("unmeasured vendor or architecture uses only the portable tile", () => {
    for (const adapter of [
        { vendor: "unknown", architecture: "lovelace" },
        { vendor: "nvidia", architecture: "unknown" },
    ]) {
        for (const shape of [wide, weight, { ...wide, transposeRight: true }])
            expect(packedTileFor(adapter, shape).name).toBe("portable32");
    }
});
