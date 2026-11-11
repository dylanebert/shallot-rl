export type PackedTile = {
    name: string;
    m: number;
    n: number;
    k: number;
    rows: number;
    transpose: "dot" | "swizzle";
};

// Boehm kernels 5/6/9: register tiling, vector loads, bounded offline tuning.
export const packedTiles: readonly PackedTile[] = [
    { name: "portable32", m: 32, n: 32, k: 32, rows: 4, transpose: "dot" },
    { name: "swizzle32", m: 32, n: 32, k: 32, rows: 4, transpose: "swizzle" },
    { name: "64x64k16", m: 64, n: 64, k: 16, rows: 8, transpose: "swizzle" },
    { name: "64x64k32", m: 64, n: 64, k: 32, rows: 8, transpose: "swizzle" },
    { name: "64x32k16", m: 64, n: 32, k: 16, rows: 8, transpose: "swizzle" },
    { name: "128x64r8", m: 128, n: 64, k: 16, rows: 8, transpose: "swizzle" },
    { name: "128x64r16", m: 128, n: 64, k: 16, rows: 16, transpose: "swizzle" },
];

const adapterTiles: Record<
    string,
    { small: string; forward: string; delta: string; weight: string }
> = {
    "apple/metal-3": {
        small: "portable32",
        forward: "64x64k32",
        delta: "64x64k32",
        weight: "64x64k32",
    },
    "nvidia/ampere": {
        small: "swizzle32",
        forward: "128x64r8",
        delta: "128x64r8",
        weight: "128x64r8",
    },
    "nvidia/lovelace": {
        small: "swizzle32",
        forward: "64x64k32",
        delta: "64x64k32",
        weight: "64x64k16",
    },
};

/** Offline shape/adapter choices; unknown adapters use the portable 32 tile. */
export function packedTileFor(
    adapter: Pick<GPUAdapterInfo, "vendor" | "architecture">,
    shape: { m: number; n: number; k: number; transposeLeft?: boolean; transposeRight?: boolean },
): PackedTile {
    const choices = adapterTiles[`${adapter.vendor}/${adapter.architecture}`];
    if (!choices) return packedTiles[0];
    const wide = shape.transposeLeft
        ? shape.m >= 128 && shape.n >= 128
        : shape.n >= 128 && shape.k >= 128;
    const kind = !wide
        ? "small"
        : shape.transposeLeft
          ? "weight"
          : shape.transposeRight
            ? "delta"
            : "forward";
    return packedTiles.find((tile) => tile.name === choices[kind]) ?? packedTiles[0];
}
