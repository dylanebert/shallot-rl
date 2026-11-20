/** CPU float32 form of the bounded product used by inference kernels. */
export function swishProductCPU(x: number): number {
    const f = Math.fround;
    const z = Math.max(f(x), -120);
    return f(z * f(1 / f(1 + f(Math.exp(-z)))));
}

// Preserve float32 rounding at the helper boundaries.
export function saturatedTanh(x: number): number {
    return Math.fround(Math.tanh(Math.max(-10, Math.min(10, Math.fround(x)))));
}

/** Playground's Gaussian tolerance with value_at_margin=0.1. */
export function gaussianTolerance(x: number): number {
    const z = Math.fround(x);
    return Math.fround(Math.exp(-0.5 * z * z * 4.605170185988092));
}
