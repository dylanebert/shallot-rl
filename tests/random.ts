/** Seeded draws of an integer below a bound, for generated orders. */
export function random(seed: number) {
    let state = Math.imul(seed + 1, 0x9e3779b9) >>> 0;
    return (below: number) => {
        state = (state + 0x6d2b79f5) >>> 0;
        let x = Math.imul(state ^ (state >>> 15), state | 1);
        x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
        return ((x ^ (x >>> 14)) >>> 0) % below;
    };
}
