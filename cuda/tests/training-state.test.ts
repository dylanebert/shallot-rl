import { expect, test } from "bun:test";
import { ppoLayout, GO1_PPO_SHAPE as shape } from "@dylanebert/shallot-rl";
import { initialTrainingState } from "../src/training-state";

test("Go1 initial weights match the scalar WGSL formula bitwise", () => {
    const layout = ppoLayout(shape);
    const f = Math.fround;
    for (const seed of [0, 42, 0xffffffff]) {
        const state = initialTrainingState(shape, seed);
        const expected = new Float32Array(layout.parameters);
        for (const layer of [...layout.p.layers, ...layout.v.layers]) {
            for (let lane = 0; lane < layer.input * layer.width; lane++) {
                const i = layer.weight + lane;
                let x = i ^ seed;
                x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
                x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
                x ^= x >>> 16;
                const u = f(f((x >>> 8) + 0.5) / 16777216);
                expected[i] = f(f(f(2 * u) - 1) * f(Math.sqrt(3 / layer.input)));
            }
        }
        expect(new Uint32Array(state.weights.buffer)).toEqual(new Uint32Array(expected.buffer));
        expect(state.counters).toEqual(new Uint32Array(3));
        for (const normalizer of [state, state.valueNormalizer!]) {
            expect(normalizer.mean.every((x) => x === 0)).toBe(true);
            expect(normalizer.variance.every((x) => x === 0)).toBe(true);
            expect(normalizer.deviation.every((x) => x === 1)).toBe(true);
        }
    }
});
