import { hash } from "@dylanebert/shallot-rl/reference";
import { type PPOShape, ppoLayout } from "@dylanebert/shallot-rl/tasks";
import type { CheckpointState, InitialState } from "./native";

export function initialTrainingState(shape: PPOShape, seed: number): InitialState {
    const layout = ppoLayout(shape);
    const weights = new Float32Array(layout.parameters);
    const f = Math.fround;
    for (const { weight, input, width } of [...layout.p.layers, ...layout.v.layers]) {
        const scale = f(Math.sqrt(3 / input));
        for (let i = weight; i < weight + input * width; i++) {
            const uniform = f(((hash(i ^ seed) >>> 8) + 0.5) / 16777216);
            weights[i] = f(f(2 * uniform - 1) * scale);
        }
    }
    const normalizer = (size: number) => ({
        mean: new Float32Array(size),
        variance: new Float32Array(size),
        deviation: new Float32Array(size).fill(1),
    });
    return {
        weights,
        ...normalizer(shape.observations),
        counters: new Uint32Array(3),
        ...(shape.valueObservations === undefined
            ? {}
            : { valueNormalizer: normalizer(shape.valueObservations) }),
    };
}

export function encodeCheckpoint(shape: PPOShape, state: CheckpointState): ArrayBuffer {
    const layout = ppoLayout(shape);
    const bytes = new ArrayBuffer(layout.checkpointEnd * 4 + 16);
    const floats = new Float32Array(bytes);
    floats.set(state.weights, 0);
    floats.set(state.gradient, layout.gradient);
    floats.set(state.first, layout.firstMoment);
    floats.set(state.second, layout.secondMoment);
    floats.set(state.mean, layout.mean);
    floats.set(state.variance, layout.variance);
    floats.set(state.deviation, layout.deviation);
    if (layout.valueNormalizer && state.valueNormalizer) {
        floats.set(state.valueNormalizer.mean, layout.valueNormalizer.mean);
        floats.set(state.valueNormalizer.variance, layout.valueNormalizer.variance);
        floats.set(state.valueNormalizer.deviation, layout.valueNormalizer.deviation);
    }
    new Uint32Array(bytes, layout.checkpointEnd * 4).set(state.counters);
    return bytes;
}
