import type { ForwardReward } from "./forward-reward";
import { type PPOShape, ppoLayout } from "./ppo";
import { hash } from "./ppo-reference";

interface NormalizerState {
    mean: Float32Array;
    variance: Float32Array;
    deviation: Float32Array;
}

interface InitialPPOState extends NormalizerState {
    weights: Float32Array;
    counters: Uint32Array;
    valueNormalizer?: NormalizerState;
}

export function initialPPOState(shape: PPOShape, seed: number): InitialPPOState {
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

interface CheckpointState extends InitialPPOState {
    gradient?: Float32Array;
    first?: Float32Array;
    second?: Float32Array;
}

export function encodeCheckpoint(shape: PPOShape, state: CheckpointState): ArrayBuffer {
    const layout = ppoLayout(shape);
    const bytes = new ArrayBuffer(layout.checkpointEnd * 4 + 16);
    const floats = new Float32Array(bytes);
    floats.set(state.weights, 0);
    if (state.gradient) floats.set(state.gradient, layout.gradient);
    if (state.first) floats.set(state.first, layout.firstMoment);
    if (state.second) floats.set(state.second, layout.secondMoment);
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

/** Write a fresh checkpoint pair using the shape and seed from a run's checkpoint metadata. */
export async function writeInitialCheckpoint(
    path: string,
    metadata: { shape: PPOShape; seed: number; scale?: number; forwardReward?: ForwardReward },
): Promise<void> {
    const { shape, seed } = metadata;
    const base = path.replace(/\.(bin|json)$/, "");
    const layout = ppoLayout(shape);
    const bytes = layout.checkpointEnd * 4;
    await Bun.write(`${base}.bin`, encodeCheckpoint(shape, initialPPOState(shape, seed)));
    await Bun.write(
        `${base}.json`,
        JSON.stringify(
            { ...metadata, format: "shallot-ppo-1", layout, bytes, countersOffset: bytes },
            null,
            2,
        ),
    );
}
