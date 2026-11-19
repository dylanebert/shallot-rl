import { existsSync } from "node:fs";
import { createRequire } from "node:module";

const path = new URL("../build/learner.node", import.meta.url).pathname;

export interface NativeState {
    weights: Float32Array;
    valueNormalizer?: { mean: Float32Array; variance: Float32Array; deviation: Float32Array };
    gradient: Float32Array;
    first: Float32Array;
    second: Float32Array;
    mean: Float32Array;
    variance: Float32Array;
    deviation: Float32Array;
    counters: Uint32Array;
    metrics: Float32Array;
    terms: Float32Array;
    returns: Float32Array;
    advantages: Float32Array;
    logits: Float32Array;
    baselines: Float32Array;
}
/** Adam moments are optional and start at zero, as a fresh optimizer does. */
export type InitialState = Pick<
    NativeState,
    "weights" | "mean" | "variance" | "deviation" | "counters" | "valueNormalizer"
> &
    Partial<Pick<NativeState, "first" | "second">>;
export type Handle = { readonly __learner: unique symbol };
export interface ActorArguments {
    worlds: number;
    observations: bigint;
    observationStride: number;
    observationOffset: number;
    actions: bigint;
    output: bigint;
    outputStride: number;
    rawOffset: number;
    logProbabilityOffset: number;
    meanOffset: number;
    logitOffset: number;
    deterministic: boolean;
    seed: number;
    counter: number;
    step: number;
}

export interface Native {
    act(learner: Handle, args: ActorArguments, testDraws?: bigint): void;
    actorTestBuffer(count: number): bigint;
    actorTestBuffer(count: number, pointer: bigint): Float32Array;
    actorTestBuffer(count: 0, pointer: bigint): void;
    gemm(
        a: Float32Array,
        b: Float32Array,
        m: number,
        n: number,
        k: number,
        transposeA: boolean,
        transposeB: boolean,
    ): Float32Array;
    create(shape: object, state: InitialState): Handle;
    update(
        learner: Handle,
        rollout: Float32Array,
        noiseKey: number,
        permutation: Uint32Array,
        value?: readonly Float32Array[],
    ): void;
    read(learner: Handle): NativeState;
    /** Entropy draws [first, first + count) of noiseKey, as update draws them; for tests. */
    noise(noiseKey: number, first: number, count: number): Float32Array;
    /** The last update's milliseconds and launches by part, when SHALLOT_RL_CUDA_PROFILE is set. */
    profile(learner: Handle): Record<string, { ms: number; count: number }>;
    destroy(learner: Handle): void;
}

if (!existsSync(path)) throw new Error(`${path} is missing; run bun run build`);
export const native: Native = createRequire(import.meta.url)(path);
