import { existsSync } from "node:fs";
import { createRequire } from "node:module";

const path = new URL("../build/learner.node", import.meta.url).pathname;

export type CheckpointState = Omit<
    NativeState,
    "metrics" | "terms" | "returns" | "advantages" | "logits" | "baselines"
>;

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
    evaluation?: true;
    seed: number;
    counter: number;
    step: number;
}

export interface RolloutStep {
    /** Optional borrowed legacy-stream timing marker, recorded before actor launches. */
    actorStartEvent?: bigint;
    worlds: number;
    step: number;
    results: bigint;
    actions: bigint;
    resultStride: number;
    observationOffset: number;
    rewardOffset: number;
    terminatedOffset: number;
    truncatedOffset: number;
    seed: number;
    counter: number;
}

export interface Native {
    rolloutStep(learner: Handle, args: RolloutStep, after: boolean): void;
    criticShard(learner: Handle, worlds: number, chunk: number): bigint;
    rolloutDraws(learner: Handle, seed: number, counter: number): void;
    updateDevice(learner: Handle, worlds: number, noiseKey: number): void;
    rolloutTestRead(learner: Handle, worlds: number, region: 0 | 2): Float32Array;
    rolloutTestRead(learner: Handle, worlds: number, region: 1): Uint32Array;
    rolloutTestWrite(
        learner: Handle,
        rollout: Float32Array,
        permutation: Uint32Array,
        critic: Float32Array | undefined,
    ): void;
    act(learner: Handle, args: ActorArguments, testDraws?: bigint, fixtureDraws?: bigint): void;
    actorTestBuffer(count: number): bigint;
    actorTestBuffer(count: number, pointer: bigint, input?: Float32Array): Float32Array;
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
    read(learner: Handle): NativeState;
    read(learner: Handle, mode: 1): CheckpointState;
    read(learner: Handle, mode: 2): Float32Array;
    deviceBuffer(count: number): bigint;
    deviceBuffer(count: number, pointer: bigint): Float32Array;
    deviceBuffer(count: 0, pointer: bigint): void;
    copyDevice(destination: bigint, offset: number, source: bigint, words: number): void;
    evaluationStart(worlds: number, state: bigint, ...race: RaceEvaluation): void;
    evaluationSum(
        worlds: number,
        results: bigint,
        stride: number,
        reward: number,
        terminated: number,
        truncated: number,
        step: number,
        state: bigint,
        ...race: RaceEvaluation | []
    ): void;
    deviceDescription(): { device: string; driver: number; cudaRuntime: number; cublasLt: number };
    synchronize(): void;
    /** Entropy draws [first, first + count) of noiseKey, as update draws them; for tests. */
    noise(noiseKey: number, first: number, count: number): Float32Array;
    /** The last update's milliseconds and launches by part, when SHALLOT_RL_CUDA_PROFILE is set. */
    profile(learner: Handle): Record<string, { ms: number; count: number }>;
    destroy(learner: Handle): void;
}

export type RaceEvaluation = [
    root: bigint,
    stride: number,
    centerX: number,
    centerY: number,
    centerZ: number,
    axisX: number,
    axisZ: number,
];

if (!existsSync(path)) throw new Error(`${path} is missing; run bun run build`);
export const native: Native = createRequire(import.meta.url)(path);
