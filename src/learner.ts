import type { PPOShape } from "./ppo";

/** The existing sequence-major rollout, without repacking. All offsets are floats. */
export interface HostRolloutBatch {
    // Rows: [observation..., raw_action..., old_log_prob, reward, discount, truncation],
    // then trajectories terminal observations, then [old_mean..., old_raw_scale...] per sample.
    rollout: Float32Array;
    // [epoch, minibatch, sample, action] entropy draws; [epoch, trajectory] permutations.
    noise: Float32Array;
    permutation: Uint32Array;
}

/** Consume during update, before the actor starts its next rollout. */
export interface RolloutBatch {
    readonly shape: PPOShape;
    /** Lazy, cached single readback of all three arrays for this iteration; the arrays
     * may view mapped memory and are valid only until update resolves. */
    readHost(): Promise<HostRolloutBatch>;
}

export interface HostParameters {
    // Flax [input, output] weights then biases, policy layers then value layers.
    weights: Float32Array;
    mean: Float32Array;
    // Running centered sum of squares (M2), not variance divided by count.
    variance: Float32Array;
    deviation: Float32Array;
    // Running observation count: low u32, high u32; followed by Adam step.
    counters: Uint32Array;
    // LOSS_METRICS order; these are the iteration's accumulated metrics.
    metrics: Float32Array;
}

/** Lazy so the device learner need not read parameters back to its own actor.
 * Consume before the next update; implementations may return live device state.
 */
export interface Parameters {
    readHost(): Promise<HostParameters>;
}

export interface Learner {
    update(batch: RolloutBatch): Promise<Parameters>;
    dispose(): void;
}

/** An opt-in package exports createLearner with this signature. */
export type LearnerFactory = (shape: PPOShape, initial: Parameters) => Learner | Promise<Learner>;
