export const LOSS_METRICS = [
    "total_loss",
    "policy_loss",
    "v_loss",
    "entropy_loss",
    "kl_mean",
    "policy_dist_mean_std",
    "policy_dist_max_std",
    "policy_dist_min_std",
    "policy_dist_mean_loc",
    "policy_dist_max_loc",
    "policy_dist_min_loc",
] as const;

export function trainingLosses(values: Float32Array) {
    return Object.fromEntries(LOSS_METRICS.map((name, i) => [`training/${name}`, values[i]]));
}

/** Brax losses.py 275-303; reduce samples first, then average minibatches.
 * Old logits follow the terminal observations in the rollout buffer.
 */
