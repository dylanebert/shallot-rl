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

/** Brax losses.py 275-303: each reduced over samples first, then averaged over minibatches. */
export function trainingLosses(values: Float32Array) {
    return Object.fromEntries(LOSS_METRICS.map((name, i) => [`training/${name}`, values[i]]));
}
