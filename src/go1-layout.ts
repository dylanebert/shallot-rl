const observations = 48;
const valueObservations = 123;
const rewardTerms = 16;
const reward = 2 * observations;
const valueObservation = reward + 5;
const terms = valueObservation + 2 * valueObservations;

/** Go1 Result row offsets in 32-bit words. Flags, steps and state are u32. */
export const GO1_RESULT_LAYOUT = {
    stride: terms + rewardTerms,
    observations,
    valueObservations,
    rewardTerms,
    observation: 0,
    finalObservation: observations,
    reward,
    terminated: reward + 1,
    truncated: reward + 2,
    steps: reward + 3,
    state: reward + 4,
    valueObservation,
    finalValueObservation: valueObservation + valueObservations,
    terms,
} as const;

/** Go1 History row offsets in 32-bit words; first four words are u32. */
export const GO1_HISTORY_LAYOUT = {
    stride: 52,
    rng: 0,
    wait: 1,
    steps: 2,
    fresh: 3,
    command: 4,
    previousVelocity: 8,
    previousResidual: 12,
    action: 15,
    force: 27,
    contact: 40,
    air: 44,
    peak: 48,
} as const;
