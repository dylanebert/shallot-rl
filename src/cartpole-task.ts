export const CARTPOLE_TASK = {
    reset: { positionRange: 0.1, angleRange: 0.034, velocityStddev: 0.01 },
    action: { size: 1, low: -1, high: 1, forceScale: 10 },
    episodeLength: 600,
    // Any nonfinite pose or velocity word on the cart or pole ends the episode.
    termination: { nonfiniteExponent: 0x7f800000 },
    reward: { positionMargin: 2, velocityMargin: 5, controlBaseline: 4 },
    observation: { position: 0, cosine: 1, sine: 2, velocity: 3, hingeVelocity: 4, size: 5 },
} as const;

const size = CARTPOLE_TASK.observation.size;
/** Word offsets within a world-major Result row. Flags, steps and random are u32. */
export const CARTPOLE_RESULT_LAYOUT = {
    observation: 0,
    finalObservation: size,
    reward: 2 * size,
    terminated: 2 * size + 1,
    truncated: 2 * size + 2,
    steps: 2 * size + 3,
    random: 2 * size + 4,
    stride: 2 * size + 5,
} as const;

// Shared by device reset and standard replay's f32 reproduction of reset draws.
export const CARTPOLE_RANDOM = {
    hashA: 0x7feb352d,
    hashB: 0x846ca68b,
    increment: 0x9e3779b9,
    uniformShift: 9,
    uniformScale: 8388608,
} as const;
