import { ANT_GROUND_HALF_EXTENT } from "@dylanebert/shallot-gpu-physics/rows";

export const raceGroundHalfExtent = ANT_GROUND_HALF_EXTENT;

export function raceCurriculum(walkingSpeed: number, sigma: number) {
    const start = Math.sqrt(sigma);
    return { start, step: 0.5 * start, cap: 4 * walkingSpeed };
}
