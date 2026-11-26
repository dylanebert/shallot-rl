import { ANT_GROUND_HALF_EXTENT } from "@dylanebert/shallot-gpu-physics/rows";

export const raceGroundHalfExtent = ANT_GROUND_HALF_EXTENT;

export function raceCurriculum(start: number, sigma: number) {
    return { start, step: 0.5 * Math.sqrt(sigma), cap: 4 * start };
}
