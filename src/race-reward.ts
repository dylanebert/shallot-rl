import { ANT_GROUND_HALF_EXTENT } from "@dylanebert/shallot-gpu-physics/rows";

export const raceGroundHalfExtent = ANT_GROUND_HALF_EXTENT;

/** Heading error, in radians, that cuts the race's tracking pay to 1/e: 2 degrees costs 2%, 10 costs 39%. */
export const raceFacing = 0.25;

export function raceCurriculum(walkingSpeed: number, sigma: number) {
    const start = Math.sqrt(sigma);
    return { start, step: 0.5 * start, cap: 4 * walkingSpeed };
}
