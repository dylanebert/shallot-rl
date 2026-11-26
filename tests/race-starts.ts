import { op3Scale } from "@dylanebert/shallot-gpu-physics/rows";

export const raceStarts = {
    go1: 0.5,
    op3: Math.sqrt(0.25 * op3Scale(1.83).linearVelocity ** 2),
    berkeley: Math.SQRT1_2,
} as const;
