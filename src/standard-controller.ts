import type { createApp } from "@dylanebert/shallot";

export type StandardWorld = Awaited<ReturnType<typeof createApp>>["world"];

export type ControllerOptions = {
    /** Horizontal offset from the spawn point (X, Z), replacing horizontal reset noise. */
    point?: readonly [number, number];
    /** Radians from +X toward +Z, replacing the sampled heading. */
    heading?: number;
    /** Continue emitting transitions without resetting after termination or truncation. */
    continuous?: boolean;
    /** Restore a world snapshot on reset; only for controllers owning the world. */
    restore?: boolean;
};
