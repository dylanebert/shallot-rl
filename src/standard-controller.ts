import type { createApp } from "@dylanebert/shallot";

export type StandardWorld = Awaited<ReturnType<typeof createApp>>["world"];

export type CourseEpisode = (displacement: number, seconds: number, episodeReward: number) => void;
export type StandardRunOptions = Pick<ControllerOptions, "point" | "courseEpisode">;

export type ControllerOptions = {
    courseEpisode?: CourseEpisode;
    /** Horizontal offset from the spawn point (X, Z), replacing horizontal reset noise. */
    point?: readonly [number, number];
    /** Radians from +X toward +Z, replacing the sampled heading. */
    heading?: number;
    /** Continue emitting transitions without resetting after termination or truncation. */
    continuous?: boolean;
    /** In continuous mode, keep observing but apply no joint drive after task termination. */
    passiveOnTermination?: boolean;
    /** Disable task perturbations (default false), but still consume their random draws to preserve the noise stream. */
    disablePerturbations?: boolean;
    /** Restore a world snapshot on reset; only for controllers owning the world. */
    restore?: boolean;
};
