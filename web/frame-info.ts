import type { RecordedWorld } from "../src/record";

export const FRAMES_PER_ITERATION = 480;
export const STEPS_PER_ITERATION = 983040;
export const SCHEDULE_STEPS = 88473600;

export function environmentStep(index: number): number {
    return (Math.floor(index / FRAMES_PER_ITERATION) + 1) * STEPS_PER_ITERATION;
}

/** Training resets between iterations; an episode can also end inside one. */
export function episodeRewards(frames: RecordedWorld[][]): number[] {
    const sums: number[] = [];
    let previous: RecordedWorld[] = [];
    for (const frame of frames) {
        frame.forEach((world, w) => {
            if (!previous[w] || previous[w].ended || world.episodeStep <= previous[w].episodeStep)
                sums[w] = 0;
            sums[w] += world.reward;
        });
        previous = frame;
    }
    return sums;
}
