import {
    isAntRecord,
    isBerkeleyRecord,
    isGo1Record,
    isOp3Record,
    type RecordedWorld,
    type RecordHeader,
} from "../src/record";

export const FRAMES_PER_ITERATION = 480;
export const STEPS_PER_ITERATION = 983040;
export const SCHEDULE_STEPS = 88473600;

export function environmentStep(index: number): number {
    return ((index + 1) * STEPS_PER_ITERATION) / FRAMES_PER_ITERATION;
}

export function frameAtStep(
    step: number,
    length: number,
    stepsPerFrame = environmentStep(0),
): number {
    return Math.max(0, Math.min(length - 1, Math.round(step / stepsPerFrame) - 1));
}

export function taskTitle(header: Pick<RecordHeader, "shape">): string {
    return `${isBerkeleyRecord(header) ? "Berkeley Humanoid" : isAntRecord(header) ? "Ant" : isOp3Record(header) ? "Op3Joystick" : isGo1Record(header) ? "Go1JoystickFlatTerrain" : header.shape?.[0] === 67 ? "HumanoidWalk" : "Cartpole"} · Shallot`;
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
