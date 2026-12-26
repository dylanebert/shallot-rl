import { type ForwardReward, forwardParameters } from "@dylanebert/shallot-rl/tasks";

export function cudaForwardParameters(
    forward: ForwardReward | undefined,
    distinctEndReasons: boolean,
    minimumHeight: number,
) {
    const lanes = new Float64Array(13);
    lanes[10] = NaN;
    lanes[12] = Infinity; // Facing is free unless the race prices it.
    lanes.set(forwardParameters(forward, distinctEndReasons, minimumHeight));
    return lanes;
}
