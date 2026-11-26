import { type ForwardReward, forwardParameters } from "@dylanebert/shallot-rl/tasks";

export function cudaForwardParameters(
    forward: ForwardReward | undefined,
    distinctEndReasons: boolean,
    minimumHeight: number,
) {
    const lanes = new Float64Array(12);
    lanes[10] = NaN;
    lanes.set(forwardParameters(forward, distinctEndReasons, minimumHeight));
    return lanes;
}
