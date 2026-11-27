import { initialPPOState } from "@dylanebert/shallot-rl/checkpoint";
import type { PPOShape } from "@dylanebert/shallot-rl/tasks";
import type { InitialState } from "./native";

export { encodeCheckpoint } from "@dylanebert/shallot-rl/checkpoint";

export function initialTrainingState(shape: PPOShape, seed: number): InitialState {
    return initialPPOState(shape, seed);
}
