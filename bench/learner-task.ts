import { HUMANOID } from "../src/humanoid";
import { CARTPOLE } from "../src/task";
import { ITERATION_SHAPE } from "./iteration";

export function learnerTask(envName = "CartpoleBalance") {
    const task =
        envName === "CartpoleBalance"
            ? CARTPOLE
            : envName === "HumanoidWalk"
              ? HUMANOID
              : undefined;
    if (!task) throw new Error(`Unsupported learner task: ${envName}`);
    return {
        task,
        shape: { ...ITERATION_SHAPE, observations: task.observations, actions: task.actions },
    };
}
