import { expect, test } from "bun:test";
import { ITERATION_SHAPE } from "../bench/iteration";
import { learnerTask } from "../bench/learner-task";
import { HUMANOID } from "../src/humanoid";
import { CARTPOLE } from "../src/task";

test("default learner invocation retains the recorded Cartpole shape", () => {
    const { task, shape } = learnerTask();
    expect(task).toBe(CARTPOLE);
    expect(shape).toEqual(ITERATION_SHAPE);
    expect(learnerTask("CartpoleBalance").shape).toEqual(shape);
});

test("Humanoid learner selects its environment and 67-by-21 PPO layout", () => {
    const { task, shape } = learnerTask("HumanoidWalk");
    expect(task).toBe(HUMANOID);
    expect(shape).toEqual({
        observations: 67,
        actions: 21,
        trajectories: 32768,
        minibatches: 32,
        epochs: 16,
        steps: 30,
        policy: [32, 32, 32, 32],
        value: [256, 256, 256, 256, 256],
    });
});

test("unsupported learner tasks fail instead of silently benchmarking Cartpole", () => {
    expect(() => learnerTask("HumanoidRun")).toThrow("Unsupported learner task");
});
