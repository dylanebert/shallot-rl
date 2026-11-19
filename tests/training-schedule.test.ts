import { expect, test } from "bun:test";
import { GO1_SCHEDULE, LEGACY_SCHEDULE } from "../src/training-schedule";

test("Go1 uses Playground's flat terrain PPO schedule", () => {
    const schedule = GO1_SCHEDULE;
    expect(schedule).toEqual({
        worlds: 8192,
        requestedSteps: 200_000_000,
        numEvals: 10,
        resetsPerEval: 10,
        rewardHorizon: 1200,
        updatesPerReset: 14,
        iterations: 1260,
        shape: {
            observations: 48,
            valueObservations: 123,
            actions: 12,
            trajectories: 8192,
            steps: 20,
            minibatches: 32,
            epochs: 4,
            policy: [512, 256, 128],
            value: [512, 256, 128],
            learningRate: 3e-4,
            discounting: 0.97,
            maxGradNorm: 1,
            rewardScaling: 1,
        },
    });
    const { shape } = schedule;
    const perUpdate = shape.trajectories * shape.steps;
    expect(perUpdate * schedule.updatesPerReset * schedule.resetsPerEval).toBe(22_937_600);
    expect(perUpdate * schedule.iterations).toBe(206_438_400);
});

test("Cartpole and Humanoid retain their shared schedule", () => {
    expect(LEGACY_SCHEDULE).toEqual({
        worlds: 2048,
        requestedSteps: 60_000_000,
        updatesPerReset: 1,
        resetsPerEval: 10,
        iterations: 90,
    });
});
