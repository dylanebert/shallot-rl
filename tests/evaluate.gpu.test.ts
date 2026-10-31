import { expect, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { Evaluator, kernel } from "../src/evaluate";
import { PPO } from "../src/ppo";
import { frameBytes, RolloutRecorder, readFrame } from "../src/record";

test("stochastic evaluation sums exactly one full episode in all 128 worlds", async () => {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const device = await adapter.requestDevice();
    device.addEventListener("uncapturederror", (e) => {
        throw new Error(e.error.message);
    });
    const ppo = new PPO(device, {
        observations: 5,
        actions: 1,
        policy: [4],
        value: [4],
        trajectories: 128,
        minibatches: 1,
        epochs: 1,
        steps: 1,
    });
    const evaluator = new Evaluator(ppo, 42);
    const recorder = new RolloutRecorder(evaluator.env, 128, 600, "ppo", 42);
    try {
        const result = await evaluator.run(0, (e) => recorder.encode(e));
        const bytes = await recorder.drain();
        const size = frameBytes(recorder.header);
        let sum = 0,
            moving = 0,
            ended = 0;
        for (let step = 0; step < 600; step++) {
            const frame = readFrame(
                recorder.header,
                bytes.subarray(step * size, (step + 1) * size),
            );
            for (const world of frame) {
                sum += world.reward;
                if (Math.abs(world.action) > 0.01) moving++;
                if (world.ended) ended++;
                expect(world.episodeStep).toBe((step + 1) % 600);
            }
        }
        expect(bytes.length / size).toBe(600);
        expect(ended).toBe(128);
        expect(moving).toBeGreaterThan(60000);
        expect(Math.abs(result.episodeReward - sum / 128)).toBeLessThan(0.001);
        expect(Math.abs(result.rewardPerStep - result.episodeReward / 600)).toBeLessThan(1e-12);
        expect(await evaluator.run(0)).toEqual(result);
        expect((await evaluator.run(1)).rewardPerStep).not.toBe(result.rewardPerStep);
        // Synthetic first-step termination isolates EvalWrapper's active-episode
        // mask from physics, which normally truncates only at step 600.
        const terminate = kernel(
            device,
            [evaluator.env.results],
            "if(i<128u){b0[i*15u+11u]=1u;}",
            128,
        );
        let step = 0;
        const endedEarly = await evaluator.run(0, (e) => {
            if (step++ === 0) terminate(e);
            recorder.encode(e);
        });
        const earlyBytes = await recorder.drain();
        const firstRewards =
            readFrame(recorder.header, earlyBytes.subarray(0, size)).reduce(
                (total, w) => total + w.reward,
                0,
            ) / 128;
        expect(Math.abs(endedEarly.episodeReward - firstRewards)).toBeLessThan(1e-6);
        expect(Math.abs(endedEarly.rewardPerStep - firstRewards)).toBeLessThan(1e-6);
    } finally {
        recorder.dispose();
        evaluator.dispose();
        ppo.dispose();
        device.destroy();
    }
}, 30000);
