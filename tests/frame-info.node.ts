import assert from "node:assert/strict";
import { test } from "node:test";
import type { RecordedWorld } from "../src/record";
import { environmentStep, episodeRewards, frameAtStep, taskTitle } from "../web/frame-info.ts";

test("timeline steps and frames round-trip without snapping to iterations", () => {
    for (let i = 0; i < 1440; i++) {
        assert.equal(environmentStep(i), (i + 1) * 2048);
        assert.equal(frameAtStep(environmentStep(i), 1440), i);
    }
    assert.equal(frameAtStep(0, 1440), 0);
    assert.equal(frameAtStep(1e9, 1440), 1439);
});
test("page name follows the recorded task", () => {
    assert.equal(taskTitle({}), "Cartpole · Shallot");
    assert.equal(taskTitle({ shape: [67, 21, 14] }), "HumanoidWalk · Shallot");
});
const world = (reward: number, episodeStep: number, ended = false): RecordedWorld => ({
    reward,
    episodeStep,
    ended,
    poses: [],
    action: 0,
});
test("each world's reward sums only its current recorded episode", () => {
    const frames = [
        [world(2, 1), world(3, 1)],
        [world(4, 2, true), world(5, 2)],
        [world(7, 1), world(11, 3)],
        [world(13, 2), world(17, 1)],
    ];
    assert.deepEqual(episodeRewards(frames.slice(0, 2)), [6, 8]);
    assert.deepEqual(episodeRewards(frames), [20, 17]);
});
