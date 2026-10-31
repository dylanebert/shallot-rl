import assert from "node:assert/strict";
import { test } from "node:test";
import type { RecordedWorld } from "../src/record";
import { environmentStep, episodeRewards } from "../web/frame-info.ts";

test("frame environment step follows its iteration, not the displayed world count", () => {
    for (const i of [0, 1, 479, 480, 959, 960, 43199])
        assert.equal(environmentStep(i), (Math.floor(i / 480) + 1) * 983040);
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
