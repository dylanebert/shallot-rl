import { expect, test } from "bun:test";
import { Transform } from "@dylanebert/shallot";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { readFrame } from "../src/record";
import { createStandardCartpole, initialState } from "../src/standard";

test("standard scene resets from seeded states and records its public poses", async () => {
    const scene = await createStandardCartpole();
    try {
        for (const seed of [0, 1, 42, 0xffffffff]) {
            const state = initialState(seed);
            scene.reset(state);
            const o = scene.observation();
            expect(o[0]).toBeCloseTo(state[0], 6);
            expect(o[1]).toBeCloseTo(Math.cos(state[1]), 6);
            expect(o[2]).toBeCloseTo(-Math.sin(state[1]), 6);
            expect(o[3]).toBeCloseTo(state[2], 6);
            expect(o[4]).toBeCloseTo(state[3], 6);
            const reward = scene.step(0.25);
            expect(Number.isFinite(reward)).toBe(true);
            const frame = readFrame(
                {
                    format: "shallot-cartpole-1",
                    worlds: 1,
                    hz: 60,
                    policy: "deterministic",
                    seed,
                    bodyStride: BODY_LAYOUT.stride,
                    position: BODY_LAYOUT.position,
                    rotation: BODY_LAYOUT.rotation,
                    resultBytes: 60,
                },
                scene.frame(0.25, reward, 600),
            )[0];
            expect(frame.action).toBe(0.25);
            expect(frame.reward).toBe(Math.fround(reward));
            expect(frame.episodeStep).toBe(600);
            expect(frame.ended).toBe(true);
            const t = scene.app.world.storage(Transform);
            scene.entities.forEach((e, b) => {
                expect(frame.poses[b].position).toEqual([
                    t.translation.x.get(e),
                    t.translation.y.get(e),
                    t.translation.z.get(e),
                ]);
                expect(frame.poses[b].rotation).toEqual([
                    t.rotation.x.get(e),
                    t.rotation.y.get(e),
                    t.rotation.z.get(e),
                    t.rotation.w.get(e),
                ]);
            });
        }
    } finally {
        scene.app.dispose();
    }
});
