import { expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadPolicy } from "@dylanebert/shallot-rl";
import { writeInitialCheckpoint } from "@dylanebert/shallot-rl/checkpoint";

test("an untrained checkpoint loads with identity normalizers", async () => {
    const dir = await mkdtemp(join(tmpdir(), "initial-checkpoint-"));
    try {
        const base = join(dir, "checkpoint-0");
        const shape = {
            observations: 3,
            valueObservations: 5,
            actions: 2,
            trajectories: 1,
            minibatches: 1,
            epochs: 1,
            steps: 1,
            policy: [4],
            value: [4],
        };
        const metadata = { shape, seed: 42, scale: 0.5 };
        await writeInitialCheckpoint(base, metadata);
        const policy = await loadPolicy(base);
        expect(policy.shape).toEqual(shape);
        expect(policy.scale).toBe(metadata.scale);
        const { layout, values } = policy;
        for (const { mean, variance, deviation, size } of [
            { ...layout, size: shape.observations },
            layout.valueNormalizer!,
        ]) {
            expect(values.slice(mean, mean + size)).toEqual(new Float32Array(size));
            expect(values.slice(variance, variance + size)).toEqual(new Float32Array(size));
            expect(values.slice(deviation, deviation + size)).toEqual(
                new Float32Array(size).fill(1),
            );
        }
        const actions = policy.actions([1, -2, 3]);
        expect(actions.some((value) => value !== 0)).toBe(true);
        await writeInitialCheckpoint(base, metadata);
        expect((await loadPolicy(base)).actions([1, -2, 3])).toEqual(actions);
        await writeInitialCheckpoint(base, { ...metadata, seed: 43 });
        expect((await loadPolicy(base)).actions([1, -2, 3])).not.toEqual(actions);
    } finally {
        await rm(dir, { recursive: true, force: true });
    }
});
