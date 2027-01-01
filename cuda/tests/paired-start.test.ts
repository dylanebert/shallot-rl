import { expect, test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { BODY_LAYOUT as B } from "@dylanebert/shallot-gpu-physics/rows";
import { runStandardGo1 } from "@dylanebert/shallot-rl";
import { hash } from "@dylanebert/shallot-rl/reference";
import type { RunnerPolicy } from "../../src/cpu-policy";
import { runStandardAnt } from "../../src/standard-ant";
import { runStandardBerkeley } from "../../src/standard-berkeley";
import { runStandardOp3 } from "../../src/standard-op3";

const walkers = {
    Go1: {
        scale: 1,
        run: runStandardGo1,
        create: async () => new (await import("../src/go1-task")).CudaGo1Task(worlds),
    },
    OP3: {
        scale: 1.83,
        run: runStandardOp3,
        create: async () => new (await import("../src/op3-task")).CudaOp3Task(worlds, 1.83),
    },
    Ant: {
        scale: 0.585,
        run: runStandardAnt,
        create: async () => new (await import("../src/ant-task")).CudaAntTask(worlds, 0.585),
    },
    Berkeley: {
        scale: 1,
        run: runStandardBerkeley,
        create: async () => new (await import("../src/berkeley-task")).CudaBerkeleyTask(worlds),
    },
};
const seed = 42;
const worlds = 8;
const frames = 40;
/** Meters, over twice what rounding grows to by the last frame, after the first landings. */
const bound = 0.005;

// Both sides draw the same starts. Given the same actions, with no policy to correct the
// difference, a link's position parts as soon as a drive, a mass or a contact does.
for (const [name, { scale, run, create }] of Object.entries(walkers))
    test.skipIf(!cudaAvailable())(
        `${name} moves alike on CUDA and standard physics for its first ${frames} frames`,
        async () => {
            const task = await create();
            const action = (step: number) =>
                Float32Array.from(
                    { length: task.actionWidth },
                    (_, i) => 0.3 * Math.sin(step * 0.3 + i * 2.1),
                );
            const words = task.bodyCount * B.stride;
            const device: Float32Array[] = [];
            try {
                task.reset(seed);
                for (let step = 0; step < frames; step++) {
                    const batch = new Float32Array(worlds * task.actionWidth);
                    for (let w = 0; w < worlds; w++) batch.set(action(step), w * task.actionWidth);
                    task.setActions(batch);
                    task.step(() => void device.push(task.readBodies()));
                }
            } finally {
                task.dispose();
            }
            const worst = Array<number>(frames).fill(0);
            const enough = new Error("enough");
            for (let w = 0; w < worlds; w++) {
                let asked = 0;
                let step = 0;
                const policy: RunnerPolicy = { scale, actions: () => action(asked++) };
                const record = (frame: Uint8Array) => {
                    const rows = new Float32Array(frame.buffer, frame.byteOffset, words);
                    for (let at = B.stride + B.position; at < words; at += B.stride)
                        for (let i = at; i < at + 3; i++)
                            worst[step] = Math.max(
                                worst[step],
                                Math.abs(rows[i] - device[step][w * words + i]),
                            );
                    if (++step === frames) throw enough;
                };
                // A run's first world draws from hash(seed ^ hash(0)); this seed gives it w's.
                const own = (seed ^ hash(w) ^ hash(0)) >>> 0;
                await expect(run(policy, 1, own, record, true)).rejects.toBe(enough);
            }
            console.log(`${name} worst link position, m: ${Math.max(...worst)}`);
            expect(Math.max(...worst)).toBeLessThan(bound);
        },
    );
