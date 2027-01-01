import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { GO1_RESULT_LAYOUT, loadPolicy, runStandardGo1 } from "@dylanebert/shallot-rl";
import { hash } from "@dylanebert/shallot-rl/reference";

export interface Go1Episodes {
    returns: number[];
    falls: number;
}

declare const self: Worker;

/** Plays the first standard episode of each given world of a CUDA batch. */
self.onmessage = async ({
    data: { checkpoint, seed, worlds },
}: MessageEvent<{ checkpoint: string; seed: number; worlds: number[] }>) => {
    const policy = await loadPolicy(checkpoint);
    const result: Go1Episodes = { returns: [], falls: 0 };
    for (const world of worlds) {
        // A run's first world draws from hash(seed ^ hash(0)); this seed gives it `world`'s.
        const own = (seed ^ hash(world) ^ hash(0)) >>> 0;
        const count = (frame: Uint8Array) => {
            result.falls += new Uint32Array(frame.buffer, frame.byteOffset)[
                14 * BODY_LAYOUT.stride + 12 + GO1_RESULT_LAYOUT.terminated
            ];
        };
        result.returns.push(...(await runStandardGo1(policy, 1, own, count, true)));
    }
    self.postMessage(result);
};
