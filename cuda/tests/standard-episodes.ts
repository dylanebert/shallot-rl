import {
    BERKELEY_RESULT,
    GO1_RESULT_LAYOUT,
    loadPolicy,
    OP3_RESULT,
    runStandardGo1,
} from "@dylanebert/shallot-rl";
import { hash } from "@dylanebert/shallot-rl/reference";
import { runStandardBerkeley } from "../../src/standard-berkeley";
import { runStandardOp3 } from "../../src/standard-op3";

const runners = {
    Go1: { run: runStandardGo1, layout: GO1_RESULT_LAYOUT },
    Berkeley: { run: runStandardBerkeley, layout: BERKELEY_RESULT },
    OP3: { run: runStandardOp3, layout: OP3_RESULT },
};

export interface StandardShare {
    body: keyof typeof runners;
    checkpoint: string;
    seed: number;
    worlds: number[];
}

export interface StandardEpisodes {
    returns: number[];
    falls: number;
}

declare const self: Worker;

/** Plays the first standard episode of each given world of a CUDA batch. */
self.onmessage = async ({
    data: { body, checkpoint, seed, worlds },
}: MessageEvent<StandardShare>) => {
    const policy = await loadPolicy(checkpoint);
    const { run, layout } = runners[body];
    const result: StandardEpisodes = { returns: [], falls: 0 };
    for (const world of worlds) {
        // A run's first world draws from hash(seed ^ hash(0)); this seed gives it `world`'s.
        const own = (seed ^ hash(world) ^ hash(0)) >>> 0;
        const count = (frame: Uint8Array) => {
            const words = new Uint32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
            result.falls += words[words.length - layout.stride + layout.terminated];
        };
        result.returns.push(...(await run(policy, 1, own, count, true)));
    }
    self.postMessage(result);
};
