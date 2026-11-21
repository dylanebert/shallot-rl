import os from "node:os";
import { CARTPOLE, HUMANOID, PPO_DEFAULTS } from "@dylanebert/shallot-rl/tasks";
import { hostLoad } from "../node_modules/@dylanebert/shallot-rl/bench/load";
import { LEGACY_SCHEDULE } from "../node_modules/@dylanebert/shallot-rl/src/training-schedule";
import { createTrainingBackend } from "../src/training-backend";

// Run through the shallot-rl dependency's bench/gpu-run.ts for lock and idle gates.
export async function benchIteration(task: "cartpole" | "humanoid") {
    const iterations = Number(process.env.BENCH_ITERATIONS ?? 7);
    if (!Number.isSafeInteger(iterations) || iterations < 1)
        throw new Error("BENCH_ITERATIONS must be a positive integer");
    const { observations, actions } = task === "cartpole" ? CARTPOLE : HUMANOID;
    const shape = { ...PPO_DEFAULTS, observations, actions };
    const seed = 0;
    const print = (record: object) => console.log(JSON.stringify(record));
    function load(label: string) {
        const snapshot = hostLoad();
        print({ label, ...snapshot });
        if (snapshot.competingCpu > 100) throw new Error(`Load gate failed: ${label}`);
    }

    load("start");
    const backend = await createTrainingBackend({ task, seed, shape, schedule: LEGACY_SCHEDULE });
    try {
        backend.reset();
        await backend.synchronize();
        async function iteration() {
            const start = performance.now();
            backend.rollout();
            await backend.synchronize();
            const rolloutEnd = performance.now();
            await backend.learn();
            await backend.synchronize();
            const end = performance.now();
            await backend.drain();
            return {
                rolloutMs: rolloutEnd - start,
                updateMs: end - rolloutEnd,
                iterationMs: end - start,
            };
        }

        print({ host: os.hostname(), bun: Bun.version, task, shape, seed, iterations });
        for (let i = 0; i < 2; i++) print({ warmup: i + 1, ...(await iteration()) });
        load("before timing");
        const samples = [];
        for (let i = 0; i < iterations; i++) {
            const sample = await iteration();
            print({ sample: i + 1, ...sample });
            samples.push(sample);
        }
        load("end");
        print({
            median: {
                rolloutMs: median(samples.map((s) => s.rolloutMs)),
                updateMs: median(samples.map((s) => s.updateMs)),
                iterationMs: median(samples.map((s) => s.iterationMs)),
            },
        });
    } finally {
        backend.dispose();
    }
}

function median(values: number[]) {
    values.sort((a, b) => a - b);
    return (values[(values.length - 1) >> 1]! + values[values.length >> 1]!) / 2;
}
