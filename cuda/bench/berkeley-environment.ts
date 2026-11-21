import { deepStrictEqual } from "node:assert";
import { CudaBerkeleyHumanoidBatch } from "@dylanebert/shallot-gpu-physics/cuda";
import { BERKELEY_RESULT as R, BERKELEY_TASK as T } from "@dylanebert/shallot-rl/tasks";
import { hostLoad } from "../../bench/load";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { native } from "../src/native";

const mode = process.argv[2];
if (mode !== undefined && mode !== "--smoke" && mode !== "--physics") {
    throw new Error("Expected --smoke or --physics");
}
const smoke = mode === "--smoke";
const worlds = smoke ? 64 : 8192;
const unroll = 20;
// Stage 1 advances 440 * .02 = 8.8 seconds per world.
const steps = smoke ? unroll : 528;
const words = worlds * R.stride;
function checkLoad(label: string) {
    const sample = hostLoad();
    console.log(JSON.stringify({ label, ...sample }));
    if (sample.competingCpu > 100) throw new Error("Competing CPU exceeds 100%");
}

if (!smoke) checkLoad("start");
const env = mode === "--physics" ? undefined : new CudaBerkeleyTask(worlds);
const physics = env?.physics ?? new CudaBerkeleyHumanoidBatch(worlds);
const history = env ? native.deviceBuffer(unroll * words) : undefined;
const results = env?.devicePointers().results;
function step(i: number) {
    if (env && history && results) {
        env.step();
        native.copyDevice(history, (i % unroll) * words, results, words);
    } else {
        physics.step();
    }
}
function rollout(count: number) {
    for (let i = 0; i < count; i++) step(i);
    physics.synchronize();
}

try {
    if (env && smoke && history) {
        const expected = new Uint32Array(unroll * words);
        for (let i = 0; i < unroll; i++) {
            step(i);
            expected.set(env.readResults(), i * words);
        }
        const actual = native.deviceBuffer(expected.length, history);
        deepStrictEqual(new Uint32Array(actual.buffer, actual.byteOffset, actual.length), expected);
        console.log(`Retained history matches all ${expected.length} words`);
    } else {
        if (!env) physics.capture();
        const warm = performance.now();
        do {
            rollout(100);
        } while (performance.now() - warm < 2000);
        if (env) env.reset();
        else physics.restore();
        physics.synchronize();
        const start = performance.now();
        rollout(steps);
        const ms = performance.now() - start;
        checkLoad("end");
        const worldStepsPerSecond = (worlds * steps * 1000) / ms;
        console.log(
            JSON.stringify({
                mode: mode ?? "environment",
                worlds,
                steps,
                dt: T.dt,
                ms,
                msPerBatch: ms / steps,
                worldStepsPerSecond,
                simulatedSecondsPerSecond: worldStepsPerSecond * T.dt,
            }),
        );
    }
} finally {
    if (history) native.deviceBuffer(0, history);
    if (env) env.dispose();
    else physics.dispose();
}
