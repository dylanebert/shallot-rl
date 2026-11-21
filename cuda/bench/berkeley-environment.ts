import { deepStrictEqual } from "node:assert";
import { CudaBerkeleyHumanoidBatch } from "@dylanebert/shallot-gpu-physics/cuda";
import { loadPolicy } from "@dylanebert/shallot-rl";
import { BERKELEY_RESULT as R, BERKELEY_TASK as T } from "@dylanebert/shallot-rl/tasks";
import { hostLoad } from "../../bench/load";
import { CudaBerkeleyTask } from "../src/berkeley-task";
import { CUDALearner } from "../src/learner";
import { native } from "../src/native";
import { createEvaluator } from "../src/training-backend";

const mode = Bun.argv[2];
const path = Bun.env.BERKELEY_POLICY;
const seed = 42;
if (mode !== undefined && mode !== "--smoke" && mode !== "--physics") {
    throw new Error("Expected --smoke or --physics");
}
const smoke = mode === "--smoke";
if (mode === undefined && !path)
    throw new Error("Set BERKELEY_POLICY to the packed Berkeley checkpoint base");
const worlds = smoke ? 64 : 8192;
const unroll = 20;
// Match Playground's 1200 steps at 50 Hz.
const steps = smoke ? unroll : 24 * T.hz;
// Match the original 8.8-second rollout as an untimed policy prelude.
const prelude = 528;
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
const pointers = env?.devicePointers();
const actionWords = worlds * T.joints.length;
const controlBytes = BigInt(actionWords * Float32Array.BYTES_PER_ELEMENT);
let controls: bigint | undefined;

async function captureControls(task: CudaBerkeleyTask, output: bigint, path: string) {
    const { shape, layout, values } = await loadPolicy(path);
    const norm = layout.valueNormalizer;
    if (
        shape.actions !== task.actionWidth ||
        shape.observations !== R.observations ||
        shape.valueObservations !== R.valueObservations ||
        !norm
    ) {
        throw new Error("Expected a Berkeley checkpoint");
    }
    const n = shape.observations;
    const learner = new CUDALearner(
        { ...shape, trajectories: worlds, steps: 1, minibatches: 1, epochs: 1 },
        {
            weights: values.subarray(0, layout.parameters),
            mean: values.subarray(layout.mean, layout.mean + n),
            variance: values.subarray(layout.variance, layout.variance + n),
            deviation: values.subarray(layout.deviation, layout.deviation + n),
            valueNormalizer: {
                mean: values.subarray(norm.mean, norm.mean + norm.size),
                variance: values.subarray(norm.variance, norm.variance + norm.size),
                deviation: values.subarray(norm.deviation, norm.deviation + norm.size),
            },
            counters: new Uint32Array(3),
        },
    );
    const evaluator = createEvaluator(task, seed, true);
    const { actions } = task.devicePointers();
    try {
        evaluator.reset(0);
        for (let i = 0; i < prelude + steps; i++) {
            evaluator.step(learner, 0, i, () =>
                native.copyDevice(output, i * actionWords, actions, actionWords),
            );
        }
        physics.synchronize();
        return task.eventCounts();
    } finally {
        evaluator.dispose();
        learner.dispose();
    }
}
function step(i: number) {
    if (env && history && pointers) {
        if (controls)
            native.copyDevice(
                pointers.actions,
                0,
                controls + BigInt(i) * controlBytes,
                actionWords,
            );
        env.step();
        native.copyDevice(history, (i % unroll) * words, pointers.results, words);
    } else {
        physics.step();
    }
}
function rollout(count: number, offset = 0) {
    for (let i = 0; i < count; i++) step(i + offset);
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
        let captured: Float64Array | undefined;
        if (env && path) {
            controls = native.deviceBuffer((prelude + steps) * actionWords);
            captured = await captureControls(env, controls, path);
        } else physics.capture();
        const warm = performance.now();
        do {
            rollout(100);
        } while (performance.now() - warm < 2000);
        if (env) {
            env.reset(seed);
            rollout(prelude);
        } else {
            physics.restore();
            physics.synchronize();
        }
        const before = env?.eventCounts();
        const start = performance.now();
        rollout(steps, env ? prelude : 0);
        const ms = performance.now() - start;
        checkLoad("end");
        const counts = env?.eventCounts();
        if (captured) deepStrictEqual(counts, captured);
        const eventsPerWorld =
            counts &&
            before &&
            Object.fromEntries(
                ["commandRenewals", "pushes", "resets"].map((name, lane) => {
                    let total = 0;
                    let min = Infinity;
                    let max = 0;
                    for (let i = lane; i < counts.length; i += 3) {
                        const count = counts[i] - before[i];
                        total += count;
                        min = Math.min(min, count);
                        max = Math.max(max, count);
                    }
                    return [name, { total, mean: total / worlds, min, max }];
                }),
            );
        const worldStepsPerSecond = (worlds * steps * 1000) / ms;
        console.log(
            JSON.stringify({
                mode: mode ?? "environment",
                worlds,
                steps,
                dt: T.dt,
                ms,
                eventsPerWorld,
                msPerBatch: ms / steps,
                worldStepsPerSecond,
                simulatedSecondsPerSecond: worldStepsPerSecond * T.dt,
            }),
        );
    }
} finally {
    if (controls) native.deviceBuffer(0, controls);
    if (history) native.deviceBuffer(0, history);
    if (env) env.dispose();
    else physics.dispose();
}
