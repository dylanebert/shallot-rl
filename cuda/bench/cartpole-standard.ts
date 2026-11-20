import { createHash } from "node:crypto";
import os from "node:os";
import {
    CARTPOLE_TASK,
    createStandardCartpole,
    loadPolicy,
    ppoLayout,
} from "@dylanebert/shallot-rl";
import { CudaCartpoleTask } from "../src/cartpole-task";
import { CUDALearner } from "../src/learner";
import { native } from "../src/native";
import { createEvaluator } from "../src/training-backend";

const [path, episodesArg = "100", seedArg = "0"] = process.argv.slice(2);
const episodes = Number(episodesArg),
    seed = Number(seedArg);
if (
    !path ||
    !Number.isSafeInteger(episodes) ||
    episodes < 1 ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed > 0xffffffff
)
    throw new Error("Usage: bun bench/cartpole-standard.ts checkpoint.bin [episodes=100] [seed=0]");
const policy = await loadPolicy(path);
if (
    policy.shape.observations !== CARTPOLE_TASK.observation.size ||
    policy.shape.actions !== CARTPOLE_TASK.action.size
)
    throw new Error("Expected a CartpoleBalance checkpoint");
const shape = { ...policy.shape, trajectories: 1, steps: 1, minibatches: 1, epochs: 1 };
const layout = ppoLayout(policy.shape);
const n = shape.observations;
const learner = new CUDALearner(shape, {
    weights: policy.values.subarray(0, layout.parameters),
    mean: policy.values.subarray(layout.mean, layout.mean + n),
    variance: policy.values.subarray(layout.variance, layout.variance + n),
    deviation: policy.values.subarray(layout.deviation, layout.deviation + n),
    counters: new Uint32Array(3),
});
const env = new CudaCartpoleTask(1);
const port = createEvaluator(env, seed, true);
const scene = await createStandardCartpole();
const states = env.physics.devicePointers().resetStates;
const length = env.episodeSteps;
let portSum = 0,
    standardSum = 0;
try {
    console.log(
        JSON.stringify({
            host: os.hostname(),
            cpu: os.cpus()[0]?.model,
            os: os.release(),
            bun: Bun.version,
            ...native.deviceDescription(),
            checkpoint: path,
            sha256: createHash("sha256")
                .update(await Bun.file(path).bytes())
                .digest("hex"),
            episodes,
            seed,
            steps: length,
        }),
    );
    for (let episode = 0; episode < episodes; episode++) {
        const s = (seed + episode) >>> 0;
        env.reset(s);
        const [x, angle, velocity, omega] = native.deviceBuffer(4, states);
        scene.reset([x, angle, velocity, omega]);
        for (let step = 0; step < length; step++) port.step(learner, episode, step);
        const { lengths, returns } = port.read();
        if (lengths[0] !== length) throw new Error(`CUDA episode ${s} terminated at ${lengths[0]}`);
        const portReward = returns[0] / length;
        let total = 0;
        for (let step = 0; step < length; step++)
            total += scene.step(policy.action(scene.observation()));
        const standardReward = total / length;
        console.log(
            JSON.stringify({
                seed: s,
                port: portReward,
                standard: standardReward,
                difference: standardReward - portReward,
            }),
        );
        portSum += portReward;
        standardSum += standardReward;
    }
    const portMean = portSum / episodes,
        standardMean = standardSum / episodes;
    const relativeDifference = Math.abs(standardMean - portMean) / Math.abs(portMean);
    const pass = Number.isFinite(relativeDifference) && relativeDifference <= 0.05;
    console.log(JSON.stringify({ episodes, portMean, standardMean, relativeDifference, pass }));
    if (!pass) process.exitCode = 1;
} finally {
    scene.app.dispose();
    port.dispose();
    env.dispose();
    learner.dispose();
}
