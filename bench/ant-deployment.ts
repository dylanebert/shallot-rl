import { antModel, BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { antTask, ANT_RESULT_LAYOUT as R } from "../src/ant-task";
import { loadPolicy } from "../src/cpu-policy";
import { runStandardAnt } from "../src/standard-ant";

import { antDeploymentSummary, type Exit } from "./ant-deployment-summary";

const [checkpoint, seedArg, portArg, episodesArg = "100"] = Bun.argv.slice(2);
const seed = Number(seedArg);
const port = Number(portArg);
const episodes = Number(episodesArg);
if (
    !checkpoint ||
    !seedArg ||
    !Number.isInteger(seed) ||
    !Number.isFinite(port) ||
    port <= 0 ||
    !Number.isInteger(episodes) ||
    episodes < 2
)
    throw new Error(
        "Usage: bun bench/ant-deployment.ts checkpoint seed port-reward-per-step [episodes]",
    );

const policy = await loadPolicy(checkpoint);
const { actions, episodeSteps, maxHeight } = antTask(policy.scale);
const result = (antModel(policy.scale).bodies.length + 1) * BODY_LAYOUT.stride + actions;
const exits: Exit[] = [];
const returns = await runStandardAnt(
    policy,
    episodes,
    seed,
    (frame) => {
        const row = new Uint32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
        if (row[result + R.terminated]) {
            const floats = new Float32Array(frame.buffer, frame.byteOffset, row.length);
            exits.push(floats[result + R.finalObservation] > maxHeight ? "hop" : "low");
        } else if (row[result + R.truncated]) exits.push("horizon");
    },
    true,
);
const summary = antDeploymentSummary(
    returns.map((score) => score * episodeSteps),
    exits,
    episodeSteps,
);
const relativeGap = Math.abs(summary.rewardPerStep - port) / port;
console.log(JSON.stringify({ seed, port, relativeGap, ...summary }));
if (!(relativeGap <= 0.05)) throw new Error("Standard reward differs from the port by over 5%");
