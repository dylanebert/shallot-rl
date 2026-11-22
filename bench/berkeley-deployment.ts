import { BERKELEY_RESULT, BERKELEY_TASK } from "../src/berkeley-task";
import { loadPolicy } from "../src/cpu-policy";
import { runStandardBerkeley } from "../src/standard-berkeley";

const [checkpoint, seedArg, portArg] = Bun.argv.slice(2);
const seed = Number(seedArg);
const port = Number(portArg);
if (!checkpoint || !seedArg || !Number.isInteger(seed) || !Number.isFinite(port) || port <= 0)
    throw new Error("Usage: bun bench/berkeley-deployment.ts checkpoint seed port-reward-per-step");

const episodes = 100;
const { physics, joints, episodeSteps } = BERKELEY_TASK;
const flags = physics.bodyCount * physics.stride + joints.length + BERKELEY_RESULT.terminated;
let earlyFalls = 0;
const returns = await runStandardBerkeley(
    await loadPolicy(checkpoint),
    episodes,
    seed,
    (frame) => {
        const row = new Uint32Array(frame.buffer, frame.byteOffset, frame.byteLength / 4);
        if (row[flags] && row[flags + 2] < episodeSteps) earlyFalls++;
    },
    true,
);
const standard = returns.reduce((sum, reward) => sum + reward, 0) / episodes;
const relativeGap = Math.abs(standard - port) / port;
console.log(JSON.stringify({ seed, episodes, standard, port, relativeGap, earlyFalls }));
if (!(relativeGap <= 0.05)) throw new Error("Standard reward differs from the port by over 5%");
