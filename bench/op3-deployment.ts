import { loadPolicy } from "../src/cpu-policy";
import { OP3_ACTIONS, OP3_RESULT, op3Task } from "../src/op3-task";
import { runStandardOp3 } from "../src/standard-op3";

const [checkpoint, seedArg, portArg] = Bun.argv.slice(2);
const seed = Number(seedArg);
const port = Number(portArg);
if (!checkpoint || !seedArg || !Number.isInteger(seed) || !Number.isFinite(port) || port <= 0)
    throw new Error("Usage: bun bench/op3-deployment.ts checkpoint seed port-reward-per-step");

const episodes = 100;
const policy = await loadPolicy(checkpoint);
const { physics, episodeSteps } = op3Task(policy.scale);
const flags = physics.bodyCount * physics.stride + OP3_ACTIONS + OP3_RESULT.terminated;
let earlyFalls = 0;
const returns = await runStandardOp3(
    policy,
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
