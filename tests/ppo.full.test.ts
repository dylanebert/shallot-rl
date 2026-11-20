import { GO1_PPO_SHAPE, PPO_DEFAULTS, type PPOShape } from "@dylanebert/shallot-rl";
import { ppoParity } from "./ppo-parity";

const networks = { policy: PPO_DEFAULTS.policy, value: PPO_DEFAULTS.value };
const cartpole = { observations: 5, actions: 1, ...networks };
const humanoid = { observations: 67, actions: 21, ...networks };
// Training's minibatch: 1024 trajectories of 30 steps, 30720 samples in each GEMM's k.
const minibatch = { trajectories: 1024, steps: 30, minibatches: 1, epochs: 1 };
for (const [name, shape, continued, observationShift] of [
    [
        "Go1 training minibatch",
        { ...GO1_PPO_SHAPE, trajectories: 256, minibatches: 1, epochs: 1 },
        true,
        0.2,
    ],
    ["cartpole training minibatch", { ...cartpole, ...minibatch }, true, 0.2],
    ["humanoid training minibatch", { ...humanoid, ...minibatch }, true, 0.2],
] as [string, PPOShape, boolean, number][])
    ppoParity(name, shape, continued, observationShift);
