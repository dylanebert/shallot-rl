import { BERKELEY_RESULT } from "../src/berkeley-task";
import { loadPolicy } from "../src/cpu-policy";
import { type PPOShape, ppoLayout } from "../src/ppo";

interface Dense {
    kernel: number[][];
    bias: number[];
}
interface Export {
    actor: Dense[];
    critic: Dense[];
    mean: Record<"state" | "privileged_state", number[]>;
    std: Export["mean"];
    observations: number[][];
    actions: number[][];
}

const shape: PPOShape = {
    observations: BERKELEY_RESULT.observations,
    valueObservations: BERKELEY_RESULT.valueObservations,
    actions: 12,
    policy: [512, 256, 128],
    value: [512, 256, 128],
    trajectories: 8192,
    minibatches: 32,
    epochs: 4,
    steps: 20,
};

const [input, base] = Bun.argv.slice(2);
if (!input || !base)
    throw new Error("Usage: bun bench/export-berkeley-brax.ts tensors.json output-base");
const data: Export = await Bun.file(input).json();
const layout = ppoLayout(shape);
const values = new Float32Array(layout.checkpointEnd + 4);
for (const [network, layers] of [
    [data.actor, layout.p.layers],
    [data.critic, layout.v.layers],
] as const) {
    if (network.length !== layers.length) throw new Error("Unexpected Brax layer count");
    for (const [i, layer] of layers.entries()) {
        const { kernel, bias } = network[i];
        if (
            kernel.length !== layer.input ||
            kernel.some((row) => row.length !== layer.width) ||
            bias.length !== layer.width
        )
            throw new Error(`Unexpected Brax layer shape at ${i}`);
        for (const [j, row] of kernel.entries()) values.set(row, layer.weight + j * layer.width);
        values.set(bias, layer.bias);
    }
}
const critic = layout.valueNormalizer;
if (!critic) throw new Error("Expected asymmetric normalizers");
for (const [key, norm, width] of [
    ["state", layout, shape.observations],
    ["privileged_state", critic, critic.size],
] as const) {
    const { mean, std } = data;
    if (mean[key].length !== width || std[key].length !== width)
        throw new Error(`Unexpected Brax normalizer shape for ${key}`);
    values.set(mean[key], norm.mean);
    values.set(std[key], norm.deviation);
}
await Bun.write(`${base}.bin`, values);
await Bun.write(
    `${base}.json`,
    JSON.stringify({ format: "shallot-ppo-1", bytes: layout.checkpointEnd * 4, shape }),
);
const policy = await loadPolicy(base);
if (data.observations.length !== 8 || data.actions.length !== 8)
    throw new Error("Expected eight Brax inference samples");
let maxError = 0;
for (const [i, obs] of data.observations.entries()) {
    const action = policy.actions(obs);
    for (const [j, actual] of action.entries())
        maxError = Math.max(maxError, Math.abs(actual - data.actions[i][j]));
}
console.log({ samples: data.actions.length, maxError });
if (!(maxError <= 1e-5)) throw new Error("Brax deterministic inference mismatch");
