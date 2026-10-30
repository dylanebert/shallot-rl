import {
    type Dense,
    type LearnerState,
    referenceMinibatch,
    type Trajectory,
    updateStatistics,
} from "../tests/ppo-reference";

// Exact captured f32 inputs promoted to the existing independent float64 oracle.
const dir = process.argv[2];
if (!dir) throw new Error("Use capture-directory");
const meta = await Bun.file(`${dir}/capture.json`).json();
const memory = new Float32Array(await Bun.file(`${dir}/before.bin`).arrayBuffer());
const rollout = new Float32Array(await Bun.file(`${dir}/rollout.bin`).arrayBuffer());
const noise = new Float32Array(await Bun.file(`${dir}/noise.bin`).arrayBuffer());
const permutation = new Uint32Array(await Bun.file(`${dir}/permutation.bin`).arrayBuffer());
const counters = new Uint32Array(await Bun.file(`${dir}/counters.bin`).arrayBuffer());
const { layout: l, shape: s, batch } = meta;
function network(
    layers: { input: number; width: number; weight: number; bias: number }[],
    offset: number,
): Dense[] {
    return layers.map((layer) => ({
        weights: Array.from({ length: layer.width }, (_, j) =>
            Array.from(
                { length: layer.input },
                (_, i) => memory[offset + layer.weight + i * layer.width + j],
            ),
        ),
        bias: Array.from(memory.subarray(offset + layer.bias, offset + layer.bias + layer.width)),
    }));
}
const state: LearnerState = {
    policy: {
        parameters: network(l.p.layers, 0),
        first: network(l.p.layers, l.firstMoment),
        second: network(l.p.layers, l.secondMoment),
    },
    value: {
        parameters: network(l.v.layers, 0),
        first: network(l.v.layers, l.firstMoment),
        second: network(l.v.layers, l.secondMoment),
    },
    statistics: {
        count: counters[0] + counters[1] * 2 ** 32,
        mean: Array.from(memory.subarray(l.mean, l.mean + 5)),
        variance: Array.from(memory.subarray(l.variance, l.variance + 5)),
        deviation: Array.from(memory.subarray(l.deviation, l.deviation + 5)),
    },
    step: counters[2],
};
function trajectory(index: number): Trajectory {
    return {
        transitions: Array.from({ length: s.steps }, (_, time) => {
            const row = (index * s.steps + time) * l.row;
            return {
                observation: Array.from(rollout.subarray(row, row + 5)),
                raw: [rollout[row + 5]],
                logProbability: rollout[row + 6],
                reward: rollout[row + 7],
                discount: rollout[row + 8],
                truncation: rollout[row + 9],
            };
        }),
        terminal: Array.from(
            rollout.subarray(l.terminal + index * 5, l.terminal + (index + 1) * 5),
        ),
    };
}
if (batch === 0)
    updateStatistics(
        state.statistics,
        Array.from({ length: s.trajectories }, (_, i) => trajectory(i)),
    );
const epoch = Math.floor(batch / s.minibatches),
    mini = batch % s.minibatches;
const data = Array.from({ length: l.b }, (_, i) =>
    trajectory(permutation[epoch * s.trajectories + mini * l.b + i]),
);
const draws = Array.from({ length: l.n }, (_, i) => [noise[batch * l.n + i]]);
console.log(
    JSON.stringify({
        oracleStart: true,
        iteration: meta.iteration,
        batch,
        adamStep: state.step + 1,
        trajectories: data.length,
        samples: l.n,
    }),
);
const start = performance.now();
const result = referenceMinibatch(state, data, draws);
function flatten(network: Dense[]) {
    return network.flatMap((layer) => [
        ...Array.from({ length: layer.weights[0].length }, (_, i) =>
            layer.weights.map((row) => row[i]),
        ).flat(),
        ...layer.bias,
    ]);
}
const tensors = {
    parameters: [...flatten(state.policy.parameters), ...flatten(state.value.parameters)],
    firstMoment: [...flatten(state.policy.first), ...flatten(state.value.first)],
    secondMoment: [...flatten(state.policy.second), ...flatten(state.value.second)],
    gradients: [...flatten(result.pg), ...flatten(result.vg)],
    terms: result.terms,
    targets: result.targets,
    advantages: result.advantages,
    logits: result.logits.flat(),
    baselines: result.baselines,
};
const summary = {
    seconds: (performance.now() - start) / 1000,
    tensors: Object.fromEntries(
        Object.entries(tensors).map(([name, values]) => [
            name,
            {
                count: values.length,
                nonFinite: values.filter((x) => !Number.isFinite(x)).length,
                maxAbs: values.reduce(
                    (m, x) => (Number.isFinite(x) ? Math.max(m, Math.abs(x)) : m),
                    0,
                ),
            },
        ]),
    ),
};
console.log(JSON.stringify(summary));
await Bun.write(`${dir}/oracle-summary.json`, JSON.stringify(summary, null, 2));
for (const [name, values] of Object.entries(tensors))
    await Bun.write(`${dir}/oracle-${name}.bin`, new Float64Array(values));
