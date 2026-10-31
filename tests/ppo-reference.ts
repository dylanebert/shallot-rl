/** Float64 scalar oracle, transcribed from Brax 0.14.2 losses.py, networks.py,
 * distribution.py, running_statistics.py and Optax 0.2.6. No kernel imports.
 * Matrices are nested output-neuron rows, independent of the GPU's flat layout.
 */
export interface Dense {
    weights: number[][];
    bias: number[];
}
export interface Transition {
    observation: number[];
    raw: number[];
    logProbability: number;
    reward: number;
    discount: number;
    truncation: number;
}
export interface Trajectory {
    transitions: Transition[];
    terminal: number[];
}
export interface Statistics {
    count: number;
    mean: number[];
    variance: number[];
    deviation: number[];
}
export interface NetworkState {
    parameters: Dense[];
    first: Dense[];
    second: Dense[];
}
export interface LearnerState {
    policy: NetworkState;
    value: NetworkState;
    statistics: Statistics;
    step: number;
}
const zeros = (network: Dense[]) =>
    network.map((layer) => ({
        weights: layer.weights.map((row) => row.map(() => 0)),
        bias: layer.bias.map(() => 0),
    }));
const logistic = (x: number) => 1 / (1 + Math.exp(-x));
const softplus = (x: number) => Math.max(0, x) + Math.log1p(Math.exp(-Math.abs(x)));
const logJacobian = (x: number) => 2 * (Math.log(2) - x - softplus(-2 * x));
function forward(network: Dense[], input: number[]) {
    const activations = [input];
    const pre: number[][] = [];
    for (let layer = 0; layer < network.length; layer++) {
        const { weights, bias } = network[layer];
        const z = weights.map((row, j) =>
            row.reduce((sum, w, i) => sum + w * activations[layer][i], bias[j]),
        );
        pre.push(z);
        activations.push(layer === network.length - 1 ? z : z.map((x) => x * logistic(x)));
    }
    return { activations, pre, output: activations[network.length] };
}
function backward(
    network: Dense[],
    cache: ReturnType<typeof forward>,
    output: number[],
    gradients: Dense[],
) {
    let delta = output;
    for (let layer = network.length - 1; layer >= 0; layer--) {
        const { weights } = network[layer];
        for (let j = 0; j < delta.length; j++) {
            gradients[layer].bias[j] += delta[j];
            for (let i = 0; i < weights[j].length; i++)
                gradients[layer].weights[j][i] += delta[j] * cache.activations[layer][i];
        }
        if (layer > 0)
            delta = cache.pre[layer - 1].map((z, i) => {
                const s = logistic(z);
                return (
                    weights.reduce((sum, row, j) => sum + row[i] * delta[j], 0) *
                    (s + z * s * (1 - s))
                );
            });
    }
}
function adam(state: NetworkState, gradient: Dense[], step: number) {
    for (let layer = 0; layer < gradient.length; layer++)
        for (const key of ["weights", "bias"] as const) {
            const gs = key === "bias" ? [gradient[layer].bias] : gradient[layer].weights;
            const ps =
                key === "bias" ? [state.parameters[layer].bias] : state.parameters[layer].weights;
            const ms = key === "bias" ? [state.first[layer].bias] : state.first[layer].weights;
            const vs = key === "bias" ? [state.second[layer].bias] : state.second[layer].weights;
            for (let row = 0; row < gs.length; row++)
                for (let i = 0; i < gs[row].length; i++) {
                    const g = gs[row][i];
                    ms[row][i] = 0.9 * ms[row][i] + 0.1 * g;
                    vs[row][i] = 0.999 * vs[row][i] + 0.001 * g * g;
                    ps[row][i] -=
                        (0.001 * (ms[row][i] / (1 - 0.9 ** step))) /
                        (Math.sqrt(vs[row][i] / (1 - 0.999 ** step)) + 1e-8);
                }
        }
}
export function updateStatistics(statistics: Statistics, data: Trajectory[]) {
    const observations = data.flatMap((trajectory) =>
        trajectory.transitions.map((transition) => transition.observation),
    );
    const count = statistics.count + observations.length;
    for (let i = 0; i < statistics.mean.length; i++) {
        const old = statistics.mean[i];
        const mean = old + observations.reduce((sum, x) => sum + x[i] - old, 0) / count;
        statistics.variance[i] += observations.reduce(
            (sum, x) => sum + (x[i] - old) * (x[i] - mean),
            0,
        );
        statistics.mean[i] = mean;
        statistics.deviation[i] = Math.min(
            1e6,
            Math.max(1e-6, Math.sqrt(Math.max(0, statistics.variance[i]) / count)),
        );
    }
    statistics.count = count;
}
export function referenceMinibatch(state: LearnerState, data: Trajectory[], noise: number[][]) {
    const normalize = (obs: number[]) =>
        obs.map((x, i) => (x - state.statistics.mean[i]) / state.statistics.deviation[i]);
    const pg = zeros(state.policy.parameters),
        vg = zeros(state.value.parameters);
    const policy = data.flatMap((seq) =>
        seq.transitions.map((x) => forward(state.policy.parameters, normalize(x.observation))),
    );
    const value = data.flatMap((seq) =>
        seq.transitions.map((x) => forward(state.value.parameters, normalize(x.observation))),
    );
    const targets: number[] = [],
        advantages: number[] = [];
    let cursor = 0;
    for (const trajectory of data) {
        const steps = trajectory.transitions.length;
        const bootstrap = forward(state.value.parameters, normalize(trajectory.terminal)).output[0];
        const baseline = value.slice(cursor, cursor + steps).map((x) => x.output[0]);
        const returns = new Array<number>(steps);
        let carry = 0;
        for (let t = steps - 1; t >= 0; t--) {
            const transition = trajectory.transitions[t];
            const mask = 1 - transition.truncation;
            const termination = (1 - transition.discount) * mask;
            const next = t === steps - 1 ? bootstrap : baseline[t + 1];
            const delta =
                (10 * transition.reward + 0.995 * (1 - termination) * next - baseline[t]) * mask;
            carry = delta + 0.995 * (1 - termination) * mask * 0.95 * carry;
            returns[t] = baseline[t] + carry;
        }
        for (let t = 0; t < steps; t++) {
            const transition = trajectory.transitions[t];
            const termination = (1 - transition.discount) * (1 - transition.truncation);
            const next = t === steps - 1 ? bootstrap : returns[t + 1];
            advantages.push(
                (10 * transition.reward + 0.995 * (1 - termination) * next - baseline[t]) *
                    (1 - transition.truncation),
            );
        }
        targets.push(...returns);
        cursor += steps;
    }
    const transitions = data.flatMap((x) => x.transitions);
    const n = transitions.length;
    const mean = advantages.reduce((sum, x) => sum + x, 0) / n;
    const std = Math.sqrt(advantages.reduce((sum, x) => sum + (x - mean) ** 2, 0) / n);
    const normalized = advantages.map((x) => (x - mean) / (std + 1e-8));
    let policyLoss = 0,
        valueLoss = 0,
        entropyLoss = 0;
    const logits: number[][] = [],
        baselines: number[] = [];
    for (let sample = 0; sample < n; sample++) {
        const transition = transitions[sample];
        const output = policy[sample].output;
        logits.push(output);
        baselines.push(value[sample].output[0]);
        const a = transition.raw.length;
        const loc = output.slice(0, a),
            scale = output.slice(a).map((x) => softplus(x) + 0.001);
        let logProbability = 0,
            entropy = 0;
        for (let j = 0; j < a; j++) {
            logProbability +=
                -0.5 * (transition.raw[j] / scale[j] - loc[j] / scale[j]) ** 2 -
                Math.log(2 * Math.PI) / 2 -
                Math.log(scale[j]) -
                logJacobian(transition.raw[j]);
            entropy +=
                (1 + Math.log(2 * Math.PI)) / 2 +
                Math.log(scale[j]) +
                logJacobian(loc[j] + scale[j] * noise[sample][j]);
        }
        const ratio = Math.exp(logProbability - transition.logProbability);
        const advantage = normalized[sample];
        policyLoss -=
            Math.min(ratio * advantage, Math.min(1.3, Math.max(0.7, ratio)) * advantage) / n;
        valueLoss += (0.25 * (targets[sample] - value[sample].output[0]) ** 2) / n;
        entropyLoss -= (0.01 * entropy) / n;
        const delta = output.map(() => 0);
        // Differentiate the selected surrogate, holding GAE and raw actions constant.
        const coefficient =
            (advantage >= 0 && ratio <= 1.3) || (advantage < 0 && ratio >= 0.7)
                ? (-ratio * advantage) / n
                : 0;
        for (let j = 0; j < a; j++) {
            const z = (transition.raw[j] - loc[j]) / scale[j];
            const entropySample = loc[j] + scale[j] * noise[sample][j];
            delta[j] = (coefficient * z) / scale[j] + (0.02 * Math.tanh(entropySample)) / n;
            delta[a + j] =
                ((coefficient * (z * z - 1)) / scale[j] +
                    (0.01 * (2 * Math.tanh(entropySample) * noise[sample][j] - 1 / scale[j])) / n) *
                logistic(output[a + j]);
        }
        backward(state.policy.parameters, policy[sample], delta, pg);
        backward(
            state.value.parameters,
            value[sample],
            [(0.5 * (value[sample].output[0] - targets[sample])) / n],
            vg,
        );
    }
    state.step++;
    adam(state.policy, pg, state.step);
    adam(state.value, vg, state.step);
    return {
        terms: [policyLoss + valueLoss + entropyLoss, policyLoss, valueLoss, entropyLoss],
        metrics: (() => {
            const a = transitions[0].raw.length;
            const loc = logits.flatMap((x) => x.slice(0, a));
            const scale = logits.flatMap((x) => x.slice(a).map((v) => softplus(v) + 0.001));
            const oldLoc = transitions.flatMap((x) => x.raw);
            const oldScale = oldLoc.map((x) => softplus(Math.fround(x * 0.3)) + 0.001);
            const kl =
                scale.reduce(
                    (sum, s, i) =>
                        sum +
                        Math.log(s / oldScale[i] + 1e-5) +
                        (oldScale[i] ** 2 + (oldLoc[i] - loc[i]) ** 2) / (2 * s ** 2) -
                        0.5,
                    0,
                ) / n;
            return [
                policyLoss + valueLoss + entropyLoss,
                policyLoss,
                valueLoss,
                entropyLoss,
                kl,
                scale.reduce((sum, s) => sum + s, 0) / scale.length,
                Math.max(...scale),
                Math.min(...scale),
                loc.reduce((sum, x) => sum + x, 0) / loc.length,
                Math.max(...loc),
                Math.min(...loc),
            ];
        })(),
        pg,
        vg,
        targets,
        advantages: normalized,
        logits,
        baselines,
    };
}
export function referenceAction(state: LearnerState, observation: number[], noise: number[]) {
    const input = observation.map(
        (x, i) => (x - state.statistics.mean[i]) / state.statistics.deviation[i],
    );
    const logits = forward(state.policy.parameters, input).output;
    const a = noise.length;
    const raw = noise.map((z, j) => logits[j] + (softplus(logits[a + j]) + 0.001) * z);
    const logProbability = raw.reduce((sum, x, j) => {
        const scale = softplus(logits[a + j]) + 0.001;
        return (
            sum -
            0.5 * (x / scale - logits[j] / scale) ** 2 -
            Math.log(2 * Math.PI) / 2 -
            Math.log(scale) -
            logJacobian(x)
        );
    }, 0);
    return [...raw.map(Math.tanh), ...raw, logProbability, ...logits];
}
export function networkState(parameters: Dense[]): NetworkState {
    return { parameters, first: zeros(parameters), second: zeros(parameters) };
}
