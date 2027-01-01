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
    valueObservation?: number[];
    raw: number[];
    logProbability: number;
    reward: number;
    discount: number;
    truncation: number;
}
export interface Trajectory {
    transitions: Transition[];
    terminal: number[];
    valueTerminal?: number[];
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
    valueStatistics?: Statistics;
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
        const x = activations[layer];
        const z = new Array<number>(bias.length);
        for (let j = 0; j < bias.length; j++) {
            const row = weights[j];
            let sum = bias[j];
            for (let i = 0; i < row.length; i++) sum += row[i] * x[i];
            z[j] = sum;
        }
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
        const x = cache.activations[layer];
        const carried = new Array<number>(x.length).fill(0);
        for (let j = 0; j < delta.length; j++) {
            const d = delta[j];
            const row = weights[j];
            const gradient = gradients[layer].weights[j];
            gradients[layer].bias[j] += d;
            for (let i = 0; i < row.length; i++) {
                gradient[i] += d * x[i];
                carried[i] += row[i] * d;
            }
        }
        if (layer > 0)
            delta = cache.pre[layer - 1].map((z, i) => {
                const s = logistic(z);
                return carried[i] * (s + z * s * (1 - s));
            });
    }
}
function adam(state: NetworkState, gradient: Dense[], step: number, learningRate: number) {
    const firstCorrection = 1 - 0.9 ** step;
    const secondCorrection = 1 - 0.999 ** step;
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
                        (learningRate * (ms[row][i] / firstCorrection)) /
                        (Math.sqrt(vs[row][i] / secondCorrection) + 1e-8);
                }
        }
}
export function updateStatistics(statistics: Statistics, data: Trajectory[], value = false) {
    const observations = data.flatMap((trajectory) =>
        trajectory.transitions.map((transition) =>
            value
                ? (transition.valueObservation ?? transition.observation)
                : transition.observation,
        ),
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
export function referenceMinibatch(
    state: LearnerState,
    data: Trajectory[],
    noise: number[][],
    {
        learningRate = 0.001,
        discounting = 0.995,
        gaeLambda = 0.95,
        rewardScaling = 10,
        maxGradNorm,
        clippingEpsilon = 0.3,
        entropyCost = 0.01,
    }: PPOCoefficients = {},
) {
    const normalize = (obs: number[]) =>
        obs.map((x, i) => (x - state.statistics.mean[i]) / state.statistics.deviation[i]);
    const valueStatistics = state.valueStatistics ?? state.statistics;
    const normalizeValue = (obs: number[]) =>
        obs.map((x, i) => (x - valueStatistics.mean[i]) / valueStatistics.deviation[i]);
    const pg = zeros(state.policy.parameters),
        vg = zeros(state.value.parameters);
    const policy = data.flatMap((seq) =>
        seq.transitions.map((x) => forward(state.policy.parameters, normalize(x.observation))),
    );
    const value = data.flatMap((seq) =>
        seq.transitions.map((x) =>
            forward(state.value.parameters, normalizeValue(x.valueObservation ?? x.observation)),
        ),
    );
    const targets: number[] = [],
        advantages: number[] = [];
    let cursor = 0;
    for (const trajectory of data) {
        const steps = trajectory.transitions.length;
        const bootstrap = forward(
            state.value.parameters,
            normalizeValue(trajectory.valueTerminal ?? trajectory.terminal),
        ).output[0];
        const baseline = value.slice(cursor, cursor + steps).map((x) => x.output[0]);
        const returns = new Array<number>(steps);
        let carry = 0;
        for (let t = steps - 1; t >= 0; t--) {
            const transition = trajectory.transitions[t];
            const mask = 1 - transition.truncation;
            const termination = (1 - transition.discount) * mask;
            const next = t === steps - 1 ? bootstrap : baseline[t + 1];
            const delta =
                (rewardScaling * transition.reward +
                    discounting * (1 - termination) * next -
                    baseline[t]) *
                mask;
            carry = delta + discounting * (1 - termination) * mask * gaeLambda * carry;
            returns[t] = baseline[t] + carry;
        }
        for (let t = 0; t < steps; t++) {
            const transition = trajectory.transitions[t];
            const termination = (1 - transition.discount) * (1 - transition.truncation);
            const next = t === steps - 1 ? bootstrap : returns[t + 1];
            advantages.push(
                (rewardScaling * transition.reward +
                    discounting * (1 - termination) * next -
                    baseline[t]) *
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
        baselines: number[] = [],
        ratios: number[] = [];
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
        ratios.push(ratio);
        const advantage = normalized[sample];
        const lower = 1 - clippingEpsilon;
        const upper = 1 + clippingEpsilon;
        policyLoss -=
            Math.min(ratio * advantage, Math.min(upper, Math.max(lower, ratio)) * advantage) / n;
        valueLoss += (0.25 * (targets[sample] - value[sample].output[0]) ** 2) / n;
        entropyLoss -= (entropyCost * entropy) / n;
        const delta = output.map(() => 0);
        // Differentiate the selected surrogate, holding GAE and raw actions constant.
        const coefficient =
            (advantage >= 0 && ratio <= upper) || (advantage < 0 && ratio >= lower)
                ? (-ratio * advantage) / n
                : 0;
        for (let j = 0; j < a; j++) {
            const z = (transition.raw[j] - loc[j]) / scale[j];
            const entropySample = loc[j] + scale[j] * noise[sample][j];
            const tanh = Math.tanh(entropySample);
            delta[j] = (coefficient * z) / scale[j] + (2 * entropyCost * tanh) / n;
            delta[a + j] =
                ((coefficient * (z * z - 1)) / scale[j] +
                    (entropyCost * (2 * tanh * noise[sample][j] - 1 / scale[j])) / n) *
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
    if (maxGradNorm !== undefined) {
        const rows = [...pg, ...vg].flatMap((layer) => [...layer.weights, layer.bias]);
        let squareSum = 0;
        for (const row of rows) for (const g of row) squareSum += g * g;
        const scale = maxGradNorm / Math.max(maxGradNorm, Math.sqrt(squareSum));
        for (const row of rows) for (let i = 0; i < row.length; i++) row[i] *= scale;
    }
    adam(state.policy, pg, state.step, learningRate);
    adam(state.value, vg, state.step, learningRate);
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
                scale.reduce((x, y) => Math.max(x, y)),
                scale.reduce((x, y) => Math.min(x, y)),
                loc.reduce((sum, x) => sum + x, 0) / loc.length,
                loc.reduce((x, y) => Math.max(x, y)),
                loc.reduce((x, y) => Math.min(x, y)),
            ];
        })(),
        pg,
        vg,
        targets,
        advantages: normalized,
        ratios,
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

/** The learner shape the fixture fills; structurally shallot-rl's PPOShape. */
interface PPOCoefficients {
    learningRate?: number;
    discounting?: number;
    gaeLambda?: number;
    rewardScaling?: number;
    maxGradNorm?: number;
    clippingEpsilon?: number;
    entropyCost?: number;
}

export interface ReferenceShape extends PPOCoefficients {
    observations: number;
    valueObservations?: number;
    actions: number;
    trajectories: number;
    minibatches: number;
    epochs: number;
    steps: number;
    policy: readonly number[];
    value: readonly number[];
}
/** Deterministic float32 learner state, rollout, entropy draws and permutations.
 * `continued` starts from nonzero normalizer statistics and Adam moments at step 7.
 * `ratios` sets old log-probabilities so each transition's first-update probability
 * ratio cycles through them; otherwise they cycle through fixed values.
 */
export function ppoFixture(
    shape: ReferenceShape,
    continued: boolean,
    observationShift = 0,
    ratios?: readonly number[],
) {
    const f = Math.fround;
    let k = 1;
    const network = (inputs: number, hidden: readonly number[], out: number) => {
        const sizes = [inputs, ...hidden, out];
        return sizes.slice(1).map(
            (width, layer): Dense => ({
                weights: Array.from({ length: width }, () =>
                    Array.from({ length: sizes[layer] }, () =>
                        f((Math.sin(k++ * 1.71) * 0.7) / Math.sqrt(sizes[layer])),
                    ),
                ),
                bias: Array.from({ length: width }, () => f(Math.cos(k++ * 0.47) * 0.13)),
            }),
        );
    };
    const state: LearnerState = {
        policy: networkState(network(shape.observations, shape.policy, 2 * shape.actions)),
        value: networkState(network(shape.valueObservations ?? shape.observations, shape.value, 1)),
        statistics: {
            count: continued ? 19 : 0,
            mean: Array.from({ length: shape.observations }, (_, i) =>
                f(continued ? 0.1 * Math.cos(i) : 0),
            ),
            variance: Array.from({ length: shape.observations }, (_, i) =>
                f(continued ? 8 + i : 0),
            ),
            deviation: Array.from({ length: shape.observations }, (_, i) =>
                f(continued ? Math.sqrt((8 + i) / 19) : 1),
            ),
        },
        step: continued ? 7 : 0,
    };
    if (continued)
        for (const network of [state.policy, state.value])
            for (let l = 0; l < network.parameters.length; l++) {
                network.first[l].weights = network.first[l].weights.map((row) =>
                    row.map(() => f(0.003 * Math.sin(k++))),
                );
                network.first[l].bias = network.first[l].bias.map(() => f(0.002 * Math.cos(k++)));
                network.second[l].weights = network.second[l].weights.map((row) =>
                    row.map(() => f(0.0001 + 0.0002 * Math.abs(Math.cos(k++)))),
                );
                network.second[l].bias = network.second[l].bias.map(() =>
                    f(0.0001 + 0.0002 * Math.abs(Math.sin(k++))),
                );
            }
    const data: Trajectory[] = Array.from({ length: shape.trajectories }, (_, s) => ({
        transitions: Array.from({ length: shape.steps }, (_, t) => ({
            observation: Array.from({ length: shape.observations }, (_, j) =>
                f(observationShift + Math.sin((s * shape.steps + t + 1) * (j + 1) * 0.73) * 1.7),
            ),
            raw: Array.from({ length: shape.actions }, (_, j) =>
                f(0.9 * Math.cos((s + 1) * (t + 2) + j)),
            ),
            logProbability: f([-0.2, -1.8, -0.7, -2.5][(s + t) % 4]),
            reward: f(Math.sin(s * 1.7 + t * 0.9) * 0.3 + 0.05),
            discount: (s + t) % 5 === 2 ? 0 : 1,
            truncation: (s + t) % 7 === 3 ? 1 : 0,
        })),
        terminal: Array.from({ length: shape.observations }, (_, j) =>
            f(0.8 * Math.cos(s + j * 0.4)),
        ),
    }));
    const v = shape.valueObservations;
    if (v !== undefined) {
        state.valueStatistics = {
            count: state.statistics.count,
            mean: Array.from({ length: v }, (_, i) => f(continued ? 0.4 + 0.1 * Math.cos(i) : 0)),
            variance: Array.from({ length: v }, (_, i) => f(continued ? 4 + i : 0)),
            deviation: Array.from({ length: v }, (_, i) =>
                f(continued ? Math.sqrt((4 + i) / 19) : 1),
            ),
        };
        for (const [s, trajectory] of data.entries()) {
            for (const [t, row] of trajectory.transitions.entries())
                row.valueObservation = Array.from({ length: v }, (_, j) =>
                    f(1.2 + 0.9 * Math.cos((s * shape.steps + t + 1) * (j + 1) * 0.49)),
                );
            trajectory.valueTerminal = Array.from({ length: v }, (_, j) =>
                f(-0.8 + Math.sin(s + j * 0.6)),
            );
        }
    }
    const permutations = Array.from({ length: shape.epochs }, (_, epoch) =>
        Array.from(
            { length: shape.trajectories },
            (_, i) => (shape.trajectories - 1 - i + epoch) % shape.trajectories,
        ),
    );
    const noise = Array.from({ length: shape.epochs * shape.trajectories * shape.steps }, (_, i) =>
        Array.from({ length: shape.actions }, (_, j) => f(1.2 * Math.sin(i * 2.21 + j + 0.1))),
    );
    if (ratios) {
        // The update normalizes with statistics that already include this rollout.
        const statistics = structuredClone(state.statistics);
        updateStatistics(statistics, data);
        data.forEach((trajectory, s) => {
            trajectory.transitions.forEach((x, t) => {
                const input = x.observation.map(
                    (v, i) => (v - statistics.mean[i]) / statistics.deviation[i],
                );
                const logits = forward(state.policy.parameters, input).output;
                const a = x.raw.length;
                let logProbability = 0;
                for (let j = 0; j < a; j++) {
                    const scale = softplus(logits[a + j]) + 0.001;
                    logProbability +=
                        -0.5 * ((x.raw[j] - logits[j]) / scale) ** 2 -
                        Math.log(2 * Math.PI) / 2 -
                        Math.log(scale) -
                        logJacobian(x.raw[j]);
                }
                x.logProbability = f(
                    logProbability - Math.log(ratios[(s * shape.steps + t) % ratios.length]),
                );
            });
        });
    }
    return { state, data, permutations, noise };
}
export type PPOFixture = ReturnType<typeof ppoFixture>;
/** A layer in Flax's [input, output] order, weights then bias. */
export function flatten(layer: Dense) {
    const result: number[] = [];
    for (let i = 0; i < layer.weights[0].length; i++)
        for (const row of layer.weights) result.push(row[i]);
    return [...result, ...layer.bias];
}
/** The fixture as the host rollout batch crosses to a learner, with noiseKey for the
 * learner's own draws; noise is the fixture's, for a test that writes draws to a device
 * learner itself. A test of a learner that draws its own sets the fixture's noise to the
 * draws it read back before referenceUpdate. Old distributions are nonuniform
 * ([raw, 0.3 raw]) to exercise the shuffled trajectory lookup.
 */
export function referenceBatch({ data, noise, permutations }: PPOFixture, noiseKey = 0) {
    const f = Math.fround;
    const rows = data.flatMap((seq) =>
        seq.transitions.flatMap((x) => [
            ...x.observation,
            ...x.raw,
            x.logProbability,
            x.reward,
            x.discount,
            x.truncation,
        ]),
    );
    const rollout = rows.concat(
        data.flatMap((seq) => seq.terminal),
        data.flatMap((seq) =>
            seq.transitions.flatMap((x) => [...x.raw, ...x.raw.map((v) => f(v * 0.3))]),
        ),
    );
    return {
        rollout: new Float32Array(rollout),
        noise: new Float32Array(noise.flat()),
        permutation: new Uint32Array(permutations.flat()),
        noiseKey,
    };
}
/** One iteration: the normalizer, then every epoch's minibatches in permutation order.
 * Mutates the fixture's state; returns the last minibatch and the minibatch-mean metrics.
 */
export function referenceUpdate(
    shape: ReferenceShape,
    { state, data, noise, permutations }: PPOFixture,
) {
    updateStatistics(state.statistics, data);
    if (state.valueStatistics) updateStatistics(state.valueStatistics, data, true);
    let last!: ReturnType<typeof referenceMinibatch>;
    let noiseOffset = 0;
    const metrics = new Array<number>(11).fill(0);
    const size = shape.trajectories / shape.minibatches;
    for (const permutation of permutations)
        for (let batch = 0; batch < shape.minibatches; batch++) {
            const selected = permutation
                .slice(batch * size, (batch + 1) * size)
                .map((i) => data[i]);
            last = referenceMinibatch(
                state,
                selected,
                noise.slice(noiseOffset, noiseOffset + size * shape.steps),
                shape,
            );
            last.metrics.forEach((value, i) => {
                metrics[i] += value / (shape.epochs * shape.minibatches);
            });
            noiseOffset += size * shape.steps;
        }
    return { last, metrics };
}

/** iteration.ts's integer hash, in u32. */
export function hash(x0: number) {
    let x = x0 >>> 0;
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d) >>> 0;
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
    return (x ^ (x >>> 16)) >>> 0;
}
// Adding 0.5 rounds in float32 above 2^23, as every generator computes it.
const uniform = (x: number) => Math.fround((hash(x) >>> 8) + 0.5) / 16777216;
/** The iteration's entropy draws, as iteration.ts's noise kernel generates them on WebGPU
 * and a native learner generates them from the batch's noiseKey: the draw at flat index e
 * over [epoch, minibatch, sample, action] is gaussian(e ^ hash(noiseKey)), here for e in
 * [first, first + count). In float64, so a float32 generator is within a few ulps of it.
 */
export function entropyNoise(noiseKey: number, count: number, first = 0) {
    const key = hash(noiseKey);
    return Float64Array.from({ length: count }, (_, i) => {
        const x = ((first + i) ^ key) >>> 0;
        return (
            Math.sqrt(-2 * Math.log(uniform(x))) *
            // The angle is rounded to float32 as every generator forms it.
            Math.cos(Math.fround(Math.fround(6.28318530718) * uniform((x ^ 0xa511e9b3) >>> 0)))
        );
    });
}
