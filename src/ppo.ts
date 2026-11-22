import { BERKELEY_RESULT, BERKELEY_TASK } from "./berkeley-task";
import { OP3_ACTIONS, OP3_OBSERVATIONS } from "./op3-task";
import { LOSS_METRICS } from "./ppo-metrics";

/** Brax 0.14.2 CartpoleBalance settings. Batch size counts trajectories, not steps. */
export const PPO_DEFAULTS = {
    policy: [32, 32, 32, 32],
    value: [256, 256, 256, 256, 256],
    trajectories: 32768,
    minibatches: 32,
    epochs: 16,
    steps: 30,
} as const;

/** Playground's Go1JoystickFlatTerrain PPO batch and coefficients. */
export const GO1_PPO_SHAPE = {
    observations: 48,
    valueObservations: 123,
    actions: 12,
    trajectories: 8192,
    steps: 20,
    minibatches: 32,
    epochs: 4,
    policy: [512, 256, 128],
    value: [512, 256, 128],
    learningRate: 3e-4,
    discounting: 0.97,
    rewardScaling: 1,
    maxGradNorm: 1,
} as const satisfies PPOShape;

/** Playground's BerkeleyHumanoidJoystickFlatTerrain PPO batch and coefficients. */
export const BERKELEY_PPO_SHAPE = {
    observations: BERKELEY_RESULT.observations,
    valueObservations: BERKELEY_RESULT.valueObservations,
    actions: BERKELEY_TASK.joints.length,
    trajectories: 8192,
    steps: 20,
    minibatches: 32,
    epochs: 4,
    policy: [512, 256, 128],
    value: [512, 256, 128],
    learningRate: 3e-4,
    discounting: 0.97,
    rewardScaling: 1,
    maxGradNorm: 1,
    clippingEpsilon: 0.2,
    entropyCost: 0.005,
} as const satisfies PPOShape;

/** Playground's default locomotion PPO batch and coefficients, as used by Op3Joystick. */
export const OP3_PPO_SHAPE = {
    observations: OP3_OBSERVATIONS,
    actions: OP3_ACTIONS,
    trajectories: 8192,
    steps: 20,
    minibatches: 32,
    epochs: 4,
    policy: [128, 128, 128, 128],
    value: [256, 256, 256, 256, 256],
    learningRate: 3e-4,
    discounting: 0.97,
    rewardScaling: 1,
    maxGradNorm: 1,
} as const satisfies PPOShape;

export interface PPOShape {
    observations: number;
    /** Critic input width for asymmetric checkpoints. */
    valueObservations?: number;
    actions: number;
    trajectories: number;
    minibatches: number;
    epochs: number;
    steps: number;
    policy: readonly number[];
    value: readonly number[];
    learningRate?: number;
    discounting?: number;
    gaeLambda?: number;
    rewardScaling?: number;
    maxGradNorm?: number;
    clippingEpsilon?: number;
    entropyCost?: number;
}

/** All offsets are floats. Dense kernels use Flax's [input, output] ordering. */
export function ppoLayout(shape: PPOShape) {
    const o = shape.observations,
        v = shape.valueObservations ?? o,
        a = shape.actions;
    const n = (shape.steps * shape.trajectories) / shape.minibatches;
    const b = shape.trajectories / shape.minibatches;
    let cursor = 0,
        alignment = 1;
    const reserve = (size: number) => {
        const offset = Math.ceil(cursor / alignment) * alignment;
        cursor = offset + size;
        return offset;
    };
    const network = (
        inputs: number,
        hidden: readonly number[],
        output: number,
        samples: number,
    ) => {
        const sizes = [inputs, ...hidden, output];
        return sizes.slice(1).map((width, i) => {
            const input = sizes[i];
            return { input, width, weight: reserve(input * width), bias: reserve(width), samples };
        });
    };
    const policy = network(o, shape.policy, 2 * a, n);
    const value = network(v, shape.value, 1, n + b);
    const parameters = cursor;
    alignment = 4;
    const gradient = reserve(parameters),
        firstMoment = reserve(parameters),
        secondMoment = reserve(parameters);
    const mean = reserve(o),
        variance = reserve(o),
        deviation = reserve(o);
    const valueNormalizer =
        shape.valueObservations === undefined
            ? undefined
            : {
                  size: v,
                  mean: reserve(v),
                  variance: reserve(v),
                  deviation: reserve(v),
              };
    const checkpointEnd = cursor;
    const cache = (layers: typeof policy, samples: number) => {
        const input = reserve(samples * layers[0].input);
        const result = layers.map((layer) => ({
            ...layer,
            pre: reserve(samples * layer.width),
            activation: reserve(samples * layer.width),
            delta: reserve(samples * layer.width),
            partial: reserve((layer.input + 1) * layer.width * Math.ceil(n / 512)),
        }));
        return { input, layers: result };
    };
    const p = cache(policy, n),
        critic = cache(value, n + b);
    const returns = reserve(n),
        advantage = reserve(n),
        terms = reserve(4);
    const metrics = reserve(LOSS_METRICS.length);
    const sampleTerms = reserve(n * 3);
    const scratch = reserve(
        Math.max(n * 3, Math.ceil((shape.trajectories * shape.steps) / 1024) * Math.max(o, v)),
    );
    // Rollout: sequence-major [observation..., raw_action..., old_log_prob, reward, discount, truncation].
    const row = o + a + 4;
    return {
        parameters,
        gradient,
        firstMoment,
        secondMoment,
        mean,
        variance,
        deviation,
        valueNormalizer,
        checkpointEnd,
        p,
        v: critic,
        returns,
        advantage,
        terms,
        scratch,
        sampleTerms,
        metrics,
        oldDistribution: shape.trajectories * shape.steps * row + shape.trajectories * o,
        size: Math.ceil(cursor / 4) * 4,
        n,
        b,
        row,
        terminal: shape.trajectories * shape.steps * row,
    };
}
