import { expect, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { PPO } from "../src/ppo";
import {
    type Dense,
    type LearnerState,
    networkState,
    referenceAction,
    referenceMinibatch,
    updateStatistics,
} from "../src/ppo-reference";

// Mac seed 0, iteration 88, Adam step 45057, minibatch sample 62.
// Retain the captured logits/raw action/log probability/entropy draw exactly;
// zero input weights isolate squashing/entropy arithmetic from dense kernels.
const mu = 6.342954158782959,
    rawScale = 50.29890060424805,
    draw = 2.0821533203125;
const observation = [
    -1.7987415790557861, -0.8402994871139526, -0.5421225428581238, 0.11596958339214325,
    -10.261703491210938,
];
const transition = {
    observation,
    raw: [-28.987403869628906],
    logProbability: 51.47504806518555,
    reward: 0.030183959752321243,
    discount: 1,
    truncation: 0,
};
const shape = {
    observations: 5,
    actions: 1,
    policy: [1],
    value: [1],
    trajectories: 1,
    steps: 1,
    minibatches: 1,
    epochs: 1,
};
const flat = (network: Dense[]) =>
    network.flatMap((layer) => [
        ...Array.from({ length: layer.weights[0].length }, (_, i) =>
            layer.weights.map((row) => row[i]),
        ).flat(),
        ...layer.bias,
    ]);
async function setup() {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const device = await adapter.requestDevice();
    device.addEventListener("uncapturederror", (e) => {
        throw new Error(e.error.message);
    });
    const p = new PPO(device, shape);
    const state: LearnerState = {
        policy: networkState([
            { weights: [Array(5).fill(0)], bias: [0] },
            { weights: [[0], [0]], bias: [mu, rawScale] },
        ]),
        value: networkState([
            { weights: [Array(5).fill(0)], bias: [0] },
            { weights: [[0]], bias: [0] },
        ]),
        statistics: {
            count: 0,
            mean: Array(5).fill(0),
            variance: Array(5).fill(0),
            deviation: Array(5).fill(1),
        },
        step: 0,
    };
    device.queue.writeBuffer(
        p.memory,
        0,
        new Float32Array([...flat(state.policy.parameters), ...flat(state.value.parameters)]),
    );
    return { device, p, state };
}
async function read(device: GPUDevice, buffer: GPUBuffer) {
    const b = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(buffer, 0, b, 0, buffer.size);
    device.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(b.getMappedRange().slice(0));
    b.unmap();
    b.destroy();
    return data;
}
function close(actual: ArrayLike<number>, expected: number[]) {
    const scale = Math.max(1e-30, ...expected.map(Math.abs));
    expect(Array.from(actual).every(Number.isFinite)).toBe(true);
    expect(Math.max(...expected.map((x, i) => Math.abs(actual[i] - x))) / scale).toBeLessThan(1e-4);
}
test("captured large positive raw action squashes finitely", async () => {
    const { device, p, state } = await setup();
    const buffers: GPUBuffer[] = [];
    const buffer = (size: number) => {
        const b = device.createBuffer({
            size,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        buffers.push(b);
        return b;
    };
    try {
        const obs = buffer(20),
            noise = buffer(4),
            out = buffer(20);
        device.queue.writeBuffer(obs, 0, new Float32Array(observation));
        device.queue.writeBuffer(noise, 0, new Float32Array([draw]));
        const e = device.createCommandEncoder();
        p.createInference(1, obs, noise, out).encode(e);
        device.queue.submit([e.finish()]);
        close(await read(device, out), referenceAction(state, observation, [draw]));
    } finally {
        for (const b of buffers) b.destroy();
        p.dispose();
        device.destroy();
    }
}, 30000);
test("captured entropy sample above 100 has finite gradients and Adam update", async () => {
    const { device, p, state } = await setup();
    try {
        const data = [{ transitions: [transition], terminal: observation }];
        updateStatistics(state.statistics, data);
        const expected = referenceMinibatch(state, data, [[draw]]);
        const rollout = new Float32Array([
            ...observation,
            ...transition.raw,
            transition.logProbability,
            transition.reward,
            1,
            0,
            ...observation,
        ]);
        device.queue.writeBuffer(p.rollout, 0, rollout);
        device.queue.writeBuffer(p.noise, 0, new Float32Array([draw]));
        device.queue.writeBuffer(p.permutation, 0, new Uint32Array([0]));
        const e = device.createCommandEncoder();
        p.encodeUpdate(e);
        device.queue.submit([e.finish()]);
        const memory = await read(device, p.memory),
            l = p.layout;
        close(memory.subarray(l.gradient, l.gradient + l.parameters), [
            ...flat(expected.pg),
            ...flat(expected.vg),
        ]);
        close(memory.subarray(0, l.parameters), [
            ...flat(state.policy.parameters),
            ...flat(state.value.parameters),
        ]);
        close(memory.subarray(l.firstMoment, l.firstMoment + l.parameters), [
            ...flat(state.policy.first),
            ...flat(state.value.first),
        ]);
        close(memory.subarray(l.secondMoment, l.secondMoment + l.parameters), [
            ...flat(state.policy.second),
            ...flat(state.value.second),
        ]);
        close(memory.subarray(l.terms, l.terms + 4), expected.terms);
    } finally {
        p.dispose();
        device.destroy();
    }
}, 30000);
