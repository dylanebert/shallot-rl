// Diagnostic: a Playground (MuJoCo) HumanoidWalk policy written into the port learner's
// parameters and normalizer, then Brax's stochastic 128-world evaluation on the GPU HumanoidWalk.
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { Evaluator } from "../../src/evaluate";
import { HUMANOID } from "../../src/humanoid";
import { PPO, PPO_DEFAULTS } from "../../src/ppo";

const [path, runs = "3"] = process.argv.slice(2);
const p = await Bun.file(path).json();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("no adapter");
const shape = { ...PPO_DEFAULTS, observations: 67, actions: 21 };
const device = await adapter.requestDevice({
    requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
});
const ppo = new PPO(device, shape, true);
const l = ppo.layout;
const memory = new Float32Array(l.deviation + 67);
l.p.layers.forEach((layer, i) => {
    const w: number[][] = p.policy[`['params']['hidden_${i}']['kernel']`];
    const b: number[] = p.policy[`['params']['hidden_${i}']['bias']`];
    if (w.length !== layer.input || w[0].length !== layer.width)
        throw new Error(`layer ${i} shape`);
    for (const [k, row] of w.entries()) memory.set(row, layer.weight + k * layer.width);
    memory.set(b, layer.bias);
});
if (process.env.DETERMINISTIC) {
    // Scale logits to -20: softplus + 0.001 leaves a 0.001 standard deviation.
    const last = l.p.layers.at(-1)!;
    for (let k = 0; k < last.input; k++)
        for (let c = 21; c < 42; c++) memory[last.weight + k * last.width + c] = 0;
    for (let c = 21; c < 42; c++) memory[last.bias + c] = -20;
}
memory.set(p.mean, l.mean);
memory.set(
    p.std.map((s: number) => s * s),
    l.variance,
);
memory.set(p.std, l.deviation);
device.queue.writeBuffer(ppo.memory, 0, memory);
const evaluator = new Evaluator(ppo, 0xa511e9b3, HUMANOID);
for (let i = 0; i < Number(runs); i++) {
    const { rewardPerStep, episodeReward } = await evaluator.run(i);
    console.log(
        JSON.stringify({
            index: i,
            rewardPerStep,
            episodeReward,
            adapter: adapter.info.description,
        }),
    );
}
process.exit(0);
