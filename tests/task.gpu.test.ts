import { expect, setDefaultTimeout, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import * as d from "typegpu/data";
import { CPUPolicy } from "../src/cpu-policy";
import { Evaluator, kernel } from "../src/evaluate";
import { ITERATION_SHAPE, Iteration } from "../src/iteration";
import { ppoLayout } from "../src/ppo";
import { headerBytes, parseHeader, RolloutRecorder, readFrame } from "../src/record";
import type { Environment, Task } from "../src/task";

setDefaultTimeout(120000);
const schema = d.struct({
    observation: d.arrayOf(d.f32, 67),
    finalObservation: d.arrayOf(d.f32, 67),
    reward: d.f32,
    terminated: d.u32,
    truncated: d.u32,
    steps: d.u32,
    state: d.u32,
});
// A three-step task with a distinct value at every observation index, so the
// coupling test is independent of humanoid physics and its reward implementation.
class Toy implements Environment {
    readonly resultSchema = schema;
    readonly actions: GPUBuffer;
    readonly results: GPUBuffer;
    readonly physics: { bodies: GPUBuffer };
    private readonly step;
    private readonly initialize;
    constructor(
        readonly device: GPUDevice,
        readonly numEnvs: number,
    ) {
        const b = (size: number) =>
            device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
        this.actions = b(numEnvs * 21 * 4);
        this.results = b(numEnvs * 139 * 4);
        this.physics = { bodies: b(numEnvs * BODY_LAYOUT.stride * 4) };
        this.step = kernel(
            device,
            [this.results],
            `if(i>=${numEnvs}u){return;}let r=i*139u;let t=b0[r+137u]+1u;for(var j=0u;j<67u;j++){b0[r+67u+j]=bitcast<u32>(f32(j)*0.01+f32(t)*0.001);b0[r+j]=select(b0[r+67u+j],bitcast<u32>(f32(j)*0.01),t==3u);}b0[r+134u]=bitcast<u32>(1.0);b0[r+136u]=u32(t==3u);b0[r+137u]=select(t,0u,t==3u);`,
            numEnvs,
        );
        this.initialize = kernel(
            device,
            [this.results],
            `if(i>=${numEnvs}u){return;}for(var j=0u;j<67u;j++){b0[i*139u+j]=bitcast<u32>(f32(j)*0.01);}`,
            numEnvs,
        );
        this.reset();
    }
    reset() {
        const e = this.device.createCommandEncoder();
        e.clearBuffer(this.results);
        this.initialize(e);
        this.device.queue.submit([e.finish()]);
        return this.results;
    }
    encode(e: GPUCommandEncoder) {
        this.step(e);
    }
    dispose() {
        this.actions.destroy();
        this.results.destroy();
        this.physics.bodies.destroy();
    }
}
const task: Task = {
    observations: 67,
    actions: 21,
    episodeLength: 3,
    create: (device, n) => new Toy(device, n),
};
async function read(device: GPUDevice, b: GPUBuffer, size = b.size) {
    const r = device.createBuffer({
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(b, 0, r, 0, size);
        device.queue.submit([e.finish()]);
        await r.mapAsync(GPUMapMode.READ);
        return r.getMappedRange().slice(0);
    } finally {
        r.unmap();
        r.destroy();
    }
}

test("task-sized iteration, evaluator, recorder and CPU checkpoint keep every observation and action", async () => {
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
    const shape = { ...ITERATION_SHAPE, observations: 67, actions: 21 },
        layout = ppoLayout(shape);
    const size = Math.max(layout.size, layout.terminal + 32768 * 67, 16 * 983040 * 21) * 4;
    const device = await adapter.requestDevice({
        requiredLimits: { maxBufferSize: size, maxStorageBufferBindingSize: size },
    });
    const iteration = new Iteration(device, 17, true, task),
        evaluator = new Evaluator(iteration.ppo, 29, task);
    const recorder = new RolloutRecorder(iteration.env, 2, 30, "ppo", 17);
    const failures: string[] = [];
    const check = (ok: boolean, label: string) => {
        if (!ok && failures.length < 32) failures.push(label);
    };
    const equal = (a: unknown, b: unknown, label: string) =>
        check(JSON.stringify(a) === JSON.stringify(b), label);
    try {
        iteration.reset();
        const e = device.createCommandEncoder();
        iteration.encodeRollout(e, 0, 30, (e) => recorder.encode(e));
        device.queue.submit([e.finish()]);
        const row = new Float32Array(await read(device, iteration.ppo.rollout, 30 * 92 * 4));
        for (let t = 0; t < 30; t++) {
            for (let j = 0; j < 67; j++)
                check(
                    Math.abs(row[t * 92 + j] - (j * 0.01 + (t % 3) * 0.001)) < 5e-7,
                    `rollout observation ${t}/${j}`,
                );
            for (let j = 0; j < 21; j++)
                check(Number.isFinite(row[t * 92 + 67 + j]), `raw action ${t}/${j}`);
            equal(
                Array.from(row.subarray(t * 92 + 89, t * 92 + 92)),
                [1, 1, Number(t % 3 === 2)],
                `rollout reward/discount/truncation ${t}`,
            );
        }
        const bytes = await recorder.drain(),
            header = parseHeader(headerBytes(recorder.header));
        equal(header.shape, [67, 21, 1], "record shape");
        const length = bytes.byteLength / 30,
            frames = readFrame(header, bytes.subarray(0, length));
        equal(
            [
                frames.length,
                frames[0].poses.length,
                frames[0].actions?.length,
                frames[0].reward,
                frames[0].episodeStep,
                frames[0].ended,
            ],
            [2, 1, 21, 1, 1, false],
            "record first frame",
        );
        const actions = new Float32Array(await read(device, iteration.env.actions)),
            last = readFrame(header, bytes.subarray(29 * length, 30 * length));
        equal(last[0].actions, Array.from(actions.subarray(0, 21)), "record actions");
        check(last[0].ended, "record truncation");
        for (let t = 0; t < 30; t++) {
            const frame = readFrame(header, bytes.subarray(t * length, (t + 1) * length))[0];
            for (let j = 0; j < 21; j++)
                check(
                    Math.abs(frame.actions![j] - Math.tanh(row[t * 92 + 67 + j])) < 5e-7,
                    `coupled action ${t}/${j}`,
                );
        }
        let evaluatedSteps = 0;
        const result = await evaluator.run(0, () => {
            evaluatedSteps++;
        });
        equal(
            [evaluatedSteps, result.episodeReward, result.rewardPerStep],
            [3, 3, 1],
            "task-sized evaluation",
        );
        const checkpoint = new Float32Array(
                await read(device, iteration.ppo.memory, (layout.deviation + 67) * 4),
            ),
            policy = new CPUPolicy(shape, checkpoint);
        const obs = Float32Array.from({ length: 67 }, (_, j) => j * 0.01);
        equal(
            [policy.values.length, policy.actions(obs).length],
            [layout.deviation + 67, 21],
            "checkpoint dimensions",
        );
        const storage = (size: number) =>
            device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            });
        const input = storage(67 * 4),
            noise = storage(21 * 4),
            output = storage(85 * 4);
        try {
            device.queue.writeBuffer(input, 0, obs);
            const inference = iteration.ppo.createInference(1, input, noise, output);
            const e = device.createCommandEncoder();
            inference.encode(e);
            device.queue.submit([e.finish()]);
            const gpu = new Float32Array(await read(device, output));
            for (let j = 0; j < 21; j++)
                check(
                    Math.abs(policy.actions(obs)[j] - gpu[j]) < 5e-6,
                    `checkpoint deterministic action ${j}`,
                );
        } finally {
            input.destroy();
            noise.destroy();
            output.destroy();
        }
        let rejectedObservation = false;
        try {
            policy.actions(new Float32Array(5));
        } catch {
            rejectedObservation = true;
        }
        check(rejectedObservation, "checkpoint rejects wrong observation size");
        const invalid = checkpoint.slice();
        invalid[layout.deviation + 66] = 0;
        let rejectedDeviation = false;
        try {
            new CPUPolicy(shape, invalid);
        } catch {
            rejectedDeviation = true;
        }
        check(rejectedDeviation, "checkpoint validates final normalizer deviation");
        expect(failures).toEqual([]);
    } finally {
        recorder.dispose();
        evaluator.dispose();
        iteration.dispose();
        device.destroy();
    }
});
