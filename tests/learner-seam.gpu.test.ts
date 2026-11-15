import { expect, setDefaultTimeout, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { Evaluator } from "../src/evaluate";
import { HUMANOID } from "../src/humanoid";
import { Iteration } from "../src/iteration";
import type { HostParameters, Learner } from "../src/learner";
import { ppoLayout } from "../src/ppo";
import { entropyNoise } from "../src/ppo-reference";
import { CARTPOLE } from "../src/task";
import { WebGPULearner } from "../src/webgpu-learner";
import { ITERATION_SHAPE, Iteration as UnseamedIteration } from "./fixtures/unseamed-iteration";

setDefaultTimeout(1800000);

function equal(actual: HostParameters, expected: HostParameters) {
    for (const key of Object.keys(expected) as (keyof HostParameters)[]) {
        const a = actual[key];
        const b = expected[key];
        // Compare bits, including signed zero, rather than float equality/tolerances.
        expect(
            Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(
                Buffer.from(b.buffer, b.byteOffset, b.byteLength),
            ),
            key,
        ).toBe(true);
    }
}

for (const task of [CARTPOLE, HUMANOID]) {
    test(`${task === CARTPOLE ? "cartpole" : "HumanoidWalk"}: first two seeded iterations equal 695b5ce, device and host seam`, async () => {
        await setupGlobals();
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter || adapter.info.device === "null-backend")
            throw new Error("Real GPU required");
        const shape = {
            ...ITERATION_SHAPE,
            observations: task.observations,
            actions: task.actions,
        };
        const l = ppoLayout(shape);
        const size =
            4 *
            Math.max(
                l.size,
                l.terminal + 32768 * task.observations,
                16 * 983040 * task.actions,
                16 * 32768,
                l.oldDistribution +
                    shape.trajectories * shape.steps * 2 * task.actions +
                    shape.epochs * shape.trajectories +
                    2,
            );
        const device = await adapter.requestDevice({
            requiredLimits: { maxBufferSize: size, maxStorageBufferBindingSize: size },
        });
        device.addEventListener("uncapturederror", (e) => {
            throw new Error(e.error.message);
        });
        const expected: HostParameters[] = [];
        const evaluations: Awaited<ReturnType<Evaluator["run"]>>[] = [];
        try {
            for (const mode of ["unseamed", "device", "host"]) {
                const iteration =
                    mode === "unseamed"
                        ? new UnseamedIteration(device, 7, true, task)
                        : new Iteration(device, 7, true, task);
                const bridge = new WebGPULearner(iteration.ppo);
                const evaluator = new Evaluator(iteration.ppo, (7 ^ 0xa511e9b3) >>> 0, task);
                // A stand-in external learner exercises only the public plain-data contract.
                // Its math is still PPO, but both batch and result cross the host boundary.
                const host: Learner = {
                    async update(batch) {
                        const pending = batch.readHost();
                        expect(batch.readHost()).toBe(pending);
                        const data = await pending;
                        device.queue.writeBuffer(iteration.ppo.rollout, 0, data.rollout);
                        // The entropy draws stay on the device; only their key crosses, and
                        // it regenerates them: the first and last draws near the float64
                        // generator, within 1024 float32 ulps (2^-13), as WGSL's log and cos
                        // are approximate (at most 29 on dylan-gpu's A10G); a wrong key is O(1) off.
                        const count = iteration.ppo.noise.size / 4;
                        for (const first of [0, count - 4096]) {
                            const read = device.createBuffer({
                                size: 4096 * 4,
                                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                            });
                            const e = device.createCommandEncoder();
                            e.copyBufferToBuffer(iteration.ppo.noise, first * 4, read, 0, 4096 * 4);
                            device.queue.submit([e.finish()]);
                            await read.mapAsync(GPUMapMode.READ);
                            const drawn = new Float32Array(read.getMappedRange().slice(0));
                            read.destroy();
                            const expected = entropyNoise(data.noiseKey, 4096, first);
                            let worst = 0;
                            for (let i = 0; i < 4096; i++)
                                worst = Math.max(
                                    worst,
                                    Math.abs(drawn[i] - expected[i]) /
                                        (2 ** -23 * Math.max(1, Math.abs(expected[i]))),
                                );
                            console.log(JSON.stringify({ first, worstUlps: worst }));
                            expect(worst).toBeLessThanOrEqual(1024);
                        }
                        device.queue.writeBuffer(iteration.ppo.permutation, 0, data.permutation);
                        const result = await bridge.update(batch);
                        const parameters = await result.readHost();
                        return { readHost: async () => parameters };
                    },
                    dispose() {},
                };
                try {
                    iteration.reset();
                    const initialReward = await evaluator.run(0);
                    if (mode === "unseamed") evaluations.push(initialReward);
                    else expect(initialReward).toEqual(evaluations[0]);
                    for (let index = 0; index < 2; index++) {
                        for (let first = 0; first < 480; first += 30) {
                            const e = device.createCommandEncoder();
                            iteration.encodeRollout(e, first, first + 30);
                            device.queue.submit([e.finish()]);
                        }
                        if (iteration instanceof Iteration) {
                            await iteration.learn(mode === "host" ? host : undefined);
                        } else {
                            for (let first = 0; first < 512; first++) {
                                const e = device.createCommandEncoder();
                                iteration.encodeUpdate(e, first, first + 1);
                                device.queue.submit([e.finish()]);
                                void device.queue.onSubmittedWorkDone();
                                await new Promise<void>((resolve) => setImmediate(resolve));
                            }
                            await device.queue.onSubmittedWorkDone();
                        }
                        const parameters = await bridge.parameters.readHost();
                        for (const values of Object.values(parameters))
                            expect([...values].every(Number.isFinite)).toBe(true);
                        if (mode === "unseamed") expected.push(parameters);
                        else equal(parameters, expected[index]);
                        if (index === 1) {
                            const reward = await evaluator.run(1);
                            if (mode === "unseamed") evaluations.push(reward);
                            else expect(reward).toEqual(evaluations[1]);
                        }
                        iteration.env.reset((7 + Math.imul(index + 1, 0x9e3779b9)) >>> 0);
                    }
                } finally {
                    evaluator.dispose();
                    iteration.dispose();
                }
            }
        } finally {
            device.destroy();
        }
    });
}
