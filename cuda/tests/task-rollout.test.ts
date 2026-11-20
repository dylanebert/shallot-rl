import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    CARTPOLE_TASK,
    CPUPolicy,
    PPO_DEFAULTS,
    ppoLayout,
    CARTPOLE_RESULT_LAYOUT as R,
} from "@dylanebert/shallot-rl";

import { HUMANOID_RESULT, HUMANOID_TASK } from "@dylanebert/shallot-rl/humanoid-task";

const cases = [
    {
        name: "cartpole",
        observations: CARTPOLE_TASK.observation.size,
        actions: CARTPOLE_TASK.action.size,
        episodeLength: CARTPOLE_TASK.episodeLength,
        result: R,
        async create(worlds: number) {
            const { CudaCartpoleTask } = await import("../src/cartpole-task");
            return new CudaCartpoleTask(worlds);
        },
    },
    {
        name: "humanoid",
        observations: HUMANOID_TASK.observations,
        actions: HUMANOID_TASK.actions,
        episodeLength: HUMANOID_TASK.episodeLength,
        result: HUMANOID_RESULT,
        async create(worlds: number) {
            const { CudaHumanoidTask } = await import("../src/humanoid-task");
            return new CudaHumanoidTask(worlds);
        },
    },
];

for (const { name, observations, actions: width, episodeLength, result: R, create } of cases)
    for (const retained of [false, true])
        test.skipIf(!cudaAvailable())(
            retained
                ? `CUDA ${name} retained 16x30 history matches scalar rows`
                : `CUDA ${name} actor and two-chunk rollout preserve actions, bounds and terminal lanes`,
            async () => {
                const worlds = retained ? 2 : 4;
                const chunks = retained ? 16 : 2;
                const shape = {
                    ...PPO_DEFAULTS,
                    observations,
                    actions: width,
                    trajectories: chunks * worlds,
                    minibatches: 1,
                    epochs: 1,
                    steps: retained ? 30 : 2,
                };
                const layout = ppoLayout(shape);
                const { observations: o, actions: a, trajectories, steps } = shape;
                const { CUDALearner } = await import("../src/learner");
                const { native } = await import("../src/native");
                const { initialTrainingState, encodeCheckpoint } = await import(
                    "../src/training-state"
                );
                const seed = retained ? 0 : 17;
                const initial = initialTrainingState(shape, seed);
                const task = await create(worlds);
                const learner = new CUDALearner(shape, initial);
                const cpu = new CPUPolicy(
                    shape,
                    new Float32Array(encodeCheckpoint(shape, learner.readCheckpointState())),
                );
                const outputStride = 3 * a + 1;
                const output = native.deviceBuffer(worlds * outputStride);
                const actions = native.deviceBuffer(worlds * a);
                try {
                    task.reset(seed);
                    task.setActions(new Float32Array(worlds * a));
                    const lead = retained ? 10 : steps;
                    for (let step = 0; step < episodeLength - lead; step++) {
                        if (retained) task.step();
                        else task.evaluateBodies();
                    }
                    const pointers = task.devicePointers();
                    const data = new Float32Array(
                        layout.oldDistribution + trajectories * steps * 2 * a,
                    );
                    const fields = {
                        worlds,
                        ...pointers,
                        seed,
                        counter: 7,
                        resultStride: R.stride,
                        observationOffset: R.observation,
                        rewardOffset: R.reward,
                        terminatedOffset: R.terminated,
                        truncatedOffset: R.truncated,
                    };
                    const actor = {
                        worlds,
                        observations: pointers.results,
                        observationStride: R.stride,
                        observationOffset: R.observation,
                        actions,
                        output,
                        outputStride,
                        rawOffset: 0,
                        logProbabilityOffset: a,
                        meanOffset: a + 1,
                        logitOffset: 2 * a + 1,
                        seed,
                        counter: fields.counter,
                    };
                    for (let step = 0; step < chunks * steps; step++) {
                        const before = task.readResults();
                        const beforeFloats = new Float32Array(
                            before.buffer,
                            before.byteOffset,
                            before.length,
                        );
                        learner.act({ ...actor, step, deterministic: true });
                        const deterministic = native.deviceBuffer(worlds * a, actions);
                        for (let w = 0; w < worlds; w++) {
                            const base = w * R.stride + R.observation;
                            const expected = cpu.actions(beforeFloats.subarray(base, base + o));
                            for (let j = 0; j < a; j++)
                                expect(
                                    Math.abs(expected[j] - deterministic[w * a + j]),
                                ).toBeLessThan(2e-5);
                        }
                        learner.act({ ...actor, step, deterministic: false });
                        learner.rolloutBefore({ ...fields, step });
                        expect(native.deviceBuffer(worlds * a, pointers.actions)).toEqual(
                            native.deviceBuffer(worlds * a, actions),
                        );
                        const acted = native.deviceBuffer(worlds * outputStride, output);
                        task.step(
                            undefined,
                            !retained && step === 0
                                ? () =>
                                      task.physics.writeBodies(
                                          BODY_LAYOUT.stride + BODY_LAYOUT.position,
                                          Float32Array.of(NaN),
                                      )
                                : undefined,
                        );
                        learner.rolloutAfter({ ...fields, step });
                        const after = task.readResults();
                        const afterFloats = new Float32Array(
                            after.buffer,
                            after.byteOffset,
                            after.length,
                        );
                        for (let w = 0; w < worlds; w++) {
                            const base = w * R.stride;
                            const sample =
                                (Math.floor(step / steps) * worlds + w) * steps + (step % steps);
                            const row = sample * layout.row;
                            const input = base + R.observation;
                            const out = w * outputStride;
                            const terminated = Number(!retained && step === 0 && w === 0);
                            const truncated = Number(step === lead - 1 && (retained || w !== 0));
                            expect(after[base + R.terminated]).toBe(terminated);
                            expect(after[base + R.truncated]).toBe(truncated);
                            data.set(beforeFloats.subarray(input, input + o), row);
                            data.set(acted.subarray(out, out + a + 1), row + o);
                            data.set(
                                [afterFloats[base + R.reward], 1 - terminated, truncated],
                                row + o + a + 1,
                            );
                            data.set(
                                acted.subarray(out + a + 1, out + outputStride),
                                layout.oldDistribution + sample * 2 * a,
                            );
                            if (step % steps === steps - 1)
                                data.set(
                                    afterFloats.subarray(input, input + o),
                                    layout.terminal + Math.floor(sample / steps) * o,
                                );
                        }
                    }
                    const { rollout } = learner.readRolloutForTest(worlds);
                    if (!retained) expect(rollout[o + a + 2]).toBe(0); // world 0, step 0 terminated
                    expect(
                        new Uint32Array(rollout.buffer, rollout.byteOffset, rollout.length),
                    ).toEqual(new Uint32Array(data.buffer));
                } finally {
                    native.deviceBuffer(0, actions);
                    native.deviceBuffer(0, output);
                    learner.dispose();
                    task.dispose();
                }
            },
        );
