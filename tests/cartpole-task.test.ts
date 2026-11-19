import { test } from "bun:test";
import { CudaCartpoleBatch, cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { registerCartpoleTests } from "@dylanebert/shallot-rl/testing/cartpole";

if (cudaAvailable()) {
    const { CudaCartpoleTask } = await import("../src/cartpole-task");
    registerCartpoleTests("cuda", (worlds, options) => {
        const task = new CudaCartpoleTask(worlds);
        const reference = options?.forceReference ? new CudaCartpoleBatch(worlds) : undefined;
        return {
            reset: (seed) => task.reset(seed),
            setActions: (actions) => task.setActions(actions),
            step: () => task.step(),
            stepWithTransition() {
                let terminalBodies!: Float32Array;
                task.step(() => {
                    terminalBodies = task.readBodies();
                });
                return { results: task.readResults(), terminalBodies };
            },
            results: () => task.readResults(),
            bodies: () => task.readBodies(),
            compareForceStep(actions, forces) {
                if (!reference) throw new Error("Missing force reference batch");
                const mask = new Uint32Array(worlds).fill(1);
                const states = new Float32Array(4 * worlds);
                task.physics.reset(mask, states);
                reference.reset(mask, states);
                task.setActions(actions);
                task.step();
                reference.setForces(forces);
                reference.step();
                const b = reference.rows().bodies;
                return {
                    taskBodies: task.readBodies(),
                    referenceBodies: new Float32Array(b.buffer, b.byteOffset, b.length),
                };
            },
            evaluateBodies(bodies) {
                task.physics.writeBodies(0, bodies);
                task.evaluateBodies();
            },
            stepWithBodyOverride(word, value) {
                task.step(undefined, () => task.physics.writeBodies(word, Float32Array.of(value)));
            },
            dispose() {
                reference?.dispose();
                task.dispose();
            },
        };
    });
} else test.skip("CUDA cartpole task (requires linux-x64 and /dev/nvidia0)", () => {});
