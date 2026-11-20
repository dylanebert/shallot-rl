import { test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { registerHumanoidTests } from "@dylanebert/shallot-rl/testing/humanoid";

if (cudaAvailable()) {
    const { CudaHumanoidTask } = await import("../src/humanoid-task");
    registerHumanoidTests("CUDA humanoid", (worlds) => {
        const task = new CudaHumanoidTask(worlds);
        return {
            reset: (seed) => task.reset(seed),
            readBodies: () => task.readBodies(),
            readResults: () => task.readResults(),
            step(actions) {
                let bodies!: Float32Array;
                task.setActions(actions);
                task.step(() => {
                    bodies = task.readBodies();
                });
                return { bodies, results: task.readResults() };
            },
            transition(bodies) {
                task.physics.writeBodies(0, bodies);
                task.evaluateBodies();
                return task.readResults();
            },
            dispose: () => task.dispose(),
        };
    });
} else test.skip("CUDA humanoid task (requires linux-x64 and an NVIDIA device)", () => {});
