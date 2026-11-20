import type { HumanoidBackend } from "@dylanebert/shallot-rl/testing/humanoid";

export async function cudaBackend() {
    const { CudaHumanoidTask } = await import("../src/humanoid-task");
    return (worlds: number): HumanoidBackend => {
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
    };
}
