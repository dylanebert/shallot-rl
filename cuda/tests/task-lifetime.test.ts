import { expect, test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";

const tasks = {
    cartpole: async () => (await import("../src/cartpole-task")).CudaCartpoleTask,
    humanoid: async () => (await import("../src/humanoid-task")).CudaHumanoidTask,
    Go1: async () => (await import("../src/go1-task")).CudaGo1Task,
    OP3: async () => (await import("../src/op3-task")).CudaOp3Task,
    Ant: async () => (await import("../src/ant-task")).CudaAntTask,
    Berkeley: async () => (await import("../src/berkeley-task")).CudaBerkeleyTask,
};

for (const [name, load] of Object.entries(tasks))
    test.skipIf(!cudaAvailable())(
        `CUDA ${name} refuses a bad seed, short actions and use after disposal`,
        async () => {
            const Task = await load();
            const task = new Task(2);
            const results = () => ("readResult" in task ? task.readResult() : task.readResults());
            try {
                task.reset(0xffffffff);
                const first = results();
                for (const seed of [-1, 1.5, 2 ** 32, Number.NaN])
                    expect(() => task.reset(seed), `seed ${seed}`).toThrow(/seed/i);
                for (const count of [0, task.actionWidth, 2 * task.actionWidth + 1])
                    expect(() => task.setActions(new Float32Array(count)), `${count}`).toThrow();
                expect(results()).toEqual(first);
            } finally {
                task.dispose();
            }
            task.dispose();
            for (const use of [
                () => task.reset(),
                () => task.step(),
                () => task.setActions(new Float32Array(2 * task.actionWidth)),
                () => task.devicePointers(),
                () => task.readBodies(),
                results,
            ])
                expect(use).toThrow(/dispose/i);
        },
    );
