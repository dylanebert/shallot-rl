import { test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { type Go1Backend, registerGo1Tests } from "@dylanebert/shallot-rl/testing/go1";
import { CudaGo1Task } from "../src/go1-task";

function cuda(worlds: number, valueSteps?: number): Go1Backend {
    const env = new CudaGo1Task(worlds, valueSteps);
    return {
        reset: (seed) => env.reset(seed),
        setActions: (actions) => env.setActions(actions),
        step: () => env.step(),
        stepWithTransition() {
            const before = env.readBodies();
            let terminal!: Float32Array;
            let result!: Float32Array;
            env.step(() => {
                terminal = env.readBodies();
                result = env.readResult();
            });
            return { before, terminal, result };
        },
        snapshot: () => ({
            bodies: env.readBodies(),
            result: env.readResult(),
            info: env.readHistory(),
        }),
        writeHistory: (offset, words) => env.writeHistory(offset, words),
        valueCapture:
            valueSteps === undefined
                ? undefined
                : {
                      capture: (time) => env.captureValue(time),
                      read: () => env.readValues(),
                  },
        dispose: () => env.dispose(),
    };
}

if (cudaAvailable()) registerGo1Tests("cuda", cuda);
else test.skip("cuda Go1 task (requires linux-x64 and /dev/nvidia0)", () => {});
