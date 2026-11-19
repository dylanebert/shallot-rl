import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { GO1, Go1JoystickFlatTerrain } from "../src/go1";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import { ValueRollout } from "../src/value-rollout";
import { type Go1Backend, registerGo1Tests } from "./go1-backend";

async function webgpu(worlds: number, valueSteps?: number): Promise<Go1Backend> {
    let env!: Go1JoystickFlatTerrain;
    let rollout: ValueRollout | undefined;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "go1",
                gpu: {},
                initialize(world) {
                    world.gpu.device.addEventListener("uncapturederror", (e) =>
                        console.error(e.error.message),
                    );
                    env = new Go1JoystickFlatTerrain(world.gpu.device, worlds);
                    if (valueSteps !== undefined)
                        rollout = new ValueRollout(
                            env.device,
                            env.results,
                            worlds,
                            valueSteps,
                            1,
                            GO1.valueObservation!,
                            GO1_RESULT_LAYOUT.terminated,
                        );
                },
            },
        ],
    });
    const { device, physics, results, history } = env;
    const capture = rollout;
    const bodyBytes = physics.bodies.size;
    const staging = new Map<number, GPUBuffer>();
    const stage = (size: number) => {
        let buffer = staging.get(size);
        if (!buffer) {
            buffer = device.createBuffer({
                size,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
            staging.set(size, buffer);
        }
        return buffer;
    };
    const submit = (encode: (e: GPUCommandEncoder) => void) => {
        const e = device.createCommandEncoder();
        encode(e);
        device.queue.submit([e.finish()]);
    };
    const read = async (buffer: GPUBuffer) => {
        await buffer.mapAsync(GPUMapMode.READ);
        const bytes = buffer.getMappedRange().slice(0);
        buffer.unmap();
        return bytes;
    };
    return {
        reset(seed) {
            env.reset(seed);
        },
        setActions(actions) {
            device.queue.writeBuffer(env.actions, 0, actions);
        },
        step() {
            submit((e) => env.encode(e));
        },
        async stepWithTransition() {
            const buffer = stage(2 * bodyBytes + results.size);
            submit((e) => {
                e.copyBufferToBuffer(physics.bodies, 0, buffer, 0, bodyBytes);
                env.encode(e, (beforeReset) => {
                    beforeReset.copyBufferToBuffer(physics.bodies, 0, buffer, bodyBytes, bodyBytes);
                    beforeReset.copyBufferToBuffer(results, 0, buffer, 2 * bodyBytes, results.size);
                });
            });
            const bytes = await read(buffer);
            return {
                before: new Float32Array(bytes, 0, bodyBytes / 4),
                terminal: new Float32Array(bytes, bodyBytes, bodyBytes / 4),
                result: new Float32Array(bytes, 2 * bodyBytes),
            };
        },
        async snapshot() {
            const buffer = stage(bodyBytes + results.size + history.size);
            submit((e) => {
                e.copyBufferToBuffer(physics.bodies, 0, buffer, 0, bodyBytes);
                e.copyBufferToBuffer(results, 0, buffer, bodyBytes, results.size);
                e.copyBufferToBuffer(history, 0, buffer, bodyBytes + results.size, history.size);
            });
            const bytes = await read(buffer);
            return {
                bodies: new Float32Array(bytes, 0, bodyBytes / 4),
                result: new Float32Array(bytes, bodyBytes, results.size / 4),
                info: new Uint32Array(bytes, bodyBytes + results.size),
            };
        },
        writeHistory(wordOffset, words) {
            device.queue.writeBuffer(history, wordOffset * 4, words);
        },
        valueCapture: capture && {
            capture(time) {
                submit((e) => capture.encode(e, 0, time));
            },
            async read() {
                const [packed] = await capture.read();
                return packed;
            },
        },
        dispose() {
            rollout?.dispose();
            for (const buffer of staging.values()) buffer.destroy();
            env.dispose();
            app.dispose();
        },
    };
}

registerGo1Tests("WebGPU", webgpu);
