import { expect } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { CartpoleBatch } from "@dylanebert/shallot-gpu-physics";
import { CartpoleBalance } from "../src/cartpole";
import { type CreateCartpoleBackend, registerCartpoleTests } from "./cartpole-backend";

async function snapshot(device: GPUDevice, buffer: GPUBuffer): Promise<ArrayBuffer> {
    const staging = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, 0, staging, 0, staging.size);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return staging.getMappedRange().slice(0);
    } finally {
        staging.unmap();
        staging.destroy();
    }
}

const webgpu: CreateCartpoleBackend = async (worlds, options) => {
    let env!: CartpoleBalance;
    let reference: CartpoleBatch | undefined;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "RL test",
                gpu: {},
                initialize(world) {
                    env = new CartpoleBalance(world.gpu.device, worlds);
                    if (options?.forceReference) reference = new CartpoleBatch(env.device, worlds);
                },
            },
        ],
    });
    const { device, physics } = env;
    device.pushErrorScope("validation");
    const readResults = async () => new Uint32Array(await snapshot(device, env.results));
    const setActions = (actions: Float32Array) => device.queue.writeBuffer(env.actions, 0, actions);
    let captured: GPUBuffer | undefined;
    return {
        reset(seed) {
            env.reset(seed);
        },
        setActions,
        step() {
            env.step();
        },
        async stepWithTransition() {
            const terminal = (captured ??= device.createBuffer({
                size: physics.bodies.size,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            }));
            const reset = physics.encodeReset;
            physics.encodeReset = (encoder) => {
                encoder.copyBufferToBuffer(physics.bodies, 0, terminal, 0, terminal.size);
                reset.call(physics, encoder);
            };
            try {
                env.step();
            } finally {
                physics.encodeReset = reset;
            }
            const [results, bodies] = await Promise.all([
                readResults(),
                snapshot(device, terminal),
            ]);
            return { results, terminalBodies: new Float32Array(bodies) };
        },
        results: readResults,
        bodies: () => physics.values(),
        async compareForceStep(actions, forces) {
            if (!reference) throw new Error("Force reference was not requested");
            physics.reset();
            setActions(actions);
            device.queue.writeBuffer(reference.forces, 0, forces);
            env.step();
            reference.step();
            return {
                taskBodies: await physics.values(),
                referenceBodies: await reference.values(),
            };
        },
        evaluateBodies(bodies) {
            device.queue.writeBuffer(physics.bodies, 0, bodies);
            const encode = physics.encode;
            physics.encode = () => {};
            try {
                env.step();
            } finally {
                physics.encode = encode;
            }
        },
        stepWithBodyOverride(word, value) {
            const poison = device.createBuffer({
                size: Float32Array.BYTES_PER_ELEMENT,
                usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
            const encode = physics.encode;
            physics.encode = (encoder, timestamps) => {
                encode.call(physics, encoder, timestamps);
                encoder.copyBufferToBuffer(
                    poison,
                    0,
                    physics.bodies,
                    word * poison.size,
                    poison.size,
                );
            };
            try {
                device.queue.writeBuffer(poison, 0, new Float32Array([value]));
                env.step();
            } finally {
                physics.encode = encode;
                poison.destroy();
            }
        },
        async dispose() {
            try {
                expect(await device.popErrorScope()).toBeNull();
            } finally {
                captured?.destroy();
                reference?.dispose();
                env.dispose();
                app.dispose();
            }
        },
    };
};

registerCartpoleTests("webgpu", webgpu);
