import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { HumanoidWalk } from "../src/humanoid";
import { type HumanoidBackend, registerHumanoidTests } from "./humanoid-backend";

async function read(device: GPUDevice, buffer: GPUBuffer) {
    const staging = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
        device.queue.submit([e.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return staging.getMappedRange().slice(0);
    } finally {
        staging.unmap();
        staging.destroy();
    }
}
async function create(worlds: number): Promise<HumanoidBackend> {
    let env!: HumanoidWalk;
    const app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "humanoid",
                gpu: {},
                initialize(world) {
                    env = new HumanoidWalk(world.gpu.device, worlds);
                },
            },
        ],
    });
    const { device } = env;
    const bodies = device.createBuffer({
        size: env.physics.bodies.size,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const readResults = async () => new Uint32Array(await read(device, env.results));
    return {
        adapter: device.adapterInfo,
        readBodies: async () => new Float32Array(await read(device, env.physics.bodies)),
        readResults,
        reset(seed) {
            env.reset(seed);
        },
        async step(actions) {
            device.queue.writeBuffer(env.actions, 0, actions);
            const e = device.createCommandEncoder();
            env.encode(e, (e) =>
                e.copyBufferToBuffer(env.physics.bodies, 0, bodies, 0, bodies.size),
            );
            device.queue.submit([e.finish()]);
            return {
                bodies: new Float32Array(await read(device, bodies)),
                results: await readResults(),
            };
        },
        async transition(rows) {
            device.queue.writeBuffer(env.physics.bodies, 0, rows);
            const e = device.createCommandEncoder();
            env.encodeTransition(e);
            device.queue.submit([e.finish()]);
            return readResults();
        },
        async dispose() {
            bodies.destroy();
            env.dispose();
            await app.dispose();
        },
    };
}

registerHumanoidTests("WebGPU humanoid", create);
