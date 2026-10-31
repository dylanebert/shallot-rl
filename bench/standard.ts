import { createHash } from "node:crypto";
import os from "node:os";
import { shallot } from "@dylanebert/shallot/bun";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { plugin } from "bun";

plugin(shallot({ root: `${import.meta.dir}/..` }));
const { CartpoleBalance } = await import("../src/cartpole");
const { loadPolicy } = await import("../src/cpu-policy");
const { kernel } = await import("../src/evaluate");
const { PPO } = await import("../src/ppo");
const { createStandardCartpole } = await import("../src/standard");
const path = process.argv[2];
if (!path) throw new Error("Usage: bun bench/standard.ts checkpoint.bin [episodes=100] [seed=0]");
const episodes = Number(process.argv[3] ?? 100),
    seed = Number(process.argv[4] ?? 0);
if (
    !Number.isSafeInteger(episodes) ||
    episodes < 1 ||
    !Number.isSafeInteger(seed) ||
    seed < 0 ||
    seed > 0xffffffff
)
    throw new Error("Invalid episodes or seed");
const policy = await loadPolicy(path);
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
const device = await adapter.requestDevice();
device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
});
const ppo = new PPO(device, {
    ...policy.shape,
    trajectories: 128,
    minibatches: 1,
    epochs: 1,
    steps: 1,
});
device.queue.writeBuffer(ppo.memory, 0, policy.values);
const env = new CartpoleBalance(device, 1);
const storage = (size: number) =>
    device.createBuffer({
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
const obs = storage(20),
    noise = storage(4),
    output = storage(20),
    sum = storage(4),
    state = storage(16);
const copyState = kernel(device, [env.physics.resetStates, state], "if(i<4u){b1[i]=b0[i];}", 4);
const read = device.createBuffer({
    size: 20,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const inference = ppo.createInference(1, obs, noise, output);
const prepare = kernel(device, [env.results, obs], "if(i<5u){b1[i]=b0[i];}", 5);
const act = kernel(device, [output, env.actions], "b1[0]=b0[0];", 1);
const add = kernel(
    device,
    [env.results, sum],
    "b1[0]=bitcast<u32>(bitcast<f32>(b1[0])+bitcast<f32>(b0[10]));",
    1,
);
const scene = await createStandardCartpole();
const rows: { seed: number; port: number; standard: number; difference: number }[] = [];
console.log(
    JSON.stringify({
        host: os.hostname(),
        cpu: os.cpus()[0]?.model,
        os: `${os.type()} ${os.release()}`,
        bun: Bun.version,
        adapter: {
            vendor: adapter.info.vendor,
            architecture: adapter.info.architecture,
            device: adapter.info.device,
            description: adapter.info.description,
        },
        versions: Object.fromEntries(
            await Promise.all(
                ["@dylanebert/shallot", "@dylanebert/shallot-gpu-physics", "typegpu", "webgpu"].map(
                    async (name) => [
                        name,
                        (
                            await Bun.file(
                                `${import.meta.dir}/../node_modules/${name}/package.json`,
                            ).json()
                        ).version,
                    ],
                ),
            ),
        ),
        checkpoint: path,
        sha256: createHash("sha256")
            .update(await Bun.file(path).bytes())
            .digest("hex"),
        boundary:
            "600 deterministic closed-loop steps, mean reward per step; identical GPU reset states; 60 Hz/four substeps, no joint damping, Shallot slider limits (not MuJoCo)",
    }),
);
try {
    for (let episode = 0; episode < episodes; episode++) {
        const s = (seed + episode) >>> 0;
        env.reset(s);
        const e = device.createCommandEncoder();
        copyState(e);
        e.copyBufferToBuffer(state, 0, read, 0, 16);
        e.clearBuffer(sum);
        for (let step = 0; step < 600; step++) {
            prepare(e);
            inference.encode(e);
            act(e);
            env.encode(e);
            add(e);
        }
        e.copyBufferToBuffer(sum, 0, read, 16, 4);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(read.getMappedRange()).slice();
        read.unmap();
        scene.reset([values[0], values[1], values[2], values[3]]);
        let total = 0;
        for (let step = 0; step < 600; step++)
            total += scene.step(policy.action(scene.observation()));
        const port = values[4] / 600,
            standard = total / 600;
        const row = { seed: s, port, standard, difference: standard - port };
        rows.push(row);
        console.log(JSON.stringify(row));
    }
    const stats = (xs: number[]) => {
        const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
        return {
            mean,
            std: Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length),
            min: Math.min(...xs),
            max: Math.max(...xs),
        };
    };
    const port = stats(rows.map((r) => r.port)),
        standard = stats(rows.map((r) => r.standard));
    const relativeDifference = Math.abs(standard.mean - port.mean) / Math.abs(port.mean);
    console.log(
        JSON.stringify({
            episodes,
            port,
            standard,
            differences: stats(rows.map((r) => r.difference)),
            relativeDifference,
            pass: relativeDifference <= 0.05,
        }),
    );
    if (!Number.isFinite(relativeDifference) || relativeDifference > 0.05) process.exitCode = 1;
} finally {
    scene.app.dispose();
    env.dispose();
    ppo.dispose();
    for (const b of [obs, noise, output, sum, state, read]) b.destroy();
    device.destroy();
}
