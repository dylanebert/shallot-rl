import type { Iteration } from "../src/iteration";

// Capture the actual encoded passes, including RNG, rather than maintaining a
// second dispatch inventory. Replay preserves pass boundaries and bind groups.
type Dispatch = { name: string; commands: ((pass: GPUComputePassEncoder) => void)[] };
export async function profileUpdate(device: GPUDevice, iteration: Iteration) {
    const dispatches: Dispatch[] = [];
    let name = "";
    const capture = {
        beginRenderPass() {
            throw new Error("Unexpected render pass in update");
        },
        beginComputePass() {
            if (!name) throw new Error("Unnamed update dispatch");
            const commands: Dispatch["commands"] = [];
            dispatches.push({ name, commands });
            return new Proxy(
                {},
                {
                    get:
                        (_, key) =>
                        (...args: unknown[]) => {
                            if (key !== "end")
                                commands.push((pass) => {
                                    const method = pass[key as keyof GPUComputePassEncoder] as (
                                        ...a: unknown[]
                                    ) => void;
                                    method.apply(pass, args);
                                });
                        },
                },
            );
        },
    } as unknown as GPUCommandEncoder;
    iteration.encodeUpdate(capture, 0, 512, (stage) => {
        name = stage;
        return undefined;
    });
    const query = device.createQuerySet({ type: "timestamp", count: 2 });
    const resolve = device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    async function time(passes: Dispatch[], repeats = 1) {
        let encoder = device.createCommandEncoder();
        async function submit() {
            device.queue.submit([encoder.finish()]);
            void device.queue.onSubmittedWorkDone();
            await new Promise<void>((resolve) => setImmediate(resolve));
            encoder = device.createCommandEncoder();
        }
        let encoded = 0;
        for (let r = 0; r < repeats; r++) {
            for (let i = 0; i < passes.length; i++) {
                const pass = encoder.beginComputePass({
                    timestampWrites:
                        (r === 0 && i === 0) || (r === repeats - 1 && i === passes.length - 1)
                            ? {
                                  querySet: query,
                                  ...(r === 0 && i === 0 ? { beginningOfPassWriteIndex: 0 } : {}),
                                  ...(r === repeats - 1 && i === passes.length - 1
                                      ? { endOfPassWriteIndex: 1 }
                                      : {}),
                              }
                            : undefined,
                });
                for (const command of passes[i].commands) command(pass);
                pass.end();
                if (++encoded % 76 === 0) {
                    await submit();
                }
            }
        }
        encoder.resolveQuerySet(query, 0, 2, resolve, 0);
        encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
        await submit();
        await read.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(read.getMappedRange());
        const ms = Number(ns[1] - ns[0]) / 1e6 / repeats;
        read.unmap();
        return ms;
    }
    try {
        // Whole-update timestamp interval: no query/readback between minibatches.
        const updateMs = await time(dispatches);
        const groups = Map.groupBy(dispatches, (d) => d.name);
        const rows = [];
        for (const [kernel, passes] of groups) {
            // Singleton kernels also need an interval well above Dawn's quantum.
            const repeats = passes.length === 1 ? 512 : 1;
            const ms = await time(passes, repeats);
            const gemm = gemmWork(kernel, iteration);
            const row = {
                kernel,
                dispatches: passes.length,
                repeats,
                ms,
                share: (100 * ms) / updateMs,
                ...(gemm
                    ? {
                          tflops: (gemm.flops * passes.length) / (ms * 1e9),
                          intensity: gemm.flops / gemm.bytes,
                      }
                    : {}),
            };
            rows.push(row);
            console.log(JSON.stringify({ kernelProfile: row }));
        }
        rows.sort((a, b) => b.ms - a.ms);
        const sumMs = rows.reduce((sum, row) => sum + row.ms, 0);
        const error = Math.abs(sumMs / updateMs - 1);
        console.log(
            JSON.stringify({
                fullUpdateProfile: { updateMs, sumMs, error, dispatches: dispatches.length, rows },
                boundary:
                    "GPU pass start to pass end; isolated kernel groups retain every original pass/bind group; singleton groups repeated 512x and divided. Reordered diagnostic replays are not training updates. Intensity is logical compulsory f32 matrix traffic, including split-K partial outputs; not measured DRAM traffic. FMA=2 FLOP; epilogues excluded.",
            }),
        );
        if (!Number.isFinite(error) || updateMs <= 0 || error > 0.05)
            throw new Error(`Kernel sum differs from update by ${100 * error}%`);
    } finally {
        query.destroy();
        resolve.destroy();
        read.destroy();
    }
}

function gemmWork(name: string, iteration: Iteration) {
    const match = /^(policy|value)\/(forward|backward)\/(\d+)(.*)$/.exec(name);
    if (!match) return;
    const network = match[1] === "policy" ? iteration.ppo.layout.p : iteration.ppo.layout.v;
    const layer = network.layers[Number(match[3])];
    let m: number,
        n: number,
        k: number,
        splits = 1;
    if (match[2] === "forward") {
        m = layer.samples;
        n = layer.width;
        k = layer.input;
    } else if (match[4] === "/weight/matmul") {
        m = layer.input;
        n = layer.width;
        k = iteration.ppo.layout.n;
        splits = Math.ceil(k / 512);
    } else if (match[4] === "/delta") {
        m = iteration.ppo.layout.n;
        n = layer.input;
        k = layer.width;
    } else return;
    return { flops: 2 * m * n * k, bytes: 4 * (m * k + k * n + m * n * splits) };
}
