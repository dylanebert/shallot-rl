import type { Iteration } from "../src/iteration";

// Capture actual encoding, including RNG, without a second dispatch inventory.
type Dispatch = { name: string; commands: ((pass: GPUComputePassEncoder) => void)[] };
export function captureUpdate(iteration: Iteration) {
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
    return dispatches;
}

export async function profileUpdate(device: GPUDevice, iteration: Iteration) {
    const dispatches = captureUpdate(iteration);
    const chunkSize = 76;
    const chunks = Math.ceil(dispatches.length / chunkSize);
    // Each chunk resolves before reusing queries. Read back only after the update.
    const stride = Math.ceil((chunkSize * 16) / 256) * 256;
    const query = device.createQuerySet({ type: "timestamp", count: chunkSize * 2 });
    const resolve = device.createBuffer({
        size: stride,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
        size: chunks * stride,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        for (let chunk = 0; chunk < chunks; chunk++) {
            const encoder = device.createCommandEncoder();
            const count = Math.min(chunkSize, dispatches.length - chunk * chunkSize);
            for (let local = 0; local < count; local++) {
                const pass = encoder.beginComputePass({
                    timestampWrites: {
                        querySet: query,
                        beginningOfPassWriteIndex: local * 2,
                        endOfPassWriteIndex: local * 2 + 1,
                    },
                });
                for (const command of dispatches[chunk * chunkSize + local].commands) command(pass);
                pass.end();
            }
            encoder.resolveQuerySet(query, 0, count * 2, resolve, 0);
            encoder.copyBufferToBuffer(resolve, 0, read, chunk * stride, count * 16);
            device.queue.submit([encoder.finish()]);
            void device.queue.onSubmittedWorkDone();
            await new Promise<void>((done) => setImmediate(done));
        }
        await read.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(read.getMappedRange());
        const groups = new Map<string, { dispatches: number; ns: bigint }>();
        let first = 0n,
            last = 0n;
        for (let i = 0; i < dispatches.length; i++) {
            const offset = (Math.floor(i / chunkSize) * stride) / 8 + (i % chunkSize) * 2;
            const start = ns[offset],
                end = ns[offset + 1];
            if (end < start) throw new Error(`Nonmonotonic timestamps at pass ${i}`);
            if (i === 0) first = start;
            last = end;
            const group = groups.get(dispatches[i].name) ?? { dispatches: 0, ns: 0n };
            group.dispatches++;
            group.ns += end - start;
            groups.set(dispatches[i].name, group);
        }
        read.unmap();
        const updateMs = Number(last - first) / 1e6;
        const rows = [...groups].map(([kernel, group]) => {
            const ms = Number(group.ns) / 1e6;
            const gemm = gemmWork(kernel, iteration);
            return {
                kernel,
                dispatches: group.dispatches,
                repeats: 1,
                ms,
                share: (100 * ms) / updateMs,
                ...(gemm
                    ? {
                          tflops: (gemm.flops * group.dispatches) / (ms * 1e9),
                          intensity: gemm.flops / gemm.bytes,
                      }
                    : {}),
            };
        });
        rows.sort((a, b) => b.ms - a.ms);
        for (const row of rows) console.log(JSON.stringify({ kernelProfile: row }));
        const sumMs = rows.reduce((sum, row) => sum + row.ms, 0);
        const error = Math.abs(sumMs / updateMs - 1);
        console.log(
            JSON.stringify({
                fullUpdateProfile: { updateMs, sumMs, error, dispatches: dispatches.length, rows },
                boundary:
                    "One in-order update; GPU pass start/end timestamps aggregated by name. Full interval includes queue gaps; kernel sums exclude inter-pass gaps, with no residual distributed. Zero means below/coincident with timestamp quantum, not free work. Readback excluded. Logical dense FMA=2; compulsory matrix traffic includes split-K matrix partials, not bias/optimizer epilogues or measured DRAM traffic.",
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
