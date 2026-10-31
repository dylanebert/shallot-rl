import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { gemmCases, gemmFixture } from "./gemm-cases";
import { hostLoad } from "./load";

const diagnostic = process.argv.includes("--diagnostic");
const load = () => {
    const sample = hostLoad();
    console.log(JSON.stringify({ load: sample }));
    if (sample.competingCpu > 100) throw new Error("Load gate refused narrow run");
};
if (!diagnostic) load();
const monitor = diagnostic ? undefined : setInterval(load, 60000);
monitor?.unref();
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real GPU required");
const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
device.addEventListener("uncapturederror", (event) => {
    throw new Error(event.error.message);
});
console.log(
    JSON.stringify({
        adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture },
        bun: Bun.version,
        diagnostic,
        boundary:
            "GPU interval over 16 repeated operation sequences; includes split-K finish and bias reduction for weights; excludes parity readback and host encoding",
    }),
);
const query = device.createQuerySet({ type: "timestamp", count: 2 });
const resolve = device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
});
const read = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
for (const shape of gemmCases) {
    const base = gemmFixture(device, shape, false),
        fused = gemmFixture(device, shape, true);
    for (const [name, fixture] of [
        ["base", base],
        ["fused", fused],
    ] as const) {
        const parity = await fixture.parity();
        if (!(parity.relative <= 1e-4 && parity.biasError <= 1e-4))
            throw new Error(`${shape.name}/${name} parity ${JSON.stringify(parity)}`);
    }
    async function time(fixture: typeof base) {
        const encoder = device.createCommandEncoder();
        let count = 0;
        fixture.encode(
            new Proxy(encoder, {
                get(target, key) {
                    if (key === "beginComputePass")
                        return () => {
                            count++;
                            return target.beginComputePass();
                        };
                    const value = Reflect.get(target, key);
                    return typeof value === "function" ? value.bind(target) : value;
                },
            }),
        );
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        const e = device.createCommandEncoder();
        let index = 0;
        const wrapped = new Proxy(e, {
            get(target, key) {
                if (key === "beginComputePass")
                    return () => {
                        const first = index === 0,
                            last = ++index === count * 16;
                        return target.beginComputePass({
                            timestampWrites:
                                first || last
                                    ? {
                                          querySet: query,
                                          ...(first ? { beginningOfPassWriteIndex: 0 } : {}),
                                          ...(last ? { endOfPassWriteIndex: 1 } : {}),
                                      }
                                    : undefined,
                        });
                    };
                const value = Reflect.get(target, key);
                return typeof value === "function" ? value.bind(target) : value;
            },
        });
        for (let repeat = 0; repeat < 16; repeat++) fixture.encode(wrapped);
        e.resolveQuerySet(query, 0, 2, resolve, 0);
        e.copyBufferToBuffer(resolve, 0, read, 0, 16);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(read.getMappedRange());
        const ms = Number(ns[1] - ns[0]) / 1e6 / 16;
        read.unmap();
        return ms;
    }
    for (let pair = 0; pair < 3; pair++) {
        const order =
            pair % 2 === 0
                ? ([
                      ["base", base],
                      ["fused", fused],
                  ] as const)
                : ([
                      ["fused", fused],
                      ["base", base],
                  ] as const);
        for (const [variant, fixture] of order) {
            const ms = await time(fixture);
            console.log(
                JSON.stringify({
                    shape: shape.name,
                    variant,
                    pair,
                    ms,
                    tflops: (2 * shape.m * shape.n * shape.k) / ms / 1e9,
                }),
            );
        }
    }
    base.destroy();
    fused.destroy();
}
if (!diagnostic) load();
clearInterval(monitor);
read.destroy();
resolve.destroy();
query.destroy();
device.destroy();
