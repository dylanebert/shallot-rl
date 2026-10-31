export async function gpuTime(
    device: GPUDevice,
    encode: (encoder: GPUCommandEncoder) => void,
    repeats = 16,
) {
    const query = device.createQuerySet({ type: "timestamp", count: 2 });
    const resolve = device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        let count = 0;
        const warm = device.createCommandEncoder();
        encode(
            new Proxy(warm, {
                get(target, key) {
                    if (key === "beginComputePass")
                        return () => {
                            count++;
                            return target.beginComputePass();
                        };
                    const v = Reflect.get(target, key);
                    return typeof v === "function" ? v.bind(target) : v;
                },
            }),
        );
        device.queue.submit([warm.finish()]);
        await device.queue.onSubmittedWorkDone();
        const encoder = device.createCommandEncoder();
        let index = 0;
        const wrapped = new Proxy(encoder, {
            get(target, key) {
                if (key === "beginComputePass")
                    return () => {
                        const first = index === 0,
                            last = ++index === count * repeats;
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
                const v = Reflect.get(target, key);
                return typeof v === "function" ? v.bind(target) : v;
            },
        });
        for (let i = 0; i < repeats; i++) encode(wrapped);
        encoder.resolveQuerySet(query, 0, 2, resolve, 0);
        encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(read.getMappedRange());
        const ms = Number(ns[1] - ns[0]) / 1e6 / repeats;
        read.unmap();
        return ms;
    } finally {
        query.destroy();
        resolve.destroy();
        read.destroy();
    }
}
