import { expect, spyOn, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { profileUpdate } from "../bench/update-profile";
import type { Iteration } from "../src/iteration";

// A deterministic queue clock checks query reuse, chunk indexing and the gate.
function fixture(gap: bigint) {
    let clock = 0n;
    const resolves: number[] = [];
    let submits = 0;
    type Query = { values: BigUint64Array; destroy: () => void };
    type Buffer = {
        data: Uint8Array;
        mapAsync: () => Promise<void>;
        getMappedRange: () => ArrayBuffer;
        unmap: () => void;
        destroy: () => void;
    };
    const device = {
        createQuerySet({ count }: { count: number }): Query {
            return { values: new BigUint64Array(count), destroy() {} };
        },
        createBuffer({ size }: { size: number }): Buffer {
            const data = new Uint8Array(size);
            return {
                data,
                async mapAsync() {
                    expect(submits).toBe(3);
                },
                getMappedRange() {
                    return data.buffer;
                },
                unmap() {},
                destroy() {},
            };
        },
        createCommandEncoder() {
            const actions: (() => void)[] = [];
            return {
                beginComputePass(options: GPUComputePassDescriptor) {
                    const writes = options.timestampWrites!;
                    const query = writes.querySet as unknown as Query;
                    actions.push(() => {
                        query.values[writes.beginningOfPassWriteIndex!] = clock;
                    });
                    return {
                        dispatchWorkgroups() {
                            actions.push(() => {
                                clock += 400000n;
                            });
                        },
                        end() {
                            actions.push(() => {
                                query.values[writes.endOfPassWriteIndex!] = clock;
                                clock += gap;
                            });
                        },
                    };
                },
                resolveQuerySet(
                    query: Query,
                    first: number,
                    count: number,
                    buffer: Buffer,
                    offset: number,
                ) {
                    resolves.push(count);
                    actions.push(() => {
                        buffer.data.set(
                            new Uint8Array(query.values.buffer, first * 8, count * 8),
                            offset,
                        );
                    });
                },
                copyBufferToBuffer(
                    source: Buffer,
                    start: number,
                    dest: Buffer,
                    offset: number,
                    size: number,
                ) {
                    actions.push(() =>
                        dest.data.set(source.data.subarray(start, start + size), offset),
                    );
                },
                finish() {
                    return actions;
                },
            };
        },
        queue: {
            submit(buffers: (() => void)[][]) {
                submits++;
                for (const actions of buffers) for (const action of actions) action();
            },
            async onSubmittedWorkDone() {},
        },
    } as unknown as GPUDevice;
    const iteration = {
        encodeUpdate(
            encoder: GPUCommandEncoder,
            _first: number,
            _count: number,
            observe: (name: string) => void,
        ) {
            for (let i = 0; i < 200; i++) {
                observe(i % 2 ? "B" : "A");
                const pass = encoder.beginComputePass();
                pass.dispatchWorkgroups(1);
                pass.end();
            }
        },
    } as unknown as Iteration;
    return { device, iteration, resolves };
}

test("profile aggregates in-order timestamps across reused query chunks", async () => {
    await setupGlobals();
    const f = fixture(1000n),
        log = spyOn(console, "log").mockImplementation(() => {});
    try {
        await profileUpdate(f.device, f.iteration);
        const result = log.mock.calls
            .map(([line]) => JSON.parse(line))
            .find((row) => row.fullUpdateProfile).fullUpdateProfile;
        expect(f.resolves).toEqual([152, 152, 96]);
        expect(result.dispatches).toBe(200);
        expect(result.updateMs).toBe(80.199);
        expect(result.sumMs).toBe(80);
        expect(
            result.rows.map((r: { ms: number; dispatches: number }) => [r.ms, r.dispatches]),
        ).toEqual([
            [40, 100],
            [40, 100],
        ]);
    } finally {
        log.mockRestore();
    }
});
test("profile still rejects an unassigned gap above five percent", async () => {
    await setupGlobals();
    const f = fixture(100000n),
        log = spyOn(console, "log").mockImplementation(() => {});
    try {
        await expect(profileUpdate(f.device, f.iteration)).rejects.toThrow(
            "Kernel sum differs from update",
        );
    } finally {
        log.mockRestore();
    }
});
