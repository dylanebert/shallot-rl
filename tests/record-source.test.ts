import { expect, test } from "bun:test";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import { frameBytes, HEADER_BYTES, headerBytes, type RecordHeader } from "../src/record";
import { RecordSource } from "../web/record-source";

test("completed whole-run records fetch bounded chunks, seek directly and stop metadata polling", async () => {
    const header: RecordHeader = {
        format: "shallot-cartpole-1",
        complete: true,
        worlds: 4,
        hz: 60,
        policy: "training",
        seed: 0,
        bodyStride: BODY_LAYOUT.stride,
        position: BODY_LAYOUT.position,
        rotation: BODY_LAYOUT.rotation,
        resultBytes: 60,
    };
    const size = frameBytes(header);
    const total = HEADER_BYTES + size * 43200;
    const requests: { offset: number; length: number }[] = [];
    const server = Bun.serve({
        port: 0,
        fetch(request) {
            const url = new URL(request.url);
            const offset = Number(url.searchParams.get("offset"));
            const length = Math.min(Number(url.searchParams.get("length")), total - offset);
            requests.push({ offset, length });
            const bytes = new Uint8Array(length);
            if (offset === 0) bytes.set(headerBytes(header));
            else bytes.fill(Math.floor((offset - HEADER_BYTES) / size) % 256);
            return new Response(bytes, {
                headers: { "X-Record-Complete": "true", "X-Record-Bytes": String(total) },
            });
        },
    });
    try {
        const record = new RecordSource(`${server.url}?`);
        await record.refresh();
        expect(record.length).toBe(43200);
        for (let i = 0; i < 10; i++) await record.refresh();
        expect(requests).toHaveLength(1);
        for (const index of [0, 240, 480, 720, 43199]) {
            await record.load(index);
            expect(record.frame(index)?.byteLength).toBe(size);
            expect(record.frame(index)?.[0]).toBe((Math.floor(index / 240) * 240) % 256);
        }
        expect(record.frame(0)).toBeUndefined(); // At most three chunks retained.
        expect(requests.at(-1)?.offset).toBe(HEADER_BYTES + 42960 * size);
        expect(requests.reduce((sum, r) => sum + r.length, 0)).toBeLessThan(5 * 1024 * 1024);
        await record.load(43199);
        expect(requests).toHaveLength(6);
    } finally {
        server.stop();
    }
});
