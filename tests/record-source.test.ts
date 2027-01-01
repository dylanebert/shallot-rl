import { expect, spyOn, test } from "bun:test";
import { frameBytes, HEADER_BYTES, headerBytes } from "../src/record";
import { RecordSource } from "../web/record-source";
import { random } from "./random";
import { taskHeader } from "./record-fixture";

/** Serves a record as `watch` does, its frames' every byte telling the frame. Each answer waits for `release`. */
function served(worlds: number) {
    const header = { ...taskHeader("cartpole", worlds), complete: false };
    const size = frameBytes(header);
    const state = { frames: 0, complete: false, torn: 0 };
    const requests: { offset: number; length: number }[] = [];
    const waiting: (() => void)[] = [];
    const answer = (url: URL) => {
        const [offset, length] = ["offset", "length"].map((k) => Number(url.searchParams.get(k)));
        const total = HEADER_BYTES + state.frames * size + state.torn;
        requests.push({ offset, length });
        const bytes = new Uint8Array(Math.max(0, Math.min(length, total - offset)));
        for (let i = 0; i < bytes.length; i += size)
            bytes.fill(((offset + i - HEADER_BYTES) / size) % 251, i, i + size);
        if (offset === 0)
            bytes.set(
                headerBytes({ ...header, complete: state.complete }).subarray(0, bytes.length),
            );
        return new Response(bytes, {
            headers: {
                "X-Record-Complete": String(state.complete),
                "X-Record-Bytes": String(total),
            },
        });
    };
    const fetching = spyOn(globalThis, "fetch").mockImplementation(((url: string) => {
        const response = answer(new URL(url));
        return new Promise((resolve) => waiting.push(() => resolve(response)));
    }) as unknown as typeof fetch);
    return {
        header,
        size,
        state,
        requests,
        source: new RecordSource("http://record/?"),
        /** Lets one answer through, by its place among those waiting. */
        release: async (i = 0) => {
            waiting.splice(i, 1)[0]?.();
            for (let turn = 0; turn < 6; turn++) await Promise.resolve();
            await new Promise(setImmediate);
        },
        waiting,
        [Symbol.dispose]: () => void fetching.mockRestore(),
    };
}

test("a whole run is read in bounded chunks, seeks directly and stops asking once complete", async () => {
    using record = served(4);
    const { source, state, size, requests } = record;
    Object.assign(state, { frames: 43200, complete: true });
    const settle = async (pending: Promise<void>) => {
        await record.release();
        await pending;
    };
    await settle(source.refresh());
    expect(source.length).toBe(43200);
    await source.refresh();
    expect(requests).toEqual([{ offset: 0, length: HEADER_BYTES }]);
    const seeks = [0, 240, 480, 720, 43199];
    for (const index of seeks) await settle(source.load(index));
    expect(requests.slice(1).map(({ offset }) => offset)).toEqual(
        seeks.map((index) => HEADER_BYTES + Math.floor(index / 240) * 240 * size),
    );
    expect(Math.max(...requests.map(({ length }) => length))).toBe(240 * size);
    // At most three chunks are kept.
    expect(seeks.map((index) => source.frame(index) !== undefined)).toEqual([
        false,
        false,
        true,
        true,
        true,
    ]);
    await source.load(43199);
    await source.load(43200);
    await source.load(-1);
    expect(requests).toHaveLength(6);
});

test("in any order of growth and answers, a frame is the record's own or absent", async () => {
    const reached = { partial: 0, late: 0, torn: 0 };
    for (let seed = 0; seed < 60; seed++) {
        // Wide frames, so a chunk holds 12 and orders cross chunks.
        using record = served(50);
        const { source, state, size, waiting } = record;
        const draw = random(seed);
        state.frames = draw(4);
        const first = source.refresh();
        await record.release();
        await first;
        const check = () => {
            for (let i = 0; i < source.length; i++) {
                const bytes = source.frame(i);
                if (bytes) {
                    expect(bytes.length).toBe(size);
                    expect(bytes[0]).toBe(i % 251);
                    expect(bytes[size - 1]).toBe(i % 251);
                }
            }
        };
        for (let i = 0; i < 40; i++) {
            const action = draw(4);
            if (action === 0 && !state.complete) {
                state.frames += draw(9);
                state.torn = draw(3) === 0 ? 8 : 0;
                reached.torn += Number(state.torn > 0);
                if (draw(12) === 0) Object.assign(state, { complete: true, torn: 0 });
            } else if (action === 1) void source.refresh();
            else if (action === 2 && source.length) void source.load(draw(source.length));
            else if (waiting.length) {
                reached.late += Number(waiting.length > 1);
                await record.release(draw(waiting.length));
            }
            check();
        }
        while (waiting.length) await record.release();
        // Whatever came before, the last frame is one load away.
        state.complete = true;
        const refresh = source.refresh();
        await record.release();
        await refresh;
        expect(source.length).toBe(state.frames);
        if (!state.frames) continue;
        reached.partial += Number(!source.frame(state.frames - 1));
        const load = source.load(state.frames - 1);
        await record.release();
        await load;
        expect(source.frame(state.frames - 1)?.[0]).toBe((state.frames - 1) % 251);
    }
    for (const count of Object.values(reached)) expect(count).toBeGreaterThan(10);
});

test("a refused request is an error and leaves the chunk to ask for again", async () => {
    using record = served(4);
    const { source, state } = record;
    Object.assign(state, { frames: 10, complete: true });
    const refresh = source.refresh();
    await record.release();
    await refresh;
    const refusal = new Response("", { status: 500 });
    spyOn(globalThis, "fetch").mockResolvedValueOnce(refusal).mockResolvedValueOnce(refusal);
    await expect(source.load(3)).rejects.toThrow("Record fetch: 500");
    await expect(new RecordSource("http://record/?").refresh()).rejects.toThrow(
        "Record fetch: 500",
    );
    const load = source.load(3);
    await record.release();
    await load;
    expect(source.frame(3)?.[0]).toBe(3);
});
