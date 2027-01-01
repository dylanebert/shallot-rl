import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeInitialCheckpoint } from "../src/initial-checkpoint";
import { HEADER_BYTES, headerBytes } from "../src/record";
import { standardCommand } from "../src/standard-command";
import { watchCommand } from "../src/watch";
import { recordFixture, taskHeader } from "./record-fixture";

let dir: string;
let run: string;
let server: Awaited<ReturnType<typeof watchCommand>>["server"];
const header = { ...taskHeader("cartpole", 2), complete: false };
const record = () => join(run, "train.slrl");
const shape = (observations: number) => ({
    observations,
    actions: 1,
    policy: [4],
    value: [4],
    trajectories: 1,
    minibatches: 1,
    epochs: 1,
    steps: 1,
});
const get = (path: string) => fetch(new URL(path, server.url));
const replay = (body: unknown) =>
    fetch(new URL("/replay", server.url), { method: "POST", body: JSON.stringify(body) });

beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "watch-"));
    run = join(dir, "a run");
    mkdirSync(run);
    writeFileSync(record(), Buffer.concat(recordFixture(header, 5)));
    for (const steps of [983040, 20, 5])
        await writeInitialCheckpoint(join(run, `checkpoint-${steps}`), {
            shape: shape(steps === 5 ? 9 : 5),
            seed: 3,
        });
    ({ server } = await watchCommand(run, ["--port", "0"]));
}, 20_000);
afterAll(() => {
    server?.stop(true);
    rmSync(dir, { recursive: true, force: true });
});

test("a run is listed as it stands, its checkpoints in step order", async () => {
    const listed = async () => (await get("/run")).json();
    expect(await listed()).toEqual({
        name: "a run",
        complete: false,
        metrics: "",
        evaluations: "",
        checkpoints: ["checkpoint-5.bin", "checkpoint-20.bin", "checkpoint-983040.bin"],
    });
    writeFileSync(join(run, "metrics.jsonl"), '{"steps":1}\n{"st');
    writeFileSync(join(run, "evaluations.jsonl"), '{"steps":0}\n');
    expect(await listed()).toMatchObject({
        metrics: '{"steps":1}\n{"st',
        evaluations: '{"steps":0}\n',
    });
});

test("a growing record is served by range, with its size and whether it is complete", async () => {
    const all = readFileSync(record());
    for (const [query, from, to] of [
        ["", 0, all.length],
        ["?offset=0&length=256", 0, 256],
        ["?offset=300&length=77", 300, 377],
        [`?offset=${all.length - 9}&length=99`, all.length - 9, all.length],
        [`?offset=${all.length + 5}`, 0, 0],
    ] as const) {
        const response = await get(`/record${query}`);
        expect(Buffer.from(await response.arrayBuffer()).equals(all.subarray(from, to))).toBe(true);
        expect(response.headers.get("X-Record-Bytes")).toBe(String(all.length));
        expect(response.headers.get("X-Record-Complete")).toBe("false");
        expect(response.headers.get("Cache-Control")).toBe("no-store");
    }
    for (const query of ["offset=-1", "offset=x", "offset=0.5", "length=0", "length=4194305"])
        expect((await get(`/record?${query}`)).status).toBe(400);
    expect((await get("/record?replay=missing")).status).toBe(404);
    const more = Buffer.concat([all, all.subarray(HEADER_BYTES)]);
    more.set(headerBytes({ ...header, complete: true }));
    writeFileSync(record(), more);
    const response = await get("/record?length=1");
    expect(response.headers.get("X-Record-Bytes")).toBe(String(more.length));
    expect(response.headers.get("X-Record-Complete")).toBe("true");
});

test("a checkpoint's replay is the standard command's record, one at a time", async () => {
    const asked = replay({ checkpoint: "checkpoint-20.bin", seed: 17 });
    // The server marks itself busy on the first request it reads; the other is refused.
    const second = replay({ checkpoint: "checkpoint-20.bin", seed: 17 });
    const answers = await Promise.all([asked, second]);
    expect(answers.map(({ status }) => status).toSorted()).toEqual([200, 409]);
    const { id } = await answers.find(({ status }) => status === 200)!.json();
    const replayed = Buffer.from(await (await get(`/record?replay=${id}`)).arrayBuffer());
    const file = join(dir, "standard.slrl");
    await standardCommand("cartpole", [
        "--checkpoint",
        join(run, "checkpoint-20.bin"),
        "--seed",
        "17",
        "--record",
        file,
    ]);
    expect(replayed.equals(readFileSync(file))).toBe(true);
    for (const [body, message] of [
        [{ checkpoint: "../checkpoint-20.bin" }, "Unknown checkpoint"],
        [{ checkpoint: "checkpoint-21.bin" }, "Unknown checkpoint"],
        [{ checkpoint: "checkpoint-20.bin", seed: -1 }, "Invalid seed"],
        [{ checkpoint: "checkpoint-20.bin", seed: 2 ** 32 }, "Invalid seed"],
        [{ checkpoint: "checkpoint-5.bin" }, "Checkpoint dimensions match no task"],
    ] as const) {
        const refused = await replay(body);
        expect(refused.status).toBe(400);
        expect(await refused.text()).toBe(`Error: ${message}`);
    }
}, 20_000);

test("the page's own files are served and nothing else", async () => {
    for (const [path, type] of [
        ["/", "text/html"],
        ["/style.css", "text/css"],
        ["/main.js", "text/javascript"],
        ["/fonts/mono/JetBrainsMono-Regular.woff2", "font/woff2"],
    ]) {
        const response = await get(path);
        expect(response.status).toBe(200);
        expect(response.headers.get("Content-Type")).toStartWith(type);
        await response.body?.cancel();
    }
    for (const path of ["/cli.ts", "/fonts/..%2f..%2fcli.ts", "/replay"])
        expect((await get(path)).status).toBe(404);
});

test("a record alone has no run and no replays", async () => {
    const { server: alone, file } = await watchCommand(record(), ["--port", "0"]);
    try {
        expect(file).toBe(record());
        expect(await (await fetch(new URL("/run", alone.url))).json()).toBeNull();
        const response = await fetch(new URL("/replay", alone.url), { method: "POST" });
        expect(response.status).toBe(404);
    } finally {
        alone.stop(true);
    }
    await expect(watchCommand(record(), ["--port", "-1"])).rejects.toThrow("Invalid --port");
}, 20_000);
