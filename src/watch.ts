import { closeSync, mkdirSync, openSync, readSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";
import { commandFlags } from "./flags";
import { HEADER_BYTES } from "./record";
import { replayCheckpoint, runFiles } from "./training-page";

const root = resolve(import.meta.dir, "..");
const chunk = 4 * 1024 * 1024;

/** A byte range of a record that may still be growing, with its size and whether it is complete. */
function recordRange(file: string, query: URLSearchParams) {
    const offset = Number(query.get("offset") ?? 0);
    if (!Number.isSafeInteger(offset) || offset < 0)
        return new Response("Invalid offset", { status: 400 });
    const length = Number(query.get("length") ?? chunk);
    if (!Number.isSafeInteger(length) || length < 1 || length > chunk)
        return new Response("Invalid length", { status: 400 });
    const fd = openSync(file, "r");
    try {
        const size = Math.min(length, Math.max(0, statSync(file).size - offset));
        const bytes = new Uint8Array(size);
        const count = readSync(fd, bytes, 0, size, offset);
        const header = new Uint8Array(HEADER_BYTES);
        readSync(fd, header, 0, HEADER_BYTES, 0);
        const complete = JSON.parse(new TextDecoder().decode(header)).complete !== false;
        return new Response(bytes.subarray(0, count), {
            headers: {
                "Cache-Control": "no-store",
                "X-Record-Complete": String(complete),
                "X-Record-Bytes": String(statSync(file).size),
            },
        });
    } finally {
        closeSync(fd);
    }
}

/** Serve the page of a record, or of a training run's directory. */
export async function watchCommand(target: string, args: string[]) {
    const port = commandFlags(args).integer("port", 3000, 0);
    const path = resolve(target);
    const directory = statSync(path).isDirectory() ? path : undefined;
    const file = directory ? resolve(directory, "train.slrl") : path;
    const replays = new Map<string, string>();
    let replaying = false;
    const out = resolve(root, ".replay");
    mkdirSync(out, { recursive: true });
    const build = await Bun.build({
        entrypoints: [resolve(root, "web/main.ts")],
        outdir: out,
        target: "browser",
        plugins: [shallot({ root })],
    });
    if (!build.success) throw new AggregateError(build.logs, "Replay build failed");
    const server = Bun.serve({
        hostname: "127.0.0.1",
        port,
        async fetch(request) {
            const { pathname, searchParams } = new URL(request.url);
            if (pathname === "/run")
                return Response.json(directory ? runFiles(directory) : null, {
                    headers: { "Cache-Control": "no-store" },
                });
            if (pathname === "/replay" && request.method === "POST" && directory) {
                if (replaying) return new Response("Replay in progress", { status: 409 });
                replaying = true;
                try {
                    const { checkpoint, seed = 0 } = await request.json();
                    const id = crypto.randomUUID();
                    const output = resolve(out, `${id}.slrl`);
                    await replayCheckpoint(directory, checkpoint, seed, output);
                    replays.set(id, output);
                    return Response.json({ id });
                } catch (error) {
                    return new Response(String(error), { status: 400 });
                } finally {
                    replaying = false;
                }
            }
            if (pathname === "/record") {
                const id = searchParams.get("replay");
                const record = id ? replays.get(id) : file;
                if (!record) return new Response("Unknown replay", { status: 404 });
                return recordRange(record, searchParams);
            }
            if (pathname === "/") return new Response(Bun.file(resolve(root, "web/index.html")));
            if (pathname === "/style.css")
                return new Response(Bun.file(resolve(root, "web/style.css")));
            if (pathname.startsWith("/fonts/") && !pathname.includes(".."))
                return new Response(Bun.file(resolve(root, `web${pathname}`)));
            if (pathname === "/main.js") return new Response(Bun.file(resolve(out, "main.js")));
            return new Response("Not found", { status: 404 });
        },
    });
    return { file, server };
}
