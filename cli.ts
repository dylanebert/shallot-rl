import { closeSync, mkdirSync, openSync, readSync, statSync, writeSync } from "node:fs";
import { resolve } from "node:path";
import { shallot } from "@dylanebert/shallot/bun";
import { plugin } from "bun";

plugin(shallot({ root: import.meta.dir }));
const [command, target, ...args] = process.argv.slice(2);
function flag(name: string, fallback: string): string {
    const at = args.indexOf(`--${name}`);
    if (at < 0) return fallback;
    if (!args[at + 1] || args[at + 1].startsWith("--")) throw new Error(`Missing --${name} value`);
    return args[at + 1];
}
function integer(name: string, fallback: number): number {
    const value = Number(flag(name, String(fallback)));
    if (!Number.isSafeInteger(value) || value < (name === "seed" || name === "port" ? 0 : 1))
        throw new Error(`Invalid --${name}`);
    return value;
}
if (
    command === "standard" &&
    (target === "cartpole" ||
        target === "humanoid" ||
        target === "go1" ||
        target === "op3" ||
        target === "ant" ||
        target === "berkeley-humanoid")
) {
    const { loadPolicy } = await import("./src/cpu-policy");
    const { runStandard } = await import("./src/standard");
    const { runStandardHumanoid } = await import("./src/standard-humanoid");
    const {
        ANT_RECORD_SHAPE,
        BERKELEY_RECORD_SHAPE,
        GO1_RECORD_SHAPE,
        GO1_RESULT_WORDS,
        OP3_RECORD_SHAPE,
        headerBytes,
    } = await import("./src/record");
    const { runStandardGo1 } = await import("./src/standard-go1");
    const { runStandardBerkeley } = await import("./src/standard-berkeley");
    const { BERKELEY_RESULT } = await import("./src/berkeley-task");
    const { runStandardAnt } = await import("./src/standard-ant");
    const { ANT_RESULT_LAYOUT } = await import("./src/ant-task");
    const { runStandardOp3 } = await import("./src/standard-op3");
    const { OP3_RESULT } = await import("./src/op3-task");
    const { BODY_LAYOUT } = await import("@dylanebert/shallot-gpu-physics");
    const policy = await loadPolicy(flag("checkpoint", ""));
    const scale = target === "ant" || target === "op3" ? policy.scale : undefined;
    const episodes = integer("episodes", 1),
        seed = integer("seed", 0);
    if (seed > 0xffffffff) throw new Error("Seed must fit u32");
    const shape: [number, number, number] | undefined =
        target === "berkeley-humanoid"
            ? [...BERKELEY_RECORD_SHAPE]
            : target === "ant"
              ? [...ANT_RECORD_SHAPE]
              : target === "op3"
                ? [...OP3_RECORD_SHAPE]
                : target === "go1"
                  ? [...GO1_RECORD_SHAPE]
                  : target === "humanoid"
                    ? [67, 21, 14]
                    : undefined;
    if (
        (target === "go1" ||
            target === "op3" ||
            target === "ant" ||
            target === "berkeley-humanoid") &&
        (policy.shape.observations !== shape?.[0] || policy.shape.actions !== shape[1])
    )
        throw new Error(`Checkpoint dimensions do not match ${target}`);
    const file = flag("record", "standard.slrl");
    const fd = openSync(file, "wx");
    const header = {
        format: shape ? ("shallot-task-1" as const) : ("shallot-cartpole-1" as const),
        ...(shape ? { shape } : {}),
        ...(target === "go1" ||
        target === "op3" ||
        target === "ant" ||
        target === "berkeley-humanoid"
            ? { stepsPerFrame: 1 }
            : {}),
        worlds: 1,
        hz: 60,
        policy: "deterministic",
        ...(scale !== undefined && scale !== 1 ? { scale } : {}),
        seed,
        bodyStride: BODY_LAYOUT.stride,
        position: BODY_LAYOUT.position,
        rotation: BODY_LAYOUT.rotation,
        resultBytes:
            target === "berkeley-humanoid"
                ? BERKELEY_RESULT.stride * 4
                : target === "ant"
                  ? ANT_RESULT_LAYOUT.stride * 4
                  : target === "op3"
                    ? OP3_RESULT.stride * 4
                    : target === "go1"
                      ? GO1_RESULT_WORDS * 4
                      : target === "humanoid"
                        ? 556
                        : 60,
    };
    try {
        writeSync(fd, headerBytes({ ...header, complete: false }));
        const standard =
            target === "berkeley-humanoid"
                ? runStandardBerkeley
                : target === "ant"
                  ? runStandardAnt
                  : target === "op3"
                    ? runStandardOp3
                    : target === "go1"
                      ? runStandardGo1
                      : target === "humanoid"
                        ? runStandardHumanoid
                        : runStandard;
        const returns = await standard(policy, episodes, seed, (frame) => {
            writeSync(fd, frame);
        });
        writeSync(fd, headerBytes({ ...header, complete: true }), 0, 256, 0);
        console.log(
            JSON.stringify({
                backend: "standard",
                scale: target === "op3" ? scale : undefined,
                episodes,
                seed,
                returns,
                meanReturnPerStep: returns.reduce((a, b) => a + b, 0) / episodes,
                record: file,
            }),
        );
    } finally {
        closeSync(fd);
    }
} else if (command === "watch" && target) {
    const targetPath = resolve(target);
    const directory = statSync(targetPath).isDirectory() ? targetPath : undefined;
    const file = directory ? resolve(directory, "train.slrl") : targetPath;
    const { runFiles, replayCheckpoint } = await import("./src/training-page");
    const replays = new Map<string, string>();
    let replaying = false;
    const out = resolve(import.meta.dir, ".replay");
    mkdirSync(out, { recursive: true });
    const build = await Bun.build({
        entrypoints: [resolve(import.meta.dir, "web/main.ts")],
        outdir: out,
        target: "browser",
        plugins: [shallot({ root: import.meta.dir })],
    });
    if (!build.success) throw new AggregateError(build.logs, "Replay build failed");
    const server = Bun.serve({
        hostname: "127.0.0.1",
        port: integer("port", 3000),
        async fetch(request) {
            const url = new URL(request.url);
            if (url.pathname === "/run")
                return Response.json(directory ? runFiles(directory) : null, {
                    headers: { "Cache-Control": "no-store" },
                });
            if (url.pathname === "/replay" && request.method === "POST" && directory) {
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
            if (url.pathname === "/record") {
                const id = url.searchParams.get("replay");
                const recordFile = id ? replays.get(id) : file;
                if (!recordFile) return new Response("Unknown replay", { status: 404 });
                const offset = Number(url.searchParams.get("offset") ?? 0);
                if (!Number.isSafeInteger(offset) || offset < 0)
                    return new Response("Invalid offset", { status: 400 });
                const length = Number(url.searchParams.get("length") ?? 4 * 1024 * 1024);
                if (!Number.isSafeInteger(length) || length < 1 || length > 4 * 1024 * 1024)
                    return new Response("Invalid length", { status: 400 });
                const fd = openSync(recordFile, "r");
                try {
                    const size = Math.min(length, Math.max(0, statSync(recordFile).size - offset));
                    const bytes = new Uint8Array(size);
                    const count = readSync(fd, bytes, 0, size, offset);
                    const header = new Uint8Array(256);
                    readSync(fd, header, 0, 256, 0);
                    const complete =
                        JSON.parse(new TextDecoder().decode(header)).complete !== false;
                    return new Response(bytes.subarray(0, count), {
                        headers: {
                            "Cache-Control": "no-store",
                            "X-Record-Complete": String(complete),
                            "X-Record-Bytes": String(statSync(recordFile).size),
                        },
                    });
                } finally {
                    closeSync(fd);
                }
            }
            if (url.pathname === "/")
                return new Response(Bun.file(resolve(import.meta.dir, "web/index.html")));
            if (url.pathname === "/style.css")
                return new Response(Bun.file(resolve(import.meta.dir, "web/style.css")));
            if (url.pathname.startsWith("/fonts/") && !url.pathname.includes(".."))
                return new Response(Bun.file(resolve(import.meta.dir, `web${url.pathname}`)));
            if (url.pathname === "/main.js") return new Response(Bun.file(resolve(out, "main.js")));
            return new Response("Not found", { status: 404 });
        },
    });
    console.log(`Replay ${file}: ${server.url}`);
} else {
    const help = command === "--help" || command === "-h" || command === "help";
    (help ? console.log : console.error)(
        "Train in shallot-rl-cuda: bun run train <cartpole|humanoid|go1|op3|ant|berkeley-humanoid> [--seed 0] [--out directory] [--threshold reward-per-step] [--iterations count] [--checkpoint-every environment-steps] [--snapshot-every environment-steps] [--scale factor (ant or op3)]\nbun run cli standard <cartpole|humanoid|go1|op3|ant|berkeley-humanoid> --checkpoint <checkpoint.bin> [--episodes 1] [--seed 0] [--record standard.slrl]\nbun run cli watch <record-or-run-directory> [--port 3000]",
    );
    if (!help) process.exitCode = 1;
}
