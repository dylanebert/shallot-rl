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
    if (!Number.isSafeInteger(value) || value < (name === "seed" ? 0 : 1))
        throw new Error(`Invalid --${name}`);
    return value;
}
if (command === "train" && (target === "cartpole" || target === "humanoid" || target === "go1")) {
    if (args.includes("--backend") && args.includes("--learner"))
        throw new Error("--backend and --learner are exclusive");
    const backendModule = flag("backend", "");
    const createBackend = backendModule
        ? (await import(backendModule)).createTrainingBackend
        : undefined;
    if (args.includes("--backend") && typeof createBackend !== "function")
        throw new Error("Backend package must export createTrainingBackend");
    const seed = integer("seed", 0);
    if (seed > 0xffffffff) throw new Error("Seed must fit u32");
    const threshold = Number(flag("threshold", "NaN"));
    if (
        args.includes("--threshold") &&
        (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)
    )
        throw new Error("Threshold must be between zero and one");
    const { GO1_SCHEDULE, LEGACY_SCHEDULE } = await import("./src/training-schedule");
    const schedule = target === "go1" ? GO1_SCHEDULE : LEGACY_SCHEDULE;
    const iterations = integer("iterations", schedule.iterations);
    if (iterations > schedule.iterations)
        throw new Error(`Iterations must be at most ${schedule.iterations}`);
    const { train } = await import("./src/train");
    const { CARTPOLE } = await import("./src/task");
    const { HUMANOID } = await import("./src/humanoid");
    const task =
        target === "go1"
            ? (await import("./src/go1")).GO1
            : target === "humanoid"
              ? HUMANOID
              : CARTPOLE;
    await train(
        seed,
        flag("out", `${target}-${seed}-${Date.now()}`),
        Number.isNaN(threshold) ? undefined : threshold,
        task,
        iterations,
        flag("learner", "webgpu"),
        schedule,
        createBackend ? { taskName: target, create: createBackend } : undefined,
    );
} else if (
    command === "standard" &&
    (target === "cartpole" || target === "humanoid" || target === "go1")
) {
    const { loadPolicy } = await import("./src/cpu-policy");
    const { runStandard } = await import("./src/standard");
    const { runStandardHumanoid } = await import("./src/standard-humanoid");
    const { GO1_RECORD_SHAPE, GO1_RESULT_WORDS, headerBytes } = await import("./src/record");
    const { runStandardGo1 } = await import("./src/standard-go1");
    const { BODY_LAYOUT } = await import("@dylanebert/shallot-gpu-physics");
    const policy = await loadPolicy(flag("checkpoint", ""));
    const episodes = integer("episodes", 1),
        seed = integer("seed", 0);
    if (seed > 0xffffffff) throw new Error("Seed must fit u32");
    const shape: [number, number, number] | undefined =
        target === "go1" ? [...GO1_RECORD_SHAPE] : target === "humanoid" ? [67, 21, 14] : undefined;
    if (
        target === "go1" &&
        (policy.shape.observations !== shape?.[0] || policy.shape.actions !== shape[1])
    )
        throw new Error("Expected a Go1 checkpoint");
    const file = flag("record", "standard.slrl");
    const fd = openSync(file, "wx");
    const header = {
        format: shape ? ("shallot-task-1" as const) : ("shallot-cartpole-1" as const),
        ...(shape ? { shape } : {}),
        ...(target === "go1" ? { stepsPerFrame: 1 } : {}),
        worlds: 1,
        hz: 60,
        policy: "deterministic",
        seed,
        bodyStride: BODY_LAYOUT.stride,
        position: BODY_LAYOUT.position,
        rotation: BODY_LAYOUT.rotation,
        resultBytes: target === "go1" ? GO1_RESULT_WORDS * 4 : target === "humanoid" ? 556 : 60,
    };
    try {
        writeSync(fd, headerBytes({ ...header, complete: false }));
        const standard =
            target === "go1"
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
} else if (
    command === "run" &&
    (target === "cartpole" || target === "humanoid" || target === "go1")
) {
    const file = flag("record", target === "go1" ? "go1.slrl" : "cartpole.slrl");
    const worlds = integer("worlds", 2048);
    const selected = integer("record-worlds", Math.min(4, worlds));
    const interval = integer("readback-interval", 120);
    const steps = integer("steps", 3600);
    const seed = integer("seed", 0);
    const policyName = flag("policy", "random");
    if (target === "go1" && policyName !== "random")
        throw new Error("Go1 run supports --policy random");
    const { setupGlobals } = await import("@dylanebert/shallot/webgpu");
    const { CartpoleBalance } = await import("./src/cartpole");
    const { RolloutRecorder, headerBytes } = await import("./src/record");
    const { RunPolicy } = await import("./src/policy");
    const { encodeStep } = await import("./src/task");
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend")
        throw new Error("Real GPU adapter required");
    const device = await adapter.requestDevice();
    device.addEventListener("uncapturederror", (event) => {
        throw new Error(event.error.message);
    });
    const { HumanoidWalk } = await import("./src/humanoid");
    const { Go1JoystickFlatTerrain } = await import("./src/go1");
    const env =
        target === "go1"
            ? new Go1JoystickFlatTerrain(device, worlds)
            : target === "humanoid"
              ? new HumanoidWalk(device, worlds)
              : new CartpoleBalance(device, worlds);
    const policy = new RunPolicy(env, policyName, seed);
    const recorder = new RolloutRecorder(env, selected, interval, policyName, seed);
    const capture = (e: GPUCommandEncoder) => recorder.encode(e);
    const fd = openSync(file, "wx");
    let stopped = false;
    process.on("SIGINT", () => {
        stopped = true;
    });
    try {
        writeSync(fd, headerBytes({ ...recorder.header, complete: false }));
        env.reset(seed);
        let done = 0;
        console.log(
            `Recording ${selected}/${worlds} worlds to ${file}; ${policyName}, seed ${seed}`,
        );
        while (done < steps && !stopped) {
            for (let n = 0; n < interval && done < steps && !stopped; n++) {
                const encoder = device.createCommandEncoder();
                policy.encode(encoder, done);
                encodeStep(env, encoder, capture);
                device.queue.submit([encoder.finish()]);
                done++;
            }
            writeSync(fd, await recorder.drain());
        }
        writeSync(fd, headerBytes({ ...recorder.header, complete: true }), 0, 256, 0);
        console.log(`Recorded ${done} steps`);
    } finally {
        closeSync(fd);
        recorder.dispose();
        policy.dispose();
        env.dispose();
        device.destroy();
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
        "bun run cli train <cartpole|humanoid|go1> [--seed 0] [--out directory] [--threshold reward-per-step] [--iterations count] [--learner webgpu|package | --backend package]\n    --learner loads createLearner behind the WebGPU actor; webgpu is the default\n    --backend loads createTrainingBackend instead of the WebGPU path\n    --threshold reports when an evaluation first reaches it; training continues to the iteration limit (90 by default for cartpole/humanoid, 1260 for go1)\nbun run cli run <cartpole|humanoid> [--policy random|scripted] [--worlds 2048] [--record cartpole.slrl] [--record-worlds 4] [--readback-interval 120] [--steps 3600] [--seed 0]\nbun run cli run go1 [--worlds 2048] [--record go1.slrl] [--record-worlds 4] [--readback-interval 120] [--steps 3600] [--seed 0]\nbun run cli standard <cartpole|humanoid|go1> --checkpoint <checkpoint.bin> [--episodes 1] [--seed 0] [--record standard.slrl]\nbun run cli watch <record-or-run-directory> [--port 3000]",
    );
    if (!help) process.exitCode = 1;
}
