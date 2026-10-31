import { readdirSync, readFileSync } from "node:fs";
import { basename, join } from "node:path";

export function runFiles(directory: string) {
    const text = (name: string) => {
        try {
            return readFileSync(join(directory, name), "utf8");
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code === "ENOENT") return "";
            throw error;
        }
    };
    return {
        name: basename(directory),
        metrics: text("metrics.jsonl"),
        evaluations: text("evaluations.jsonl"),
        checkpoints: readdirSync(directory)
            .filter((name) => /^checkpoint-\d+\.bin$/.test(name))
            .sort((a, b) => Number(a.slice(11, -4)) - Number(b.slice(11, -4))),
    };
}

// Use the CLI itself: replay and `standard` cannot drift into separate physics paths.
export async function replayCheckpoint(
    directory: string,
    checkpoint: string,
    seed: number,
    output: string,
) {
    if (!runFiles(directory).checkpoints.includes(checkpoint))
        throw new Error("Unknown checkpoint");
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff)
        throw new Error("Invalid seed");
    const child = Bun.spawn(
        [
            process.execPath,
            "run",
            "cli",
            "standard",
            "cartpole",
            "--checkpoint",
            join(directory, checkpoint),
            "--seed",
            String(seed),
            "--record",
            output,
        ],
        { cwd: new URL("..", import.meta.url).pathname, stdout: "pipe", stderr: "pipe" },
    );
    const error = await new Response(child.stderr).text();
    if ((await child.exited) !== 0) throw new Error(error);
}
