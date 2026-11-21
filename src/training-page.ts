import { closeSync, openSync, readdirSync, readFileSync, readSync } from "node:fs";
import { basename, join } from "node:path";

import { ANT_PPO_SHAPE } from "./ant-task";
import { OP3_ACTIONS, OP3_OBSERVATIONS } from "./op3-task";
import { BERKELEY_PPO_SHAPE } from "./ppo";

export function runFiles(directory: string) {
    const text = (name: string) => {
        try {
            return readFileSync(join(directory, name), "utf8");
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code === "ENOENT") return "";
            throw error;
        }
    };
    let complete = false;
    try {
        const fd = openSync(join(directory, "train.slrl"), "r");
        try {
            const header = new Uint8Array(256);
            readSync(fd, header, 0, header.length, 0);
            complete = JSON.parse(new TextDecoder().decode(header)).complete !== false;
        } finally {
            closeSync(fd);
        }
    } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    return {
        name: basename(directory),
        complete,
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
    const metadata = JSON.parse(
        readFileSync(join(directory, checkpoint.replace(/\.bin$/, ".json")), "utf8"),
    );
    const { observations, actions } = metadata.shape;
    const task =
        observations === BERKELEY_PPO_SHAPE.observations && actions === BERKELEY_PPO_SHAPE.actions
            ? "berkeley-humanoid"
            : observations === ANT_PPO_SHAPE.observations && actions === ANT_PPO_SHAPE.actions
              ? "ant"
              : observations === OP3_OBSERVATIONS && actions === OP3_ACTIONS
                ? "op3"
                : observations === 48 && actions === 12
                  ? "go1"
                  : observations === 67
                    ? "humanoid"
                    : "cartpole";
    const child = Bun.spawn(
        [
            process.execPath,
            "run",
            "cli",
            "standard",
            task,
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
