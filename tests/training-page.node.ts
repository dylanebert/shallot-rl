import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ppoLayout } from "../src/ppo";
import { curvePoints, series, trainingPoints } from "../web/curves";

const dir = mkdtempSync(join(tmpdir(), "training-page-"));
const humanoid = process.argv[3] === "humanoid";
const shape = {
    observations: humanoid ? 67 : 5,
    actions: humanoid ? 21 : 1,
    policy: [4],
    value: [4],
    trajectories: 1,
    minibatches: 1,
    epochs: 1,
    steps: 1,
};
const layout = ppoLayout(shape);
const values = new Float32Array(layout.deviation + shape.observations + 4);
values.fill(1, layout.deviation, layout.deviation + shape.observations);
if (humanoid) {
    const output = layout.p.layers.at(-1)!;
    for (let i = 0; i < shape.actions; i++) values[output.bias + i] = (i - 10) * 0.05;
}
writeFileSync(join(dir, "checkpoint-0.bin"), new Uint8Array(values.buffer));
writeFileSync(
    join(dir, "checkpoint-0.json"),
    JSON.stringify({ format: "shallot-ppo-1", shape, bytes: (values.length - 4) * 4 }),
);
const records = [10, 20, 30].map((steps) =>
    Object.fromEntries([
        ["steps", steps],
        ...series.map(([key], i) => [key, (steps * (i - 2)) / 10]),
    ]),
);
const file = join(dir, "metrics.jsonl");
writeFileSync(
    file,
    records
        .slice(0, 2)
        .map((r) => JSON.stringify(r) + "\n")
        .join("") + '{"steps":',
);
for (const [key] of series)
    assert.deepEqual(
        curvePoints(readFileSync(file, "utf8"), key),
        records.slice(0, 2).map((r) => [r.steps, r[key]]),
    );
appendFileSync(file, JSON.stringify(records[2]).slice('{"steps":'.length) + "\n");
for (const [key] of series)
    assert.deepEqual(
        curvePoints(readFileSync(file, "utf8"), key),
        records.map((r) => [r.steps, r[key]]),
    );
for (const [key] of series) {
    const expected = records.map((r) => [r.steps, r[key]]);
    if (key.startsWith("eval/")) expected.unshift([0, 0.25]);
    assert.deepEqual(
        trainingPoints(readFileSync(file, "utf8"), '{"steps":0,"rewardPerStep":0.25}\n', key),
        expected,
    );
}
const bun = process.argv[2];
const server = spawn(bun, ["cli.ts", "watch", dir, "--port", "3015"], {
    stdio: ["ignore", "pipe", "inherit"],
});
try {
    await new Promise<void>((resolve, reject) => {
        server.stdout.on("data", (chunk) => {
            if (String(chunk).includes("http")) resolve();
        });
        server.on("exit", (code) => reject(new Error(`Server exited ${code}`)));
    });
    const response = await fetch("http://127.0.0.1:3015/replay", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint: "checkpoint-0.bin", seed: 17 }),
    });
    assert.equal(response.status, 200, await response.clone().text());
    const { id } = await response.json();
    const chunks: Buffer[] = [];
    let offset = 0;
    while (true) {
        const response = await fetch(`http://127.0.0.1:3015/record?replay=${id}&offset=${offset}`);
        const chunk = Buffer.from(await response.arrayBuffer());
        chunks.push(chunk);
        offset += chunk.length;
        if (offset === Number(response.headers.get("X-Record-Bytes"))) break;
        assert.ok(chunk.length > 0);
    }
    const replay = Buffer.concat(chunks);
    const cli = spawn(
        bun,
        [
            "run",
            "cli",
            "standard",
            humanoid ? "humanoid" : "cartpole",
            "--checkpoint",
            join(dir, "checkpoint-0.bin"),
            "--seed",
            "17",
            "--record",
            join(dir, "standard.slrl"),
        ],
        { stdio: "ignore" },
    );
    assert.equal((await once(cli, "exit"))[0], 0);
    assert.ok(
        replay.equals(readFileSync(join(dir, "standard.slrl"))),
        "Replay frames must equal standard CLI on the same checkpoint and seed",
    );
    console.log(
        `Node: growing metrics points exact; ${humanoid ? "humanoid" : "cartpole"} checkpoint replay equals standard CLI (${humanoid ? 1500 : 600} frames, seed 17)`,
    );
} finally {
    server.kill();
    rmSync(dir, { recursive: true, force: true });
}
