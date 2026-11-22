import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ANT_PPO_SHAPE, ANT_RESULT_LAYOUT } from "../src/ant-task";
import { ppoLayout } from "../src/ppo";
import { frameBytes, HEADER_BYTES, parseHeader } from "../src/record";
import { curvePoints, series, trainingPoints } from "../web/curves";

const dir = mkdtempSync(join(tmpdir(), "training-page-"));
const fixture = process.argv[3];
const scale = fixture === "ant-scaled" ? 0.585 : fixture === "op3-183" ? 1.83 : undefined;
const task = fixture === "ant-scaled" ? "ant" : fixture === "op3-183" ? "op3" : fixture;
const humanoid = task === "humanoid",
    go1 = task === "go1",
    op3 = task === "op3",
    ant = task === "ant",
    berkeley = task === "berkeley-humanoid";
const shape = {
    observations: berkeley
        ? 52
        : ant
          ? ANT_PPO_SHAPE.observations
          : op3
            ? 147
            : go1
              ? 48
              : humanoid
                ? 67
                : 5,
    actions: berkeley ? 12 : ant ? ANT_PPO_SHAPE.actions : op3 ? 20 : go1 ? 12 : humanoid ? 21 : 1,
    ...(berkeley ? { valueObservations: 114 } : go1 ? { valueObservations: 123 } : {}),
    policy: [4],
    value: [4],
    trajectories: 1,
    minibatches: 1,
    epochs: 1,
    steps: 1,
};
const layout = ppoLayout(shape);
const values = new Float32Array(layout.checkpointEnd + 4);
values.fill(1, layout.deviation, layout.deviation + shape.observations);
if (layout.valueNormalizer) {
    const { deviation, size } = layout.valueNormalizer;
    values.fill(1, deviation, deviation + size);
}
if (humanoid || go1 || op3 || ant) {
    const output = layout.p.layers.at(-1)!;
    for (let i = 0; i < shape.actions; i++) values[output.bias + i] = (i - 10) * 0.05;
}
if (berkeley) {
    const [hidden, output] = layout.p.layers;
    values[hidden.weight + 9 * hidden.width] = 1;
    values[output.weight] = 1;
}
writeFileSync(join(dir, "checkpoint-0.bin"), new Uint8Array(values.buffer));
writeFileSync(
    join(dir, "checkpoint-0.json"),
    JSON.stringify({ format: "shallot-ppo-1", shape, scale, bytes: (values.length - 4) * 4 }),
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
const server = spawn(bun, ["cli.ts", "watch", dir, "--port", "0"], {
    stdio: ["ignore", "pipe", "inherit"],
});
try {
    const url = await new Promise<string>((resolve, reject) => {
        let output = "";
        server.stdout.on("data", (chunk) => {
            output += chunk;
            const address = output.match(/http:\/\/127\.0\.0\.1:\d+\//)?.[0];
            if (address) resolve(address);
        });
        server.on("exit", (code) => reject(new Error(`Server exited ${code}`)));
    });
    const response = await fetch(`${url}replay`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint: "checkpoint-0.bin", seed: 17 }),
    });
    assert.equal(response.status, 200, await response.clone().text());
    const { id } = await response.json();
    const chunks: Buffer[] = [];
    let offset = 0;
    while (true) {
        const response = await fetch(`${url}record?replay=${id}&offset=${offset}`);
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
            task,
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
    const standard = readFileSync(join(dir, "standard.slrl"));
    assert.ok(
        replay.length > HEADER_BYTES &&
            (go1 || ant || berkeley
                ? replay.subarray(HEADER_BYTES).equals(standard.subarray(HEADER_BYTES))
                : replay.equals(standard)),
        "Replay frames must equal standard CLI on the same checkpoint and seed",
    );
    const count = ant
        ? (replay.length - HEADER_BYTES) / frameBytes(parseHeader(replay))
        : go1 || op3 || berkeley
          ? scale
              ? 1623
              : 1200
          : humanoid
            ? 1500
            : 600;
    if (ant && scale !== undefined) {
        const header = parseHeader(replay);
        assert.equal(header.scale, scale);
        assert.equal(count, 2295, "Scaled Ant fixture reaches its episode horizon");
        assert.equal(parseHeader(standard).scale, scale);
        const result = HEADER_BYTES + frameBytes(header) - header.resultBytes;
        const height = replay.readFloatLE(result + 4 * ANT_RESULT_LAYOUT.observation);
        assert.ok(height > 0.24 && height < 0.4, `Scaled Ant initial height: ${height}`);
        const firstHingeRate = replay.readFloatLE(
            result + 4 * (shape.observations - shape.actions),
        );
        assert.ok(Math.abs(firstHingeRate) < 5, `Scaled Ant first hinge rate: ${firstHingeRate}`);
    }
    if (go1 || op3) {
        const start = 256;
        const header = JSON.parse(replay.subarray(0, start).toString());
        assert.deepEqual(header.shape, op3 ? [147, 20, 22] : [48, 12, 14]);
        assert.equal(header.seed, 17);
        assert.equal(header.scale, scale);
        if (scale) {
            const trunkY = replay.readFloatLE(
                start + (header.bodyStride + header.position + 1) * 4,
            );
            assert.ok(trunkY > 0.45, `scaled trunk starts at ${trunkY} m`);
        }
        const bodyBytes = header.shape[2] * header.bodyStride * 4;
        const stride = bodyBytes + header.shape[1] * 4 + header.resultBytes;
        assert.equal(replay.length, start + count * stride);
        assert.ok(
            !replay
                .subarray(start, start + bodyBytes)
                .equals(replay.subarray(start + stride, start + stride + bodyBytes)),
            `${task} replay advances standard physics`,
        );
    }
    console.log(
        `Node: growing metrics points exact; ${task} checkpoint replay equals standard CLI (${count} frames, seed 17)`,
    );
} finally {
    server.kill();
    rmSync(dir, { recursive: true, force: true });
}
