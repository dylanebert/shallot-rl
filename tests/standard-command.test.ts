import { afterAll, beforeAll, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { encodeCheckpoint } from "../src/initial-checkpoint";
import { type PPOShape, ppoLayout } from "../src/ppo";
import { frameBytes, HEADER_BYTES, parseHeader, readFrame } from "../src/record";
import { standardCommand } from "../src/standard-command";

let dir: string;
beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "standard-command-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** A checkpoint whose policy always answers zero. */
async function still(observations: number, actions: number, scale?: number) {
    const shape: PPOShape = {
        observations,
        actions,
        policy: [1],
        value: [1],
        trajectories: 1,
        minibatches: 1,
        epochs: 1,
        steps: 1,
    };
    const base = join(dir, `${observations}x${actions}-${scale}`);
    const ones = new Float32Array(observations).fill(1);
    const zeros = new Float32Array(observations);
    const state = { weights: new Float32Array(ppoLayout(shape).parameters), mean: zeros };
    const bytes = encodeCheckpoint(shape, {
        ...state,
        variance: zeros,
        deviation: ones,
        counters: new Uint32Array(3),
    });
    await Bun.write(`${base}.bin`, bytes);
    await Bun.write(
        `${base}.json`,
        JSON.stringify({ format: "shallot-ppo-1", shape, scale, bytes: bytes.byteLength - 16 }),
    );
    return `${base}.bin`;
}

// SHA-256 of an episode's frames at seed 42: what the runner draws and records, to the bit.
// Go1 and Berkeley use the full Menagerie collision geometry at d1f9ccf; OP3 and Ant match 88aa78a.
test.each([
    ["cartpole", [5, 1, 3], undefined, 600, undefined],
    ["humanoid", [67, 21, 14], undefined, 1500, undefined],
    [
        "go1",
        [48, 12, 14],
        undefined,
        1200,
        "17c45f388603dcf225875dbf1a6f6352de01c5a56ea7c5e146bde0e8c21d2929",
    ],
    [
        "op3",
        [147, 20, 22],
        1.83,
        1623,
        "5aa4e836d3b00b81d5a5cb5172f90f927770717cab21607b0a2bf52f6f12786d",
    ],
    [
        "ant",
        [27, 8, 10],
        0.585,
        2295,
        "900febe0adacf5f2b73e02325889cabceeb6169af60c2d2f00ba0ec3431285a1",
    ],
    [
        "berkeley-humanoid",
        [52, 12, 14],
        undefined,
        1200,
        "c4ae770a92a9a45ad1ae6fabad4111a04337c2d818e14d84438618e59315b6ca",
    ],
] as const)(
    "standard %s records a whole episode a viewer can read",
    async (task, shape, scale, steps, golden) => {
        const checkpoint = await still(shape[0], shape[1], scale);
        const record = join(dir, `${task}.slrl`);
        const args = ["--checkpoint", checkpoint, "--seed", "42", "--record", record];
        const summary = await standardCommand(task, args);
        const bytes = readFileSync(record);
        const header = parseHeader(bytes);
        expect(header).toMatchObject({
            complete: true,
            worlds: 1,
            stepsPerFrame: 1,
            policy: "deterministic",
            seed: 42,
        });
        expect(header.shape).toEqual(task === "cartpole" ? undefined : [...shape]);
        expect(header.scale).toBe(scale);
        const size = frameBytes(header);
        expect(bytes.length).toBe(HEADER_BYTES + steps * size);
        const frames = bytes.subarray(HEADER_BYTES);
        let total = 0;
        let ends = 0;
        for (let i = 0; i < steps; i++) {
            const [world] = readFrame(header, frames.subarray(i * size, (i + 1) * size));
            total += world.reward;
            ends += Number(world.ended);
        }
        expect(ends).toBeGreaterThan(0);
        expect(summary.returns).toEqual([expect.closeTo(total / steps, 5)]);
        expect(summary.meanReturnPerStep).toBe(summary.returns[0]);
        if (golden)
            expect(new Bun.CryptoHasher("sha256").update(frames).digest("hex")).toBe(golden);
        await expect(standardCommand(task, args)).rejects.toThrow("EEXIST");
        expect(readFileSync(record).equals(bytes)).toBe(true);
    },
);

test("standard refuses before it creates a record", async () => {
    const cartpole = await still(5, 1);
    const record = join(dir, "refused.slrl");
    for (const [task, args, message] of [
        ["cartpole", ["--checkpoint"], "Missing --checkpoint value"],
        ["cartpole", ["--checkpoint", "--seed"], "Missing --checkpoint value"],
        ["cartpole", ["--episodes", "0"], "Invalid --episodes"],
        ["cartpole", ["--episodes", "1.5"], "Invalid --episodes"],
        ["cartpole", ["--seed", "-1"], "Invalid --seed"],
        ["cartpole", ["--seed", "4294967296"], "Seed must fit u32"],
        ["humanoid", [], "Checkpoint dimensions do not match humanoid"],
        ["go1", [], "Checkpoint dimensions do not match go1"],
    ] as const) {
        const given = args.includes("--checkpoint" as never) ? [] : ["--checkpoint", cartpole];
        await expect(
            standardCommand(task, [...given, "--record", record, ...args]),
        ).rejects.toThrow(new Error(message));
        expect(existsSync(record)).toBe(false);
    }
});
