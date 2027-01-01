import { afterAll, beforeAll, expect, test } from "bun:test";
import { appendFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeInitialCheckpoint } from "../src/initial-checkpoint";
import type { RecordedTask } from "../src/record";
import { watchCommand } from "../src/watch";
import { recordFixture, taskHeader } from "./record-fixture";

// Bun's own browser view: WebKit on a Mac, an installed Chrome elsewhere.
let view: Bun.WebView;
let dir: string;
beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "watch-page-"));
    view = new Bun.WebView({ width: 1280, height: 800 });
}, 20_000);
afterAll(() => {
    view.close();
    rmSync(dir, { recursive: true, force: true });
});

interface Page {
    title: string;
    frame: number;
    step: number;
    readout: string;
    playing: string;
    ticks: string[];
    commands: string[];
    tiles: number;
    marks: [name: string, pressed: string, left: number][];
    points: string;
    search: string;
}
const read = async (): Promise<Page> =>
    JSON.parse(
        (await view.evaluate(`JSON.stringify({
            title: document.title,
            frame: Number(document.body.dataset.frame),
            step: Number(document.body.dataset.environmentStep),
            readout: document.getElementById("readout").textContent,
            playing: document.getElementById("play").dataset.playing ?? "",
            ticks: [...document.querySelectorAll(".timeline-tick-label")].map((e) => e.textContent),
            commands: [...document.querySelectorAll(".go1-command")].map((e) => e.textContent),
            tiles: JSON.parse(document.getElementById("canvas").dataset.tiles ?? "[]").length,
            marks: [...document.querySelectorAll(".checkpoint-mark")].map((e) => {
                const { left, width } = e.getBoundingClientRect();
                return [e.dataset.checkpoint, e.getAttribute("aria-pressed"), left + width / 2];
            }),
            points: document.querySelector("#reward-curve polyline")?.getAttribute("points") ?? "",
            search: location.search,
        })`)) as string,
    );
/** Polls the page until it is as asked; the last look is in the failure. */
async function until(wanted: (page: Page) => boolean): Promise<Page> {
    let page = await read();
    for (const end = performance.now() + 15_000; !wanted(page); page = await read()) {
        if (performance.now() > end) throw new Error(`the page stayed at ${JSON.stringify(page)}`);
        await Bun.sleep(20);
    }
    return page;
}
/** The track's pixel for a share of the timeline. */
const across = (share: number) => 24 + (1280 - 48) * share;

test.each([
    ["cartpole", "Cartpole", 1, 120],
    ["op3", "Op3Joystick", 4, 120],
] as [RecordedTask, string, number, number][])(
    "a %s record plays, pauses and is scrubbed to any frame",
    async (task, title, worlds, frames) => {
        const file = join(dir, `${task}.slrl`);
        const header = taskHeader(task, worlds, "deterministic");
        writeFileSync(file, Buffer.concat(recordFixture(header, frames)));
        const { server } = await watchCommand(file, ["--port", "0"]);
        try {
            await view.navigate(server.url.href);
            const started = await until(({ frame, ticks }) => frame > 3 && ticks.length > 0);
            expect(started.title).toBe(`${title} · Shallot`);
            expect(started.tiles).toBe(worlds);
            expect(started.playing).toBe("true");
            expect(started.ticks).toEqual(["0", "20", "40", "60", "80", "100", "120"]);
            expect(started.commands).toHaveLength(task === "op3" ? worlds : 0);
            for (const text of started.commands) expect(text).toMatch(/^Target · turn .* rad\/s$/);
            for (const share of [0.25, 0.75, 0.5]) {
                await view.click(across(share), 700);
                const page = await until(({ frame }) => frame === share * frames - 1);
                expect(page).toMatchObject({
                    playing: "false",
                    step: share * frames,
                    readout: `${share * frames} / 120 steps`,
                });
            }
            await view.click("#play");
            await until(({ frame, playing }) => playing === "true" && frame > 62);
        } finally {
            server.stop(true);
        }
    },
    30_000,
);

test("a run marks each evaluated checkpoint on its curve, and a mark opens that checkpoint's replay", async () => {
    const samples = 2048 * 480;
    const header = { ...taskHeader("cartpole", 4, "ppo", 2048), complete: false };
    writeFileSync(join(dir, "train.slrl"), Buffer.concat(recordFixture(header, 1440)));
    const line = (row: object) => `${JSON.stringify(row)}\n`;
    const key = "eval/episode_reward_per_step";
    writeFileSync(
        join(dir, "metrics.jsonl"),
        // The last update met the wall cap, so its evaluation is in its own file alone.
        [1, 2, 3]
            .map((n) =>
                line({
                    steps: n * samples,
                    [key]: n === 2 ? 0.5 : undefined,
                    "training/walltime": n * 60,
                }),
            )
            .join(""),
    );
    writeFileSync(
        join(dir, "evaluations.jsonl"),
        [0, 2, 3].map((n) => line({ steps: n * samples, rewardPerStep: n / 4 })).join(""),
    );
    for (const n of [1, 2, 3])
        await writeInitialCheckpoint(join(dir, `checkpoint-${n * samples}`), {
            shape: {
                observations: 5,
                actions: 1,
                policy: [4],
                value: [4],
                trajectories: 1,
                minibatches: 1,
                epochs: 1,
                steps: 1,
            },
            seed: 1,
        });
    const { server } = await watchCommand(dir, ["--port", "0"]);
    try {
        await view.navigate(server.url.href);
        const page = await until(({ playing, marks }) => playing !== "" && marks.length > 0);
        const [second, last] = [2, 3].map((n) => `checkpoint-${n * samples}.bin`);
        expect(page.marks).toEqual([
            [second, "false", expect.closeTo(across(2 / 3), 0)],
            [last, "false", expect.closeTo(across(1), 0)],
        ]);
        expect(page.points.split(" ").map((point) => point.split(",").map(Number))).toEqual([
            [0, 100],
            [expect.closeTo(2000 / 3, 6), expect.closeTo(100 / 3, 6)],
            [1000, 0],
        ]);
        await view.click(across(5 / 6), 700);
        const held = await until(({ playing }) => playing === "false");
        expect(held.frame).toBe(1199);
        expect(held.readout).toBe("0.500reward / step · 2.5M steps · 87m 0s remaining");
        await view.click(`[data-checkpoint="${last}"]`);
        const replay = await until(({ search, frame }) => search.includes("replay=") && frame > 3);
        expect(new URLSearchParams(replay.search).get("checkpoint")).toBe(last);
        expect(replay.step).toBe(3 * samples);
        expect(replay.tiles).toBe(1);
        const shown = await until(({ marks }) => marks.length === 2);
        expect(shown.marks.map(([, pressed]) => pressed)).toEqual(["false", "true"]);
        // Training goes on behind the replay.
        appendFileSync(
            join(dir, "evaluations.jsonl"),
            line({ steps: samples, rewardPerStep: 0.25 }),
        );
        await until(({ marks }) => marks.length === 3);
        // Leaving the replay by the timeline holds training there.
        await view.click(across(1 / 3), 700);
        const back = await until(
            ({ search, playing }) => search.startsWith("?step=") && playing === "false",
        );
        expect(back).toMatchObject({ frame: 479, playing: "false", tiles: 4 });
    } finally {
        server.stop(true);
    }
}, 30_000);
