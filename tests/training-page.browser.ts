// Run against watch <run>; PLAYWRIGHT_MODULE points to an existing Playwright install.
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import { environmentStep } from "../web/frame-info";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE!);
const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
const url = process.argv[2];
const directory = "/tmp/rl-ux/captures-4";
await mkdir(directory, { recursive: true });
try {
    const page = await browser.newPage();
    const errors: string[] = [];
    page.on("pageerror", (error: Error) => errors.push(String(error)));
    await page.addInitScript(() => {
        const request = GPU.prototype.requestAdapter;
        GPU.prototype.requestAdapter = async function (...args) {
            await new Promise((resolve) => setTimeout(resolve, 1000));
            return request.apply(this, args);
        };
    });
    for (const [width, height] of [
        [1600, 1000],
        [1280, 800],
    ]) {
        await page.setViewportSize({ width, height });
        await page.goto(url);
        const posed = () => page.waitForSelector("body[data-frame]", { timeout: 120000 });
        await posed();
        const run = await (await page.request.get(new URL("/run", url).href)).json();
        const growing = !run.complete;
        const inspect = async (replay: boolean) => {
            const state = await page.evaluate(() => {
                const view = document.getElementById("scene")!.getBoundingClientRect();
                const timeline = document.getElementById("timeline")!.getBoundingClientRect();
                return {
                    frame: Number(document.body.dataset.frame),
                    step: Number(document.body.dataset.environmentStep),
                    marker: Number(document.querySelector<HTMLElement>(".playhead")!.dataset.step),
                    readoutStep: Number(document.getElementById("readout")!.dataset.step),
                    reward: document.getElementById("readout")!.dataset.reward,
                    tiles: JSON.parse(document.getElementById("canvas")!.dataset.tiles!),
                    view: {
                        x: view.x,
                        y: view.y,
                        width: view.width,
                        height: view.height,
                        bottom: view.bottom,
                    },
                    timeline: { y: timeline.y, bottom: timeline.bottom, height: timeline.height },
                    // The whole authored page is the video, one transport, one curve, marks and one readout.
                    elements: [...document.querySelectorAll("body *")].map(
                        (e) => e.id || e.getAttribute("class") || e.tagName.toLowerCase(),
                    ),
                };
            });
            const allowed = new Set([
                "shell",
                "scene",
                "canvas",
                "timeline",
                "play",
                "reward-track",
                "reward-curve",
                "checkpoints",
                "readout",
                "playhead",
                "checkpoint-mark",
                "polyline",
                "circle",
                "script",
            ]);
            assert.ok(
                state.elements.every((name: string) => allowed.has(name)),
                "only the note's elements",
            );
            assert.equal(await page.locator("output").count(), 1);
            assert.equal(await page.locator("button:not(.checkpoint-mark)").count(), 1);
            assert.equal(state.marker, state.step);
            assert.equal(state.readoutStep, state.step);
            if (!replay) assert.equal(state.step, environmentStep(state.frame));
            const evaluation = run.evaluations
                .trim()
                .split("\n")
                .filter(Boolean)
                .map(JSON.parse)
                .filter((row: any) => row.steps <= state.step)
                .at(-1);
            assert.equal(state.reward, evaluation ? String(evaluation.rewardPerStep) : "");
            assert.equal(state.view.x, 0);
            assert.equal(state.view.y, 0);
            assert.equal(state.view.width, width);
            assert.equal(state.timeline.y, state.view.bottom);
            assert.equal(state.timeline.bottom, height);
            assert.ok(state.timeline.height >= 112, "reward curve has room to show its rise");
            const curve = (await page.locator("#reward-curve").boundingBox())!;
            assert.ok(curve.height >= 88, "reward curve is at least 88px high");
            const pixels = await page.evaluate(
                async (base64: string) => {
                    const image = new Image();
                    image.src = `data:image/png;base64,${base64}`;
                    await image.decode();
                    const canvas = document.createElement("canvas");
                    canvas.width = image.width;
                    canvas.height = image.height;
                    const context = canvas.getContext("2d")!;
                    context.drawImage(image, 0, 0);
                    const tiles = JSON.parse(document.getElementById("canvas")!.dataset.tiles!);
                    const points = tiles.flatMap((tile: any) => [
                        [tile.x + 8, tile.y + 8],
                        [tile.x + tile.width - 8, tile.y + tile.height - 8],
                        [tile.x, tile.y],
                    ]);
                    return points.map(([x, y]: number[]) => [
                        ...context.getImageData(x, y, 1, 1).data,
                    ]);
                },
                (await page.screenshot()).toString("base64"),
            );
            assert.ok(
                pixels.every((pixel: number[]) =>
                    pixel.every((value, i) => Math.abs(value - pixels[0][i]) <= 1),
                ),
                "one background across every tile and the gaps",
            );
            assert.equal(state.tiles.length, replay ? 1 : 4);
            for (const tile of state.tiles) {
                assert.ok(
                    6.09 / tile.span >= 0.8 && 6.09 / tile.span <= 0.92,
                    "full cart travel fills tile with margin",
                );
                assert.ok(
                    tile.x >= 0 &&
                        tile.y >= 0 &&
                        tile.x + tile.width <= state.view.width &&
                        tile.y + tile.height <= state.view.height,
                );
                assert.ok(tile.width >= (replay ? 1000 : 500));
            }
            assert.deepEqual(errors, []);
        };
        await inspect(false);
        assert.equal(
            (await page.locator("#readout").textContent())!.includes("remaining"),
            growing,
        );
        await page.screenshot({
            path: `${directory}/${growing ? "growing" : "training"}-${width}x${height}.png`,
        });
        const scrub = async () => {
            const box = (await page.locator("#reward-track").boundingBox())!;
            await page.mouse.move(box.x + box.width * 0.32, box.y + 8);
            await page.mouse.down();
            await page.mouse.move(box.x + box.width * 0.53, box.y + 8);
            await page.mouse.up();
            await page.waitForTimeout(500);
        };
        await scrub();
        await inspect(false);
        for (const [i, name] of (run.checkpoints as string[]).entries()) {
            await page.locator(`button[data-checkpoint="${name}"]`).click();
            await page.waitForURL((next: URL) => next.searchParams.get("checkpoint") === name, {
                timeout: 120000,
            });
            await posed();
            await inspect(true);
            assert.equal(await page.locator(".checkpoint-mark[aria-pressed=true]").count(), 1);
            if (i === 1 && !growing)
                await page.screenshot({ path: `${directory}/replay-${width}x${height}.png` });
            // Every checkpoint must loop rather than stop on its closing pose.
            // Observe a wrap; recordings are one short standard-physics episode.
            let previous = Number(await page.locator("body").getAttribute("data-frame"));
            let wrapped = false;
            for (let n = 0; n < 220 && !wrapped; n++) {
                await page.waitForTimeout(100);
                const frame = Number(await page.locator("body").getAttribute("data-frame"));
                wrapped = frame < previous;
                previous = frame;
            }
            assert.ok(wrapped, `checkpoint ${name} loops`);
            await scrub();
            await page.waitForURL((next: URL) => !next.searchParams.has("replay"), {
                timeout: 120000,
            });
            await posed();
            await inspect(false);
        }
        console.log(
            `${growing ? "growing" : "completed"} ${width}x${height}: framing, readout, scrub, ${run.checkpoints.length} checkpoint loops and returns; only critical elements`,
        );
    }
    assert.deepEqual(errors, []);
} finally {
    await browser.close();
}
