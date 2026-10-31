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
const directory = "/tmp/rl-ux/captures-3";
await mkdir(directory, { recursive: true });
try {
    const page = await browser.newPage();
    const errors: string[] = [];
    page.on("pageerror", (error: Error) => errors.push(String(error)));
    // Exercise the formerly broken ordering: a frame is available before runApp resolves.
    await page.addInitScript(() => {
        let granted = false;
        const frame = requestAnimationFrame;
        window.requestAnimationFrame = (callback) => frame((time) => callback(granted ? time : 0));
        const request = GPU.prototype.requestAdapter;
        GPU.prototype.requestAdapter = async function (...args) {
            await new Promise((resolve) => setTimeout(resolve, 1000));
            granted = true;
            return request.apply(this, args);
        };
    });
    for (const [width, height] of [
        [1600, 1000],
        [1280, 800],
    ]) {
        await page.setViewportSize({ width, height });
        await page.goto(url);
        const posed = async () => {
            await page.waitForSelector("body[data-frame]", { timeout: 120000 });
            await page.waitForSelector("#episode-rewards[data-frame]");
        };
        await posed();
        const run = await (await page.request.get(new URL("/run", url).href)).json();
        const growing = !run.complete;
        const inspect = async (replay: boolean) => {
            await page.waitForTimeout(500);
            const state = await page.evaluate(() => {
                const bounds = (id: string) => {
                    const r = document.getElementById(id)!.getBoundingClientRect();
                    return {
                        x: r.x,
                        y: r.y,
                        right: r.right,
                        bottom: r.bottom,
                        width: r.width,
                        height: r.height,
                    };
                };
                return {
                    frame: Number(document.body.dataset.frame),
                    environment: Number(document.body.dataset.environmentStep),
                    playhead: Number(
                        document.querySelector<HTMLElement>("#reward-track .playhead")!.dataset
                            .step,
                    ),
                    markerEnvironment: Number(
                        document.querySelector<HTMLElement>("#reward-track .playhead")!.dataset
                            .environmentStep,
                    ),
                    tiles: JSON.parse(document.getElementById("episode-rewards")!.dataset.tiles!),
                    rewards: document.querySelectorAll("#episode-rewards output").length,
                    view: bounds("scene"),
                    context: bounds("context"),
                    timeline: bounds("timeline"),
                };
            });
            assert.equal(state.rewards, replay ? 1 : 4);
            assert.equal(state.playhead, replay ? state.frame : environmentStep(state.frame));
            assert.equal(state.markerEnvironment, state.environment);
            assert.ok(
                state.context.right <= state.view.x && state.timeline.y >= state.view.bottom,
                "panes do not overlap view",
            );
            for (const tile of state.tiles) {
                const travelFraction = 6.09 / tile.span;
                assert.ok(
                    travelFraction >= 0.8 && travelFraction <= 0.92,
                    "full travel fills tile with margin",
                );
                assert.ok(
                    tile.x >= 0 &&
                        tile.y >= 0 &&
                        tile.x + tile.width <= state.view.width &&
                        tile.y + tile.height <= state.view.height,
                );
                assert.ok(tile.width >= (replay ? 1000 : 500), "tile not tiny");
            }
            assert.deepEqual(errors, []);
        };
        await inspect(false);
        const progress = await page.locator("#progress").textContent();
        assert.ok(progress!.includes(growing ? "Training" : "Finished"));
        if (growing) assert.ok(progress!.includes("remaining") && progress!.includes("of 88.5M"));
        await page.screenshot({
            path: `${directory}/${growing ? "growing" : "live"}-${width}x${height}.png`,
        });
        // Drag the run track, then verify the actual scene moment, not a requested slider position.
        const track = await page.locator("#reward-track").boundingBox();
        await page.mouse.move(track!.x + track!.width * 0.3, track!.y + 20);
        await page.mouse.down();
        await page.mouse.move(track!.x + track!.width * 0.5, track!.y + 20);
        await page.mouse.up();
        await page.waitForTimeout(500);
        await inspect(false);
        const names: string[] = await page
            .locator("#scenes button")
            .evaluateAll((buttons: HTMLElement[]) => buttons.map((b) => b.dataset.scene!));
        for (const name of names.slice(1)) {
            await page.locator(`#scenes button[data-scene="${name}"]`).click();
            await page.waitForURL((next: URL) => next.searchParams.get("checkpoint") === name, {
                timeout: 120000,
            });
            await posed();
            await inspect(true);
            await page.locator("#end").click();
            await page.waitForTimeout(500);
            await inspect(true);
            assert.ok(
                (await page.locator("#episode-rewards").textContent())!.includes("Evaluation"),
            );
            if (name === names[1] && !growing)
                await page.screenshot({ path: `${directory}/checkpoint-${width}x${height}.png` });
        }
        await page.locator('#scenes button[data-scene=""]').click();
        await page.waitForURL((next: URL) => !next.search, { timeout: 120000 });
        await posed();
        await inspect(false);
        console.log(
            `${growing ? "growing" : "completed"} ${width}x${height}: ${names.length} scenes, tile framing, scrub, playhead, pane boundaries and rewards pass`,
        );
    }
    assert.deepEqual(errors, []);
} finally {
    await browser.close();
}
