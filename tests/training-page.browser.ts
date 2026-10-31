// Run against `watch <run-directory>`; PLAYWRIGHT_MODULE points to an existing Playwright install.
import assert from "node:assert/strict";
import { series } from "../web/curves";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE!);
const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
const url = process.argv[2];
const failures: string[] = [];
function check(ok: boolean, claim: string) {
    if (!ok) failures.push(claim);
}
try {
    const page = await browser.newPage();
    const errors: string[] = [];
    page.on("pageerror", (error: Error) => errors.push(String(error)));
    for (const [width, height] of [
        [1600, 1400],
        [390, 844],
    ]) {
        await page.setViewportSize({ width, height });
        await page.goto(url);
        await page.waitForSelector("body[data-frame]");
        const run = await (await page.request.get(new URL("/run", url).href)).json();
        check((await page.locator("#title").textContent()) === run.name, "title names run");
        check(
            (await page.locator("#replay,#training,#source,#live,#worlds").count()) === 0,
            "no duplicate scene actions, source line or per-world debug readouts",
        );
        check(
            await page
                .locator("#checkpoint option")
                .allTextContents()
                .then(
                    (options: string[]) =>
                        JSON.stringify(options) ===
                        JSON.stringify(["Live training worlds", ...run.checkpoints]),
                ),
            "one scene picker includes live and every checkpoint",
        );
        // Collect the new structural failures even on the old page for the red run.
        const modern = (await page.locator("#series").count()) === 1;
        check(modern, "curve has one series picker");
        check((await page.locator("#curves svg").count()) === 1, "only one chart");
        check(
            (await page.locator("#play").isHidden()) && (await page.locator("#scrub").isHidden()),
            "live has no playback or step controls",
        );
        if (!modern) continue;
        check(
            (await page.locator("#series").inputValue()) === series[0][0],
            "reward is default curve",
        );
        for (const [key, title] of series) {
            await page.selectOption("#series", key);
            await page.waitForFunction(
                (title: string) =>
                    document.querySelector("#curves svg")?.getAttribute("aria-label") ===
                    `${title} against environment steps`,
                title,
            );
            const plotted = await page.locator("#curves svg").evaluate((svg: SVGElement) => ({
                points: svg.querySelectorAll("circle").length,
                steps: [...svg.querySelectorAll("text")].filter(
                    (t) => t.textContent === "Environment steps",
                ).length,
                linear: svg.textContent?.includes("Linear"),
                logNote: svg.textContent?.includes("Log value"),
                logarithmic: svg.dataset.scale === "Logarithmic",
            }));
            const records = run.metrics
                .split("\n")
                .slice(0, -1)
                .filter(Boolean)
                .map((line: string) => JSON.parse(line));
            const initial =
                key.startsWith("eval/") &&
                run.evaluations
                    .split("\n")
                    .filter(Boolean)
                    .some((line: string) => JSON.parse(line).steps === 0)
                    ? 1
                    : 0;
            check(
                plotted.points ===
                    records.filter((r: Record<string, number>) => Number.isFinite(r[key])).length +
                        initial,
                `selected ${key} points equal metrics`,
            );
            check(
                plotted.steps === 1 && !plotted.linear,
                "steps labeled once; no redundant linear label",
            );
            check(plotted.logNote === plotted.logarithmic, "axis note appears only for log");
        }
        await page.selectOption("#series", series[0][0]);
        await page.selectOption("#checkpoint", run.checkpoints.at(-1));
        await page.waitForURL(/replay=/);
        await page.waitForSelector("body[data-frame]");
        check(
            (await page.locator("#checkpoint").inputValue()) === run.checkpoints.at(-1),
            "picker identifies replay",
        );
        await page.click("#play");
        await page.locator("#scrub").fill("10");
        await page.waitForFunction(() => document.body.dataset.frame === "10");
        check(
            (await page.locator("#step-value").textContent()) === "11",
            "scrub poses chosen replay step",
        );
        await page.click("#play");
        await page.waitForFunction(() => Number(document.body.dataset.frame) > 10);
        for (const replay of [true, false]) {
            if (!replay) {
                await page.selectOption("#checkpoint", "");
                await page.waitForFunction(
                    () => !new URL(location.href).searchParams.has("replay"),
                );
                await page.waitForSelector("body[data-frame]");
                const response = await page.request.get(new URL("/record", url).href);
                const bytes = await response.body();
                const { frameBytes, parseHeader, HEADER_BYTES } = await import("../src/record");
                const latest =
                    Math.floor((bytes.length - HEADER_BYTES) / frameBytes(parseHeader(bytes))) - 1;
                check(
                    Number(await page.locator("body").getAttribute("data-frame")) === latest,
                    "live follows newest recorded frame",
                );
            }
            const geometry = await page.evaluate(() => {
                const scene = document.querySelector("#framing")!.getBoundingClientRect();
                const panel = document.querySelector("aside")!;
                const box = panel.getBoundingClientRect();
                const canvas = document.querySelector("canvas")!.getBoundingClientRect();
                const svg = document.querySelector("svg")!;
                const plot = svg.getBoundingClientRect();
                return {
                    separate: scene.right <= box.left || scene.top >= box.bottom,
                    canvas:
                        canvas.left === 0 &&
                        canvas.top === 0 &&
                        canvas.width === innerWidth &&
                        canvas.height === innerHeight,
                    visible: scene.height > innerHeight * 0.3 && scene.width > 0,
                    bounded:
                        box.top >= 0 &&
                        box.bottom <= innerHeight &&
                        panel.scrollWidth <= panel.clientWidth,
                    labels: [...svg.querySelectorAll("text")].every((t) => {
                        const b = t.getBoundingClientRect();
                        return b.top >= plot.top && b.bottom <= plot.bottom;
                    }),
                    targets: [...document.querySelectorAll("select,button,.row")]
                        .filter((e) => e.getBoundingClientRect().height > 0)
                        .every(
                            (e) =>
                                e.getBoundingClientRect().height >= (innerWidth <= 480 ? 44 : 32),
                        ),
                    sections:
                        document.querySelectorAll("details details, section summary").length === 0,
                };
            });
            const screenshot = await page.screenshot();
            const uniform = await page.evaluate(async (base64: string) => {
                const image = new Image();
                image.src = `data:image/png;base64,${base64}`;
                await image.decode();
                const canvas = document.createElement("canvas");
                canvas.width = image.width;
                canvas.height = image.height;
                const context = canvas.getContext("2d")!;
                context.drawImage(image, 0, 0);
                const pixel = (x: number, y: number) => context.getImageData(x, y, 1, 1).data;
                const same = (other: Uint8ClampedArray) =>
                    pixel(8, 8).every((value, channel) => Math.abs(value - other[channel]) <= 1);
                // The renderer dithers even a constant clear by one channel level.
                return (
                    same(pixel(innerWidth - 8, 8)) && same(pixel(8, Math.floor(innerHeight * 0.64)))
                );
            }, screenshot.toString("base64"));
            check(uniform, `${width}: one background across reserved and rendered regions`);
            for (const [claim, ok] of Object.entries(geometry))
                check(ok === true, `${width} ${replay ? "replay" : "live"}: ${claim}`);
            if (process.env.CAPTURE_DIR && width === 1600)
                await page.screenshot({
                    path: `${process.env.CAPTURE_DIR}/${replay ? "checkpoint" : "live"}.png`,
                });
        }
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(failures, []);
    console.log(
        "Browser: scene picker, selected metric, replay transport, newest live frame and desktop/phone geometry pass",
    );
} finally {
    await browser.close();
}
