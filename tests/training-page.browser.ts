// Run against `watch <run-directory>`; PLAYWRIGHT_MODULE points to an existing Playwright install.
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE!);
const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
const url = process.argv[2];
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
        assert.equal(await page.locator("#title").textContent(), run.name);
        assert.equal(await page.getByText("Standard · seed 0", { exact: true }).count(), 0);
        await page.click("#replay");
        await page.waitForURL(/replay=/);
        await page.waitForSelector("body[data-frame]");
        for (const replay of [true, false]) {
            if (!replay) {
                await page.click("#training");
                await page.waitForFunction(
                    () => !new URL(location.href).searchParams.has("replay"),
                );
                await page.waitForSelector("body[data-frame]");
            }
            await page.waitForTimeout(300);
            await page.evaluate(() => {
                const check = (ok: boolean, message: string) => {
                    if (!ok) throw new Error(message);
                };
                const scene = document.querySelector("#scene")!.getBoundingClientRect();
                const panel = document.querySelector("aside")!.getBoundingClientRect();
                check(
                    scene.right <= panel.left || scene.top >= panel.bottom,
                    "scene region must not intersect panel",
                );
                const canvas = document.querySelector("canvas")!.getBoundingClientRect();
                check(
                    canvas.width === scene.width && canvas.height === scene.height,
                    "framing uses scene region, not full viewport",
                );
                const labels = [...document.querySelectorAll("#worlds output")];
                const boxes = labels.map((label) => {
                    const style = getComputedStyle(label);
                    check(
                        style.fontSize === "12px" && style.lineHeight === "20px",
                        "readout uses fixed example-controls text size",
                    );
                    const box = label.getBoundingClientRect();
                    check(
                        box.left >= scene.left &&
                            box.right <= scene.right &&
                            box.top >= scene.top &&
                            box.bottom <= scene.bottom,
                        "readout fits scene region",
                    );
                    return box;
                });
                boxes.slice(1).forEach((box, i) => {
                    check(box.left >= boxes[i].right, "readouts do not overlap");
                });
                const svgs = [...document.querySelectorAll("#curves svg")];
                check(
                    new Set(svgs.map((svg) => (svg as SVGElement).dataset.end)).size === 1,
                    "shared x range",
                );
                for (const svg of svgs) {
                    const box = svg.getBoundingClientRect();
                    for (const text of svg.querySelectorAll("text")) {
                        const label = text.getBoundingClientRect();
                        check(
                            label.bottom <= box.bottom && label.top >= box.top,
                            "axis labels contained by plot",
                        );
                    }
                    const section = svg.parentElement!;
                    const next =
                        section.nextElementSibling ??
                        document.querySelector("#run")!.nextElementSibling;
                    if (next)
                        check(
                            box.bottom <= next.getBoundingClientRect().top,
                            "plot must not overlap next heading or Playback",
                        );
                }
                check(panel.bottom <= innerHeight && panel.top >= 0, "panel bounded by viewport");
                const scroll = document.querySelector("aside")!;
                check(scroll.scrollWidth <= scroll.clientWidth, "no horizontal panel overflow");
            });
        }
    }
    assert.deepEqual(errors, []);
    console.log(
        "Browser: desktop/phone scene region, fixed readouts, shared axes and contained plots; replay and four training worlds",
    );
} finally {
    await browser.close();
}
