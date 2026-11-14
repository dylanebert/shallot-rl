// Watch the humanoid and cartpole 1440-frame fixtures at argv[2..3].
// PLAYWRIGHT_MODULE points to an existing Playwright install.
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE!);
const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
try {
    for (const [url, title] of [
        [process.argv[2], "HumanoidWalk · Shallot"],
        [process.argv[3], "Cartpole · Shallot"],
    ]) {
        const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
        const errors: string[] = [];
        page.on("pageerror", (error: Error) => errors.push(String(error)));
        await page.goto(url);
        await page.waitForSelector("body[data-frame]", { timeout: 120000 });
        assert.equal(await page.title(), title, "page title must follow the run's task");
        const response = await fetch(`${url}record?offset=0&length=256`);
        const header = await response.json();
        const [observations, actions, bodies] = header.shape ?? [5, 1, 3];
        assert.equal(observations, title.startsWith("Humanoid") ? 67 : 5);
        const frames =
            (Number(response.headers.get("X-Record-Bytes")) - 256) /
            (header.worlds * (bodies * header.bodyStride * 4 + actions * 4 + header.resultBytes));
        assert.equal(frames, 1440);
        const bounds = await page.locator("#reward-track").boundingBox();
        const indexes: number[] = [];
        for (let n = 1; n <= 19; n++) {
            const fraction = n / 20;
            await page.mouse.move(
                bounds.x + 24 + (bounds.width - 48) * fraction,
                bounds.y + bounds.height / 2,
            );
            if (n === 1) await page.mouse.down();
            const expected = Math.round(fraction * frames) - 1;
            await page.waitForFunction(
                (expected: number) => Math.abs(Number(document.body.dataset.frame) - expected) <= 1,
                expected,
                { timeout: 5000 },
            );
            indexes.push(Number(await page.locator("body").getAttribute("data-frame")));
        }
        await page.mouse.up();
        assert.equal(
            new Set(indexes).size,
            19,
            "drag must select individual frames, not three iteration boundaries",
        );
        assert.ok(indexes.every((v, i) => i === 0 || v > indexes[i - 1]));
        assert.deepEqual(errors, []);
        console.log(
            `${title}: title exact; 19 drag positions reach 19 increasing frames: ${indexes.join(",")}`,
        );
        await page.close();
    }
} finally {
    await browser.close();
}
