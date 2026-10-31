// Run against watch of a completed run; its record need not be copied into the repository.
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE!);
const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
try {
    const page = await browser.newPage();
    let metadata = 0;
    let bytes = 0;
    page.on("response", async (response: { url(): string; body(): Promise<Buffer> }) => {
        if (!response.url().includes("/record?")) return;
        if (new URL(response.url()).searchParams.get("offset") === "0") metadata++;
        bytes += (await response.body()).length;
    });
    await page.goto(process.argv[2]);
    await page.waitForSelector("body[data-frame]");
    await page.waitForTimeout(3000);
    const frame = Number(await page.locator("body").getAttribute("data-frame"));
    assert.ok(frame > 30 && frame < 600, `completed record plays from beginning: ${frame}`);
    assert.ok(bytes < 2 * 1024 * 1024, `opening/playback fetched ${bytes} bytes`);
    assert.equal(metadata, 1, "complete record metadata is fetched once");
    await page.locator("#scrub").evaluate((e: HTMLInputElement) => {
        e.value = e.max;
        e.dispatchEvent(new Event("input"));
    });
    await page.waitForFunction(
        () =>
            document.body.dataset.frame ===
            (document.querySelector("#scrub") as HTMLInputElement).max,
    );
    assert.ok(bytes < 3 * 1024 * 1024, "seek does not download intervening frames");
    console.log({ bytes, metadata, frame });
} finally {
    await browser.close();
}
