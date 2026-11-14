// Against the static humanoid-view.ts fixture at argv[2]. PLAYWRIGHT_MODULE is an existing install.
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE!);
const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
try {
    const page = await browser.newPage({
        viewport: { width: 800, height: 400 },
        deviceScaleFactor: 1,
    });
    const errors: string[] = [];
    page.on("pageerror", (error: Error) => errors.push(String(error)));
    const settle = () =>
        page.evaluate(async () => {
            for (let i = 0; i < 8; i++) await new Promise(requestAnimationFrame);
        });
    const load = async () => {
        await page.goto(process.argv[2]);
        await page.waitForFunction(() => "viewTest" in window);
        await settle();
    };
    const left = () => page.screenshot({ clip: { x: 0, y: 0, width: 400, height: 400 } });
    const right = () => page.screenshot({ clip: { x: 400, y: 0, width: 400, height: 400 } });
    await load();
    const beforeLeft = await left(),
        beforeRight = await right();
    await page.evaluate(() => (window as any).viewTest.stretch());
    await settle();
    assert.ok(
        !beforeLeft.equals(await left()),
        "the stretched body must actually draw in its own tile",
    );
    assert.ok(
        beforeRight.equals(await right()),
        "body extending beyond its viewport must not draw outside its tile",
    );
    console.log(
        "Browser: stretched body draws in tile 0; tile 1 pixels exactly unchanged (viewport clips)",
    );
    await load();
    const isolated = await right();
    await page.evaluate(() => (window as any).viewTest.overlap());
    await settle();
    const overlapped = await right();
    const maxDifference = await page.evaluate(
        async ({ a, b }: { a: string; b: string }) => {
            const pixels = async (base64: string) => {
                const image = new Image();
                image.src = `data:image/png;base64,${base64}`;
                await image.decode();
                const canvas = document.createElement("canvas");
                canvas.width = image.width;
                canvas.height = image.height;
                const context = canvas.getContext("2d")!;
                context.drawImage(image, 0, 0);
                return context.getImageData(0, 0, image.width, image.height).data;
            };
            const x = await pixels(a),
                y = await pixels(b);
            return x.reduce((max, v, i) => Math.max(max, Math.abs(v - y[i])), 0);
        },
        { a: isolated.toString("base64"), b: overlapped.toString("base64") },
    );
    // Repacking the shared point-shadow atlas can round a few edge pixels differently.
    assert.ok(
        maxDifference <= 2,
        `another world's body must not draw in this tile when scene positions overlap (max channel difference ${maxDifference})`,
    );
    console.log(
        "Browser: move world 0 by 20 m into world 1; tile 1 pixels unchanged within 2/255 shadow-atlas rounding (world isolation)",
    );
    assert.deepEqual(errors, []);
} finally {
    await browser.close();
}
