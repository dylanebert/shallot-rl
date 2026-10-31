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
    // After a scene switch on omarchy's display, the cached record's first frame arrives within
    // one replay step and before runApp resolves. Holding page time until the adapter is granted
    // gives every scene load that order.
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
    const posed = () =>
        page.waitForSelector("body[data-frame]", { timeout: 10000 }).catch((error: Error) => {
            throw new Error(`scene never posed: ${[...errors, error.message].join("; ")}`);
        });
    for (const [width, height] of [
        [1600, 1400],
        [390, 844],
    ]) {
        await page.setViewportSize({ width, height });
        await page.goto(url);
        await posed();
        const run = await (await page.request.get(new URL("/run", url).href)).json();
        const metadata = await page.request.get(new URL("/record?length=256", url).href);
        const complete = metadata.headers()["x-record-complete"] !== "false";
        check(
            (await page.locator("#progress").textContent())!.includes(
                complete ? "Finished" : "Training",
            ),
            "run state shown",
        );
        const latest = JSON.parse(run.evaluations.trim().split("\n").at(-1));
        check(
            (await page.locator("#progress").textContent())!.includes(
                `Eval reward / step ${latest.rewardPerStep.toFixed(3)}`,
            ),
            "latest evaluation reward per step leads status",
        );
        if (!complete) {
            const progress = (await page.locator("#progress").textContent())!;
            const metric = JSON.parse(run.metrics.trim().split("\n").at(-1));
            const remaining = Math.max(
                0,
                Math.ceil((metric["training/walltime"] / metric.steps) * (88473600 - metric.steps)),
            );
            check(
                progress.includes(
                    `${new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(metric.steps)} of 88.5M steps`,
                ) &&
                    progress.includes(
                        `${Math.floor(remaining / 60)}m ${remaining % 60}s remaining`,
                    ),
                "schedule progress and remaining time equal recorded walltime projection",
            );
        }
        await page.waitForSelector("#episode-rewards[data-frame]");
        check(
            (await page.locator("#episode-rewards output").count()) === 4,
            "each training world has episode reward",
        );
        const rewardFrame = Number(
            await page.locator("#episode-rewards").getAttribute("data-frame"),
        );
        const {
            frameBytes: trainingFrameBytes,
            parseHeader: trainingHeader,
            HEADER_BYTES: headerBytes,
            readFrame: trainingReadFrame,
        } = await import("../src/record");
        const recordHeader = trainingHeader(await metadata.body());
        const firstFrame = Math.floor(rewardFrame / 480) * 480;
        const recorded = await (
            await page.request.get(
                new URL(
                    `/record?offset=${headerBytes + firstFrame * trainingFrameBytes(recordHeader)}&length=${(rewardFrame - firstFrame + 1) * trainingFrameBytes(recordHeader)}`,
                    url,
                ).href,
            )
        ).body();
        const sums = [0, 0, 0, 0];
        const previousSteps = [0, 0, 0, 0];
        for (let i = 0; i <= rewardFrame - firstFrame; i++) {
            trainingReadFrame(
                recordHeader,
                recorded.subarray(
                    i * trainingFrameBytes(recordHeader),
                    (i + 1) * trainingFrameBytes(recordHeader),
                ),
            ).forEach((world, w) => {
                if (world.episodeStep <= previousSteps[w]) sums[w] = 0;
                sums[w] += world.reward;
                previousSteps[w] = world.episodeStep;
            });
        }
        const displayedRewards = await page
            .locator("#episode-rewards output")
            .evaluateAll((outputs: HTMLOutputElement[]) =>
                outputs.map((output) => Number(output.dataset.reward)),
            );
        // Live can advance while the independent byte request is in flight.
        if (
            Number(await page.locator("#episode-rewards").getAttribute("data-frame")) ===
            rewardFrame
        )
            check(
                JSON.stringify(displayedRewards) ===
                    JSON.stringify(sums.map((sum, w) => sum / previousSteps[w])),
                "each training reward is mean reward per step over its current episode",
            );
        const rewardRow = await page.locator("#episode-rewards").evaluate((host: HTMLElement) => ({
            label: document.querySelector("#reward-label")?.textContent,
            values: [...host.querySelectorAll("output")].every(
                (output) =>
                    /^\d+\.\d{3}$/.test(output.textContent!) &&
                    output.getBoundingClientRect().height <= 28,
            ),
        }));
        check(
            rewardRow.label === "Episode reward / step" && rewardRow.values,
            "quantity named once; values alone under carts without wrapping",
        );
        if (!complete)
            check(
                await page
                    .locator("#progress")
                    .evaluate((output: HTMLElement) => output.getBoundingClientRect().height <= 40),
                "training status at most two lines",
            );
        const moment = await page.locator("body").getAttribute("data-frame");
        check(
            Number(await page.locator(".scene-step").getAttribute("data-step")) ===
                (Math.floor(Number(moment) / 480) + 1) * 983040,
            "marker follows training iteration",
        );
        if (complete) {
            await page.click("#play");
            await page.locator("#scrub").fill("1966080");
            await page.waitForFunction(() => document.body.dataset.frame === "480");
            check(
                (await page.locator("#step-value").textContent()) === "2M",
                "training slider reads environment steps",
            );
        }
        check((await page.locator("#title").textContent()) === run.name, "title names run");
        check(
            (await page.locator("#replay,#training,#source,#live,#worlds").count()) === 0,
            "no duplicate scene actions, source line or per-world debug readouts",
        );
        check(
            await page
                .locator("#checkpoint option")
                .evaluateAll((options: HTMLOptionElement[]) =>
                    options.map((option) => option.value),
                )
                .then(
                    (options: string[]) =>
                        JSON.stringify(options) === JSON.stringify(["", ...run.checkpoints]),
                ),
            "one scene picker includes live and every checkpoint",
        );
        // Collect the new structural failures even on the old page for the red run.
        const modern = (await page.locator("#series").count()) === 1;
        check(modern, "curve has one series picker");
        check((await page.locator("#curves svg").count()) === 1, "only one chart");
        check(
            (await page.locator("#play").isHidden()) === !complete &&
                (await page.locator("#scrub").isHidden()) === !complete,
            "live has no playback or step controls",
        );
        if (!modern) continue;
        check(
            (await page.locator("#series").inputValue()) === series[0][0],
            "reward is default curve",
        );
        for (const [key, title] of series) {
            const updated = page.waitForResponse(
                (r: { url(): string }) => new URL(r.url()).pathname === "/run",
            );
            await page.selectOption("#series", key);
            const selectedRun = await (await updated).json();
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
            const records = selectedRun.metrics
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
        await posed();
        check(
            (await page.locator("#checkpoint").inputValue()) === run.checkpoints.at(-1),
            "picker identifies replay",
        );
        const evaluation = run.evaluations
            .split("\n")
            .filter(Boolean)
            .map((line: string) => JSON.parse(line))
            .find(
                (row: { steps: number }) =>
                    row.steps === Number(run.checkpoints.at(-1).slice(11, -4)),
            );
        check(
            (await page.locator("#checkpoint option:checked").textContent()) ===
                `${new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(evaluation.steps)} steps · ${evaluation.rewardPerStep.toFixed(3)}`,
            "checkpoint option states compact environment steps and evaluation reward",
        );
        check(
            Number(await page.locator(".scene-step").getAttribute("data-step")) ===
                evaluation.steps,
            "checkpoint marker sits at checkpoint step",
        );
        check(
            (await page.locator("#checkpoint-info, #run output:not(#progress)").count()) === 0,
            "checkpoint facts appear once, without a repeated output line",
        );
        check(
            (await page.locator("#progress").textContent())!.includes(
                complete ? "Finished" : "Training",
            ),
            "checkpoint completion does not change training status",
        );
        await page.click("#play");
        await page.locator("#scrub").fill("10");
        await page.waitForFunction(() => document.body.dataset.frame === "10");
        check(
            (await page.locator("#step-value").textContent()) === "11",
            "scrub poses chosen replay step",
        );
        const replayMetadata = await page.request.get(
            new URL(
                `/record?replay=${new URL(page.url()).searchParams.get("replay")}&length=256`,
                url,
            ).href,
        );
        const { frameBytes, parseHeader, HEADER_BYTES, readFrame } = await import("../src/record");
        const header = parseHeader(await replayMetadata.body());
        const lastFrame =
            Math.floor(
                (Number(replayMetadata.headers()["x-record-bytes"]) - HEADER_BYTES) /
                    frameBytes(header),
            ) - 1;
        await page.locator("#scrub").fill(String(lastFrame));
        await page.waitForFunction(
            (last: number) =>
                document.querySelector<HTMLElement>("#episode-rewards")?.dataset.frame ===
                String(last),
            lastFrame,
        );
        const replayBytes = await (
            await page.request.get(
                new URL(`/record?replay=${new URL(page.url()).searchParams.get("replay")}`, url)
                    .href,
            )
        ).body();
        let sum = 0;
        for (let i = 0; i <= lastFrame; i++) {
            const frame = readFrame(
                header,
                replayBytes.subarray(
                    HEADER_BYTES + i * frameBytes(header),
                    HEADER_BYTES + (i + 1) * frameBytes(header),
                ),
            )[0];
            if (frame.episodeStep === 1) sum = 0;
            sum += frame.reward;
        }
        check(
            (await page.locator("#closing-reward").textContent()) ===
                `Replay reward / step ${(sum / (lastFrame + 1)).toFixed(3)} · Evaluation ${evaluation.rewardPerStep.toFixed(3)}`,
            "replay ends beside checkpoint evaluation mean with summed episode reward",
        );
        check(
            Number(await page.locator("#episode-rewards output").getAttribute("data-reward")) ===
                sum / (lastFrame + 1),
            "replay scene uses mean reward per step",
        );
        check(
            (await page.locator("#episode-rewards").isHidden()) &&
                (await page.locator("#closing-reward").isVisible()),
            "replay closing reward appears once",
        );
        for (const replay of [true, false]) {
            if (!replay) {
                await page.selectOption("#checkpoint", "");
                await page.waitForFunction(
                    () => !new URL(location.href).searchParams.has("replay"),
                );
                await posed();
                const response = await page.request.get(new URL("/record?length=256", url).href);
                const bytes = await response.body();
                const { frameBytes, parseHeader, HEADER_BYTES } = await import("../src/record");
                const latest =
                    Math.floor(
                        (Number(response.headers()["x-record-bytes"]) - HEADER_BYTES) /
                            frameBytes(parseHeader(bytes)),
                    ) - 1;
                if (!complete)
                    await page.waitForFunction(
                        (latest: number) => Number(document.body.dataset.frame) >= latest,
                        latest,
                    );
                check(
                    complete ||
                        Number(await page.locator("body").getAttribute("data-frame")) >= latest,
                    "live follows newest recorded frame",
                );
            }
            await page.evaluate(() => document.fonts.ready);
            const geometry = await page.evaluate(() => {
                const scene = document.querySelector("#framing")!.getBoundingClientRect();
                const panel = document.querySelector("aside")!;
                const box = panel.getBoundingClientRect();
                const canvas = document.querySelector("canvas")!.getBoundingClientRect();
                const svg = document.querySelector("svg")!;
                const plot = svg.getBoundingClientRect();
                const select = document.querySelector<HTMLSelectElement>("#checkpoint")!;
                const style = getComputedStyle(select);
                const measure = document.createElement("span");
                measure.style.font = style.font;
                measure.style.whiteSpace = "pre";
                document.body.append(measure);
                // Keep 24px clear for the native select arrow as well as authored padding.
                const fieldWidth =
                    select.clientWidth -
                    parseFloat(style.paddingLeft) -
                    parseFloat(style.paddingRight) -
                    24;
                const optionsFit = [...select.options].every((option) => {
                    measure.textContent = option.text;
                    return measure.getBoundingClientRect().width <= fieldWidth;
                });
                measure.remove();
                return {
                    optionsFit,
                    slider: (() => {
                        const input = document.querySelector<HTMLInputElement>("#scrub")!;
                        if (!input.getBoundingClientRect().height) return true;
                        const track = input.getBoundingClientRect();
                        const output = document
                            .querySelector("#step-value")!
                            .getBoundingClientRect();
                        const slider = input.parentElement!;
                        const thumb = [...document.styleSheets]
                            .flatMap((sheet) => [...sheet.cssRules])
                            .find(
                                (rule) =>
                                    rule instanceof CSSStyleRule &&
                                    rule.selectorText.includes("::-webkit-slider-thumb") &&
                                    rule.style.height !== "",
                            ) as CSSStyleRule;
                        const trackRule = [...document.styleSheets]
                            .flatMap((sheet) => [...sheet.cssRules])
                            .find(
                                (rule) =>
                                    rule instanceof CSSStyleRule &&
                                    rule.selectorText.includes("::-webkit-slider-runnable-track"),
                            ) as CSSStyleRule | undefined;
                        const trackHeight = trackRule
                            ? parseFloat(trackRule.style.height)
                            : track.height;
                        const thumbTop =
                            track.y +
                            (track.height - trackHeight) / 2 +
                            (parseFloat(thumb.style.marginTop) || 0);
                        return (
                            thumbTop >= track.top &&
                            thumbTop + parseFloat(thumb.style.height) <= track.bottom &&
                            Math.abs(track.y + track.height / 2 - output.y - output.height / 2) <
                                1 &&
                            getComputedStyle(slider).gridTemplateColumns.split(" ")[1] === "48px" &&
                            getComputedStyle(document.querySelector("#step-value")!).textAlign ===
                                "right"
                        );
                    })(),
                    fixedField:
                        box.width === Math.min(360, innerWidth - 32) &&
                        getComputedStyle(select.parentElement!).gridTemplateColumns.split(
                            " ",
                        )[0] === "144px",
                    separate: scene.right <= box.left || scene.top >= box.bottom,
                    canvas:
                        canvas.left === 0 &&
                        canvas.top === 0 &&
                        canvas.width === innerWidth &&
                        canvas.height === innerHeight,
                    visible: scene.height > 0 && scene.width > 0,
                    centered:
                        Math.abs(scene.x + scene.width / 2 - innerWidth / 2) < 1 &&
                        Math.abs(scene.y + scene.height / 2 - innerHeight / 2) < 1,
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
            if (process.env.CAPTURE_DIR)
                await page.screenshot({
                    path: `${process.env.CAPTURE_DIR}/${replay ? "checkpoint" : "live"}${width === 390 ? "-phone" : ""}.png`,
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
