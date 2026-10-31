import { runApp } from "@dylanebert/shallot";
import { readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { drawCurves, series } from "./curves";
import { Playback } from "./playback";
import { RecordSource } from "./record-source";

const replay = new URL(location.href).searchParams.get("replay");
const params = new URL(location.href).searchParams;
const checkpointSelect = document.querySelector<HTMLSelectElement>("#checkpoint")!;
const seriesSelect = document.querySelector<HTMLSelectElement>("#series")!;
seriesSelect.replaceChildren(
    ...series.map(
        ([key, title]) => new Option(key.startsWith("eval/") ? "Eval reward / step" : title, key),
    ),
);
seriesSelect.onchange = () => void updateRun();
checkpointSelect.onchange = async () => {
    if (!checkpointSelect.value) {
        location.search = "";
        return;
    }
    const checkpoint = checkpointSelect.value;
    checkpointSelect.disabled = true;
    status.hidden = false;
    status.value = "Recording standard physics…";
    try {
        const response = await fetch("/replay", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ checkpoint, seed: 0 }),
        });
        if (!response.ok) throw new Error(await response.text());
        const { id } = await response.json();
        location.search = new URLSearchParams({
            replay: id,
            checkpoint,
        }).toString();
    } catch (error) {
        status.value = String(error);
        checkpointSelect.disabled = false;
    }
};
let runComplete = false;
async function updateRun() {
    const response = await fetch("/run", { cache: "no-store" });
    const run = await response.json();
    document.querySelector<HTMLElement>("#run")!.hidden = !run;
    if (!run) {
        runComplete = true;
        return;
    }
    runComplete = run.complete;
    document.querySelector<HTMLElement>("#title")!.textContent = run.name;
    const metrics = run.metrics
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line: string) => JSON.parse(line));
    const steps = metrics.at(-1)?.steps ?? 0;
    document.querySelector<HTMLOutputElement>("#progress")!.value =
        `${runComplete ? "Finished" : "Training"} · ${steps.toLocaleString("en-US")} environment steps`;
    const evaluations = run.evaluations
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line: string) => JSON.parse(line));
    const evaluation = evaluations.find(
        (row: { steps: number }) => row.steps === Number(params.get("checkpoint")?.slice(11, -4)),
    );
    const checkpointInfo = document.querySelector<HTMLOutputElement>("#checkpoint-info")!;
    checkpointInfo.hidden = !replay;
    checkpointInfo.value = evaluation
        ? `${evaluation.steps.toLocaleString("en-US")} environment steps · eval reward / step ${evaluation.rewardPerStep.toFixed(3)}`
        : "Evaluation unavailable";
    drawCurves(
        run.metrics,
        run.evaluations,
        document.querySelector<HTMLElement>("#curves")!,
        seriesSelect.value,
    );
    const previous = checkpointSelect.disabled
        ? checkpointSelect.value
        : params.get("checkpoint") || "";
    if (
        Array.from(checkpointSelect.options, (option) => option.value).join("\n") !==
        ["", ...run.checkpoints].join("\n")
    ) {
        checkpointSelect.replaceChildren(
            new Option(runComplete ? "Recorded training worlds" : "Live training worlds", ""),
            ...run.checkpoints.map((name: string) => {
                const steps = Number(name.slice(11, -4));
                const evaluation = evaluations.find(
                    (row: { steps: number }) => row.steps === steps,
                );
                return new Option(
                    `${steps.toLocaleString("en-US")} steps · reward ${evaluation ? evaluation.rewardPerStep.toFixed(3) : "unavailable"}`,
                    name,
                );
            }),
        );
    }
    checkpointSelect.options[0].textContent = runComplete
        ? "Recorded training worlds"
        : "Live training worlds";
    checkpointSelect.value = previous;
}

const status = document.querySelector<HTMLOutputElement>("#status")!;
const scrub = document.querySelector<HTMLInputElement>("#scrub")!;
const play = document.querySelector<HTMLButtonElement>("#play")!;
document.querySelector<HTMLElement>("#transport")!.hidden = !replay;
const record = new RecordSource(`/record?${replay ? `replay=${encodeURIComponent(replay)}` : ""}`);
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
const playback = new Playback();
let last = performance.now();
async function poll(): Promise<void> {
    await record.refresh();
    if (!scene) {
        scene = new ReplayScene(record.header.worlds);
        app = await runApp({ plugins: [scene.plugin] });
        const canvas = document.querySelector<HTMLCanvasElement>("#canvas")!;
        const framing = document.querySelector<HTMLElement>("#framing")!;
        const resize = new ResizeObserver(() => {
            const region = framing.getBoundingClientRect();
            scene.resize(app.world, canvas.clientWidth, canvas.clientHeight, {
                x: region.x,
                y: region.y,
                width: region.width,
                height: region.height,
            });
        });
        resize.observe(canvas);
        resize.observe(framing);
    }
    scrub.max = String(Math.max(0, record.length - 1));
    playback.update(record.length, !record.complete);
    if (!replay && !record.complete) playback.live();
    document.querySelector<HTMLElement>("#transport")!.hidden = !replay && !record.complete;
    await record.load(playback.index);
}
play.onclick = () => {
    playback.playing = !playback.playing;
};
scrub.oninput = () => {
    playback.scrub(Number(scrub.value));
    show();
};
for (const control of document.querySelectorAll<HTMLElement>("button,input,select,summary")) {
    control.tabIndex = -1;
    control.addEventListener("pointerup", () => control.blur());
}
function show(): void {
    if (!scene || !record.length) return;
    const index = playback.index;
    const bytes = record.frame(index);
    if (!bytes) {
        void record.load(index).catch(showError);
        return;
    }
    if (playback.playing) void record.load(index + 60).catch(showError);
    const frame = readFrame(record.header, bytes);
    scene.pose(app.world, frame);
    status.hidden = true;
    play.textContent = playback.playing ? "Pause" : "Play";
    scrub.value = String(index);
    document.querySelector<HTMLOutputElement>("#step-value")!.value = String(index + 1);
    document.body.dataset.frame = String(index);
}
function tick(now: number): void {
    if (record.length && scene) {
        if (playback.playing && now - last >= 1000 / record.header.hz) {
            const advance = Math.floor(((now - last) * record.header.hz) / 1000);
            playback.advance(advance);
            last += (advance * 1000) / record.header.hz;
        }
        if (!playback.playing) last = now;
        show();
    }
    requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
function showError(error: unknown): void {
    status.hidden = false;
    status.value = String(error);
}
async function follow(): Promise<void> {
    try {
        await poll();
        await updateRun();
    } catch (error) {
        showError(error);
    }
    if (!record.complete || !runComplete) setTimeout(follow, 250);
}
void follow();
