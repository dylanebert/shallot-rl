import { runApp } from "@dylanebert/shallot";
import { readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { drawCurves, series } from "./curves";
import {
    environmentStep,
    episodeRewards,
    FRAMES_PER_ITERATION,
    SCHEDULE_STEPS,
    STEPS_PER_ITERATION,
} from "./frame-info";
import { Playback } from "./playback";
import { RecordSource } from "./record-source";

const replay = new URL(location.href).searchParams.get("replay");
const params = new URL(location.href).searchParams;
const checkpointSelect = document.querySelector<HTMLSelectElement>("#checkpoint")!;
const seriesSelect = document.querySelector<HTMLSelectElement>("#series")!;
const compactSteps = new Intl.NumberFormat("en-US", {
    notation: "compact",
    maximumFractionDigits: 1,
});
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
let evaluationMean: number | undefined;
let shownStep = 0;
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
    const evaluations = run.evaluations
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line: string) => JSON.parse(line));
    const latest = evaluations.at(-1);
    const checkpointStep = Number(params.get("checkpoint")?.slice(11, -4));
    evaluationMean = evaluations.find(
        (row: { steps: number }) => row.steps === checkpointStep,
    )?.rewardPerStep;
    const remaining = steps
        ? Math.max(
              0,
              Math.ceil((metrics.at(-1)["training/walltime"] / steps) * (SCHEDULE_STEPS - steps)),
          )
        : null;
    document.querySelector<HTMLOutputElement>("#progress")!.value =
        `${runComplete ? "Finished" : "Training"} · Eval reward / step ${latest ? latest.rewardPerStep.toFixed(3) : "pending"}` +
        (runComplete
            ? ""
            : `\n${compactSteps.format(steps)} of ${compactSteps.format(SCHEDULE_STEPS)} steps · ${remaining === null ? "Estimating time remaining" : `${Math.floor(remaining / 60)}m ${remaining % 60}s remaining`}`);
    drawCurves(
        run.metrics,
        run.evaluations,
        document.querySelector<HTMLElement>("#curves")!,
        seriesSelect.value,
    );
    markStep();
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
                    `${compactSteps.format(steps)} steps · ${evaluation ? evaluation.rewardPerStep.toFixed(3) : "n/a"}`,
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
document.querySelector("#step-label")!.textContent = replay ? "Replay step" : "Environment step";
document.querySelector<HTMLElement>("#transport")!.hidden = !replay;
const record = new RecordSource(`/record?${replay ? `replay=${encodeURIComponent(replay)}` : ""}`);
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
const playback = new Playback();
let last = performance.now();
async function poll(): Promise<void> {
    await record.refresh();
    if (!scene) {
        // `tick` poses once `scene` is set, so publish it only with its app.
        const next = new ReplayScene(record.header.worlds);
        app = await runApp({ plugins: [next.plugin] });
        scene = next;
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
    scrub.min = replay ? "0" : String(STEPS_PER_ITERATION);
    scrub.step = replay ? "1" : String(STEPS_PER_ITERATION);
    scrub.max = String(
        replay ? Math.max(0, record.length - 1) : environmentStep(Math.max(0, record.length - 1)),
    );
    playback.update(record.length, !record.complete);
    if (!replay && !record.complete) playback.live();
    document.querySelector<HTMLElement>("#transport")!.hidden = !replay && !record.complete;
    await record.load(playback.index);
}
play.onclick = () => {
    playback.playing = !playback.playing;
};
scrub.oninput = () => {
    playback.scrub(
        replay
            ? Number(scrub.value)
            : Math.min(
                  record.length - 1,
                  (Number(scrub.value) / STEPS_PER_ITERATION - 1) * FRAMES_PER_ITERATION,
              ),
    );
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
    shownStep = replay
        ? Number(params.get("checkpoint")?.slice(11, -4)) || 0
        : environmentStep(index);
    markStep();
    scrub.value = String(replay ? index : shownStep);
    document.querySelector<HTMLOutputElement>("#step-value")!.value = replay
        ? String(index + 1)
        : compactSteps.format(shownStep);
    void showRewards(index).catch(showError);
    document.body.dataset.frame = String(index);
}
function markStep(): void {
    const svg = document.querySelector<SVGElement>("#curves svg");
    if (!svg) return;
    let marker = svg.querySelector<SVGLineElement>(".scene-step");
    if (!marker) {
        marker = document.createElementNS(svg.namespaceURI, "line") as SVGLineElement;
        marker.classList.add("scene-step");
        marker.setAttribute("y1", "20");
        marker.setAttribute("y2", "92");
        svg.append(marker);
    }
    const x = String(72 + (shownStep / Number(svg.dataset.end)) * 240);
    marker.setAttribute("x1", x);
    marker.setAttribute("x2", x);
    marker.dataset.step = String(shownStep);
}
let rewardIndex = -1;
let rewardsBusy = false;
async function showRewards(index: number): Promise<void> {
    if (rewardIndex === index || rewardsBusy) return;
    rewardsBusy = true;
    try {
        const frames = [];
        const first = replay ? 0 : Math.floor(index / FRAMES_PER_ITERATION) * FRAMES_PER_ITERATION;
        for (let i = first; i <= index; i++) {
            await record.load(i);
            const bytes = record.frame(i);
            if (!bytes) return;
            frames.push(readFrame(record.header, bytes));
        }
        const rewards = episodeRewards(frames).map((sum, w) => sum / frames.at(-1)![w].episodeStep);
        const host = document.querySelector<HTMLElement>("#episode-rewards")!;
        host.style.gridTemplateColumns = `repeat(${rewards.length}, 1fr)`;
        host.replaceChildren(
            ...rewards.map((reward) => {
                const output = document.createElement("output");
                output.dataset.reward = String(reward);
                output.textContent = reward.toFixed(3);
                return output;
            }),
        );
        const closing = document.querySelector<HTMLOutputElement>("#closing-reward")!;
        closing.hidden = !replay || index !== record.length - 1;
        host.hidden = !closing.hidden;
        document.querySelector<HTMLElement>("#reward-label")!.hidden = !closing.hidden;
        closing.value = `Replay reward / step ${rewards[0].toFixed(3)} · Evaluation ${evaluationMean?.toFixed(3) ?? "pending"}`;
        rewardIndex = index;
        host.dataset.frame = String(index);
    } finally {
        rewardsBusy = false;
    }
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
