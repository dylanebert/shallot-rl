import { runApp } from "@dylanebert/shallot";
import { type RecordedWorld, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { series, trainingPoints } from "./curves";
import {
    environmentStep,
    episodeRewards,
    FRAMES_PER_ITERATION,
    SCHEDULE_STEPS,
    STEPS_PER_ITERATION,
} from "./frame-info";
import { Playback } from "./playback";
import { RecordSource } from "./record-source";

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URL(location.href).searchParams;
const replay = params.get("replay");
const checkpoint = params.get("checkpoint") || "";
const compact = (n: number) =>
    new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(n);
const loss = el<HTMLSelectElement>("series");
loss.replaceChildren(...series.slice(1).map(([key, title]) => new Option(title, key)));
let run: any;
let runComplete = false;
let shownStep = 0;
let end = 1;
let evaluationMean: number | undefined;
const status = el<HTMLOutputElement>("status");
const play = el<HTMLButtonElement>("play");
const record = new RecordSource(`/record?${replay ? `replay=${encodeURIComponent(replay)}` : ""}`);
const playback = new Playback();
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
let last = performance.now();
function chrome(control: HTMLElement) {
    control.tabIndex = -1;
    control.addEventListener("pointerup", () => control.blur());
    control.addEventListener("focus", () => control.blur());
}
for (const control of document.querySelectorAll<HTMLElement>("button,select")) chrome(control);
async function selectScene(name: string) {
    if (!name) {
        location.search = "";
        return;
    }
    for (const button of el("scenes").querySelectorAll("button")) button.disabled = true;
    status.hidden = false;
    status.value = "Recording standard physics…";
    try {
        const response = await fetch("/replay", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ checkpoint: name, seed: 0 }),
        });
        if (!response.ok) throw new Error(await response.text());
        const { id } = await response.json();
        location.search = new URLSearchParams({ replay: id, checkpoint: name }).toString();
    } catch (error) {
        showError(error);
    }
}
async function updateRun() {
    run = await (await fetch("/run", { cache: "no-store" })).json();
    if (!run) {
        runComplete = true;
        return;
    }
    runComplete = run.complete;
    el("title").textContent = run.name;
    const rows = (text: string) =>
        text
            .trim()
            .split("\n")
            .filter(Boolean)
            .map((line) => JSON.parse(line));
    const metrics = rows(run.metrics);
    const evaluations = rows(run.evaluations);
    const steps = metrics.at(-1)?.steps ?? 0;
    const latest = evaluations.at(-1);
    evaluationMean = evaluations.find(
        (row) => row.steps === Number(checkpoint.slice(11, -4)),
    )?.rewardPerStep;
    const remaining = steps
        ? Math.max(
              0,
              Math.ceil((metrics.at(-1)["training/walltime"] / steps) * (SCHEDULE_STEPS - steps)),
          )
        : null;
    el<HTMLOutputElement>("progress").value =
        `${runComplete ? "Finished" : "Training"}\nEval reward / step ${latest ? latest.rewardPerStep.toFixed(3) : "pending"}` +
        (runComplete
            ? ""
            : `\n${compact(steps)} of ${compact(SCHEDULE_STEPS)} steps\n${remaining === null ? "Estimating time remaining" : `${Math.floor(remaining / 60)}m ${remaining % 60}s remaining`}`);
    const names = ["", ...run.checkpoints];
    const host = el("scenes");
    if (host.dataset.names !== names.join(",")) {
        host.dataset.names = names.join(",");
        host.replaceChildren(
            ...names.map((name) => {
                const button = document.createElement("button");
                button.dataset.scene = name;
                button.setAttribute("aria-pressed", String(name === checkpoint));
                if (!name) button.textContent = "Training worlds";
                else {
                    const step = Number(name.slice(11, -4));
                    const evaluation = evaluations.find((row) => row.steps === step);
                    const label = document.createElement("span");
                    label.textContent = compact(step);
                    const value = document.createElement("span");
                    value.className = "number";
                    value.textContent = evaluation?.rewardPerStep.toFixed(3) ?? "pending";
                    button.append(label, value);
                }
                button.onclick = () => void selectScene(name);
                chrome(button);
                return button;
            }),
        );
    }
    drawTimeline();
}
function drawLane(id: string, points: [number, number][], rangeId: string) {
    const svg = document.getElementById(id)!;
    svg.setAttribute("viewBox", "0 0 1000 100");
    const values = points.map((p) => p[1]);
    const min = Math.min(...values),
        max = Math.max(...values);
    const logarithmic = min > 0 && max / min >= 100;
    const transform = (n: number) => (logarithmic ? Math.log10(n) : n);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    path.setAttribute(
        "points",
        points
            .map(
                ([x, y]) =>
                    `${(x / end) * 1000},${90 - ((transform(y) - transform(min)) / (transform(max) - transform(min) || 1)) * 80}`,
            )
            .join(" "),
    );
    svg.replaceChildren(path);
    if (points.length === 1) {
        const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        dot.setAttribute("cx", String((points[0][0] / end) * 1000));
        dot.setAttribute("cy", "50");
        dot.setAttribute("r", "3");
        dot.setAttribute("fill", "var(--gold)");
        svg.append(dot);
    }
    el(rangeId).textContent = values.length
        ? `${min.toPrecision(3)} — ${max.toPrecision(3)}${logarithmic ? " · log" : ""}`
        : "No measurements";
}
function drawTimeline() {
    if (!run) return;
    end = replay
        ? Math.max(1, record.length - 1)
        : Math.max(
              1,
              ...trainingPoints(run.metrics, run.evaluations, loss.value).map((p) => p[0]),
              environmentStep(Math.max(0, record.length - 1)),
          );
    el("axis-label").textContent = replay ? "Episode steps" : "Environment steps";
    // A replay's reward lane is populated from its recorded episode, not the run's evaluation curve.
    drawLane(
        "reward-curve",
        replay ? replayRewards : trainingPoints(run.metrics, run.evaluations, series[0][0]),
        "reward-range",
    );
    drawLane(
        "loss-curve",
        replay ? [] : trainingPoints(run.metrics, run.evaluations, loss.value),
        "loss-range",
    );
    loss.closest<HTMLElement>(".lane")!.hidden = !!replay;
    el("timeline").classList.toggle("replay", !!replay);
    const magnitude = 10 ** Math.floor(Math.log10(end / 5));
    const interval = Math.max(1, [1, 2, 5, 10].find((n) => n * magnitude >= end / 5)! * magnitude);
    const ticks = [];
    for (let step = 0; step <= end; step += interval) {
        const span = document.createElement("span");
        span.dataset.step = String(step);
        span.textContent = replay ? String(step) : compact(step);
        span.style.left = `${(step / end) * 100}%`;
        ticks.push(span);
    }
    el("ruler").replaceChildren(...ticks);
    el("checkpoints").replaceChildren(
        ...(replay ? [] : run.checkpoints).map((name: string) => {
            const mark = document.createElement("span");
            mark.className = "checkpoint-mark";
            mark.style.left = `${(Number(name.slice(11, -4)) / end) * 100}%`;
            return mark;
        }),
    );
    markStep();
}
loss.onchange = drawTimeline;
const replayRewards: [number, number][] = [];
async function poll() {
    await record.refresh();
    if (!scene) {
        const next = new ReplayScene(record.header.worlds);
        app = await runApp({ plugins: [next.plugin] });
        scene = next;
        const canvas = el<HTMLCanvasElement>("canvas");
        const resize = () => {
            scene.resize(app.world, canvas.clientWidth, canvas.clientHeight);
            const host = el("episode-rewards");
            const columns = scene.worlds === 1 ? 1 : Math.ceil(Math.sqrt(scene.worlds));
            host.style.gridTemplateColumns = `repeat(${columns},1fr)`;
            host.style.gridTemplateRows = `repeat(${Math.ceil(scene.worlds / columns)},1fr)`;
            host.dataset.tiles = JSON.stringify(scene.tiles);
        };
        new ResizeObserver(resize).observe(canvas);
        resize();
        if (replay) {
            const frames: RecordedWorld[][] = [];
            for (let i = 0; i < record.length; i++) {
                await record.load(i);
                const bytes = record.frame(i);
                if (bytes) frames.push(readFrame(record.header, bytes));
            }
            for (let i = 0; i < frames.length; i++)
                replayRewards.push([
                    i,
                    episodeRewards(frames.slice(0, i + 1))[0] / frames[i][0].episodeStep,
                ]);
        }
    }
    playback.update(record.length, !record.complete);
    if (!replay && !record.complete && following) playback.live();
    await record.load(playback.index);
}
let following = true;
play.onclick = () => {
    following = false;
    playback.playing = !playback.playing;
};
function scrub(index: number) {
    following = false;
    playback.scrub(Math.max(0, Math.min(record.length - 1, index)));
    show();
}
el("start").onclick = () => scrub(0);
el("end").onclick = () => scrub(record.length - 1);
el("back").onclick = () => scrub(playback.index - 1);
el("forward").onclick = () => scrub(playback.index + 1);
for (const id of ["reward-track", "loss-track"]) {
    const track = el(id);
    const at = (event: PointerEvent) => {
        const bounds = track.getBoundingClientRect();
        const position =
            Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)) * end;
        scrub(
            replay
                ? Math.round(position)
                : (Math.round(position / STEPS_PER_ITERATION) - 1) * FRAMES_PER_ITERATION,
        );
    };
    track.onpointerdown = (event) => {
        track.setPointerCapture(event.pointerId);
        at(event);
    };
    track.onpointermove = (event) => {
        if (track.hasPointerCapture(event.pointerId)) at(event);
    };
    track.onpointerup = (event) => track.releasePointerCapture(event.pointerId);
}
function markStep() {
    const position = replay ? playback.index : shownStep;
    for (const id of ["reward-track", "loss-track"]) {
        const track = el(id);
        let marker = track.querySelector<HTMLElement>(".playhead");
        if (!marker) {
            marker = document.createElement("div");
            marker.className = "playhead";
            track.append(marker);
        }
        marker.style.left = `${(position / end) * 100}%`;
        marker.dataset.step = String(position);
        marker.dataset.environmentStep = String(shownStep);
    }
    el<HTMLOutputElement>("position").value = `${compact(position)} / ${compact(end)}`;
}
function show() {
    if (!scene || !record.length) return;
    const index = playback.index;
    const bytes = record.frame(index);
    if (!bytes) {
        void record.load(index).catch(showError);
        return;
    }
    if (playback.playing) void record.load(index + 60).catch(showError);
    scene.pose(app.world, readFrame(record.header, bytes));
    status.hidden = true;
    play.textContent = playback.playing ? "Pause" : "Play";
    shownStep = replay ? Number(checkpoint.slice(11, -4)) || 0 : environmentStep(index);
    document.body.dataset.environmentStep = String(shownStep);
    markStep();
    void showRewards(index).catch(showError);
    document.body.dataset.frame = String(index);
}
let rewardIndex = -1;
let rewardsBusy = false;
async function showRewards(index: number) {
    if (rewardIndex === index || rewardsBusy) return;
    rewardsBusy = true;
    try {
        const frames: RecordedWorld[][] = [];
        const first = replay ? 0 : Math.floor(index / FRAMES_PER_ITERATION) * FRAMES_PER_ITERATION;
        for (let i = first; i <= index; i++) {
            await record.load(i);
            const bytes = record.frame(i);
            if (!bytes) return;
            frames.push(readFrame(record.header, bytes));
        }
        const rewards = episodeRewards(frames).map((sum, w) => sum / frames.at(-1)![w].episodeStep);
        const host = el("episode-rewards");
        host.replaceChildren(
            ...rewards.map((reward, w) => {
                const output = document.createElement("output");
                output.dataset.reward = String(reward);
                const label = document.createElement("small");
                label.textContent = replay
                    ? "Replay · reward / step"
                    : `World ${w + 1} · reward / step`;
                output.append(label, reward.toFixed(3));
                if (replay && index === record.length - 1)
                    output.append(` · Evaluation ${evaluationMean?.toFixed(3) ?? "pending"}`);
                return output;
            }),
        );
        host.dataset.frame = String(index);
        rewardIndex = index;
    } finally {
        rewardsBusy = false;
    }
}
function tick(now: number) {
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
function showError(error: unknown) {
    status.hidden = false;
    status.value = String(error);
}
async function follow() {
    try {
        await poll();
        await updateRun();
    } catch (error) {
        showError(error);
    }
    if (!record.complete || !runComplete) setTimeout(follow, 250);
}
void follow();
