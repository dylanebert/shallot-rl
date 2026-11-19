import { runApp } from "@dylanebert/shallot";
import { readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { series, trainingPoints } from "./curves";
import { environmentStep, frameAtStep, SCHEDULE_STEPS, taskTitle } from "./frame-info";
import { Playback } from "./playback";
import { RecordSource } from "./record-source";

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URL(location.href).searchParams;
const replay = params.get("replay");
const checkpoint = params.get("checkpoint") || "";
const compact = (n: number) =>
    new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(n);
const play = el<HTMLButtonElement>("play");
const readout = el<HTMLOutputElement>("readout");
const track = el("reward-track");
const record = new RecordSource(`/record?${replay ? `replay=${encodeURIComponent(replay)}` : ""}`);
const playback = new Playback();
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
let run: any;
let end = 1;
let shownStep = 0;
let following = !params.has("step");
const commands: HTMLElement[] = [];
const stepsPerFrame = () => record.header?.stepsPerFrame ?? environmentStep(0);
let last = performance.now();
function chrome(control: HTMLElement) {
    control.tabIndex = -1;
    control.addEventListener("pointerup", () => control.blur());
    control.addEventListener("focus", () => control.blur());
}
chrome(play);
async function selectCheckpoint(name: string) {
    for (const button of document.querySelectorAll("button")) button.disabled = true;
    try {
        const response = await fetch("/replay", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ checkpoint: name, seed: record.header.seed }),
        });
        if (!response.ok) throw new Error(await response.text());
        const { id } = await response.json();
        location.search = new URLSearchParams({ replay: id, checkpoint: name }).toString();
    } catch (error) {
        showError(error);
    }
}
const rows = (text: string) =>
    text
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line) => JSON.parse(line));
async function updateRun() {
    run = await (await fetch("/run", { cache: "no-store" })).json();
    if (!run && !scene.go1) return;
    const points = run ? trainingPoints(run.metrics, run.evaluations, series[0][0]) : [];
    const checkpoints: string[] = run?.checkpoints ?? [];
    end = Math.max(
        1,
        ...points.map((p) => p[0]),
        ...checkpoints.map((name) => Number(name.slice(11, -4))),
        replay ? 0 : Math.max(1, record.length) * stepsPerFrame(),
    );
    const values = points.map((p) => p[1]);
    const min = Math.min(...values),
        max = Math.max(...values);
    const svg = document.getElementById("reward-curve")!;
    svg.setAttribute("viewBox", "0 0 1000 100");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    path.setAttribute(
        "points",
        points
            .map(([x, y]) => `${(x / end) * 1000},${100 - ((y - min) / (max - min || 1)) * 100}`)
            .join(" "),
    );
    svg.replaceChildren(path);
    if (points.length === 1) {
        const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        dot.setAttribute("cx", String((points[0][0] / end) * 1000));
        dot.setAttribute("cy", "100");
        dot.setAttribute("r", "3");
        dot.setAttribute("fill", "var(--gold)");
        svg.append(dot);
    }
    const ruler = document.createElement("div");
    ruler.className = "timeline-ruler";
    track.querySelectorAll(".timeline-ruler, .timeline-grid-line").forEach((node) => {
        node.remove();
    });
    const rough = end / 8;
    const power = 10 ** Math.floor(Math.log10(rough));
    const interval = [1, 2, 5, 10].find((n) => n * power >= rough)! * power;
    for (let step = 0; step <= end; step += interval / 4) {
        const major = Math.round(step / (interval / 4)) % 4 === 0;
        const tick = document.createElement("span");
        tick.className = "timeline-tick";
        tick.dataset.tickLevel = major ? "major" : "minor";
        tick.style.left = `calc(24px + (100% - 48px) * ${step / end})`;
        if (major) {
            const label = document.createElement("span");
            label.className = "timeline-tick-label";
            label.textContent = compact(step);
            tick.append(label);
        }
        ruler.append(tick);
        const grid = document.createElement("span");
        grid.className = "timeline-grid-line";
        grid.style.left = tick.style.left;
        track.insertBefore(grid, svg);
    }
    track.prepend(ruler);
    el("checkpoints").replaceChildren(
        ...checkpoints.flatMap((name) => {
            const step = Number(name.slice(11, -4));
            const point = points.find(([x]) => x === step);
            if (!point) return [];
            const mark = document.createElement("button");
            mark.className = "checkpoint-mark";
            mark.dataset.checkpoint = name;
            mark.setAttribute(
                "aria-label",
                `Replay checkpoint at ${Number(name.slice(11, -4))} environment steps`,
            );
            mark.setAttribute("aria-pressed", String(name === checkpoint));
            const y = 100 - ((point[1] - min) / (max - min || 1)) * 100;
            mark.style.left = `calc(24px + (100% - 48px) * ${step / end})`;
            mark.style.top = `calc(54px + (100% - 78px) * ${y / 100})`;
            mark.onpointerdown = (event) => event.stopPropagation();
            mark.onclick = () => void selectCheckpoint(name);
            chrome(mark);
            return [mark];
        }),
    );
    markStep();
}
function markStep() {
    const marker = track.querySelector<HTMLElement>(".playhead")!;
    marker.style.left = `calc(24px + (100% - 48px) * ${shownStep / end})`;
    marker.dataset.step = String(shownStep);
    if (!run) {
        if (scene.go1) readout.value = `${compact(shownStep)} / ${compact(end)} steps`;
        return;
    }
    const evaluation = rows(run.evaluations)
        .filter((row) => row.steps <= shownStep)
        .at(-1);
    const metrics = rows(run.metrics).at(-1);
    const remaining =
        metrics?.steps && Number.isFinite(metrics["training/walltime"])
            ? Math.max(
                  0,
                  Math.ceil(
                      (metrics["training/walltime"] / metrics.steps) *
                          (SCHEDULE_STEPS - metrics.steps),
                  ),
              )
            : null;
    const primary = document.createElement("span");
    primary.className = "readout-primary";
    primary.textContent = evaluation ? evaluation.rewardPerStep.toFixed(3) : "pending";
    const context = document.createElement("span");
    context.className = "readout-context";
    context.textContent =
        `reward / step · ${compact(shownStep)} steps` +
        (run.complete || scene.go1
            ? ""
            : ` · ${remaining === null ? "Estimating time remaining" : `${Math.floor(remaining / 60)}m ${remaining % 60}s remaining`}`);
    readout.replaceChildren(primary, context);
    readout.dataset.reward = evaluation ? String(evaluation.rewardPerStep) : "";
    readout.dataset.step = String(shownStep);
}
async function poll() {
    await record.refresh();
    document.title = taskTitle(record.header);
    if (!scene) {
        const next = ReplayScene.forRecord(record.header);
        app = await runApp({ plugins: [next.plugin] });
        scene = next;
        const canvas = el<HTMLCanvasElement>("canvas");
        if (scene.go1) {
            for (let w = 0; w < scene.worlds; w++) {
                const label = document.createElement("span");
                label.className = "go1-command";
                el("scene").append(label);
                commands.push(label);
            }
        }
        const resize = () => {
            scene.resize(app.world, canvas.clientWidth, canvas.clientHeight);
            canvas.dataset.tiles = JSON.stringify(scene.tiles);
            el("scene")
                .querySelectorAll(".tile-divider")
                .forEach((node) => {
                    node.remove();
                });
            for (const [w, tile] of scene.tiles.entries()) {
                if (commands[w]) {
                    commands[w].style.left = `${tile.x + 16}px`;
                    commands[w].style.top = `${tile.y + tile.height - 32}px`;
                }
                for (const vertical of [true, false]) {
                    if (vertical ? tile.x === 0 || tile.y !== 0 : tile.y === 0 || tile.x !== 0)
                        continue;
                    const line = document.createElement("div");
                    line.className = "tile-divider";
                    line.style.cssText = vertical
                        ? `left:${tile.x}px;top:0;width:1px;height:100%`
                        : `top:${tile.y}px;left:0;height:1px;width:100%`;
                    el("scene").append(line);
                }
            }
        };
        new ResizeObserver(resize).observe(canvas);
        resize();
        if (params.has("step")) scrub(Number(params.get("step")));
    }
    playback.update(record.length, !record.complete);
    if (!replay && !record.complete && following) playback.live();
    await record.load(playback.index);
}
play.onclick = () => {
    following = false;
    playback.playing = !playback.playing;
};
function scrub(step: number) {
    following = false;
    playback.scrub(frameAtStep(step, record.length, stepsPerFrame()));
    show();
}
const at = (event: PointerEvent) => {
    const bounds = track.getBoundingClientRect();
    const step =
        Math.max(0, Math.min(1, (event.clientX - bounds.left - 24) / (bounds.width - 48))) * end;
    if (replay)
        location.search = new URLSearchParams({ step: String(Math.round(step)) }).toString();
    else scrub(step);
};
track.onpointerdown = (event) => {
    track.setPointerCapture(event.pointerId);
    at(event);
};
track.onpointermove = (event) => {
    if (track.hasPointerCapture(event.pointerId)) at(event);
};
track.onpointerup = (event) => track.releasePointerCapture(event.pointerId);
function show() {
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
    for (const [w, label] of commands.entries()) {
        const yaw = frame[w].command![2];
        const turn =
            Math.abs(yaw) < 0.005 ? "0.00" : `${yaw > 0 ? "↶" : "↷"} ${Math.abs(yaw).toFixed(2)}`;
        const text = `Target · turn ${turn} rad/s`;
        if (label.textContent !== text) label.textContent = text;
    }
    play.dataset.playing = String(playback.playing);
    play.setAttribute("aria-label", playback.playing ? "Pause" : "Play");
    shownStep = replay ? Number(checkpoint.slice(11, -4)) : (index + 1) * stepsPerFrame();
    document.body.dataset.environmentStep = String(shownStep);
    document.body.dataset.frame = String(index);
    markStep();
}
function tick(now: number) {
    if (record.length && scene) {
        if (playback.playing && now - last >= 1000 / record.header.hz) {
            const advance = Math.floor(((now - last) * record.header.hz) / 1000);
            if (replay && playback.index + advance >= record.length)
                playback.index = (playback.index + advance) % record.length;
            else playback.advance(advance);
            last += (advance * 1000) / record.header.hz;
        }
        if (!playback.playing) last = now;
        show();
    }
    requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
function showError(error: unknown) {
    readout.value = String(error);
}
async function follow() {
    try {
        await poll();
        await updateRun();
    } catch (error) {
        showError(error);
    }
    if (!record.complete || run?.complete === false) setTimeout(follow, 250);
}
void follow();
