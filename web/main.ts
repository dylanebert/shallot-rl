import { runApp } from "@dylanebert/shallot";
import { frameBytes, HEADER_BYTES, parseHeader, type RecordHeader, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { drawCurves, series } from "./curves";
import { Playback } from "./playback";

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
async function updateRun() {
    const response = await fetch("/run", { cache: "no-store" });
    const run = await response.json();
    document.querySelector<HTMLElement>("#run")!.hidden = !run;
    if (!run) {
        return;
    }
    document.querySelector<HTMLElement>("#title")!.textContent = run.name;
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
            new Option("Live training worlds", ""),
            ...run.checkpoints.map((name: string) => new Option(name, name)),
        );
    }
    checkpointSelect.value = previous;
}

const status = document.querySelector<HTMLOutputElement>("#status")!;
const scrub = document.querySelector<HTMLInputElement>("#scrub")!;
const play = document.querySelector<HTMLButtonElement>("#play")!;
document.querySelector<HTMLElement>("#transport")!.hidden = !replay;
const frames: Uint8Array[] = [];
let pending = new Uint8Array();
let offset = 0;
let header: RecordHeader | undefined;
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
const playback = new Playback();
let last = performance.now();
async function poll(): Promise<void> {
    const response = await fetch(
        `/record?offset=${offset}${replay ? `&replay=${encodeURIComponent(replay)}` : ""}`,
        { cache: "no-store" },
    );
    if (!response.ok) throw new Error(`Record fetch: ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    offset += bytes.length;
    const joined = new Uint8Array(pending.length + bytes.length);
    joined.set(pending);
    joined.set(bytes, pending.length);
    pending = joined;
    if (!header && pending.length >= HEADER_BYTES) {
        header = parseHeader(pending);
        pending = pending.slice(HEADER_BYTES);
        scene = new ReplayScene(header.worlds);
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
    if (header) {
        const size = frameBytes(header);
        let used = 0;
        while (pending.length - used >= size) {
            const frame = pending.slice(used, used + size);
            frames.push(frame);
            used += size;
        }
        pending = pending.slice(used);
        scrub.max = String(Math.max(0, frames.length - 1));
        playback.update(frames.length, response.headers.get("X-Record-Complete") === "false");
        if (!replay) playback.live();
    }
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
    if (!header || !frames.length) return;
    const index = playback.index;
    const frame = readFrame(header, frames[index]);
    scene.pose(app.world, frame);
    status.hidden = true;
    play.textContent = playback.playing ? "Pause" : "Play";
    scrub.value = String(index);
    document.querySelector<HTMLOutputElement>("#step-value")!.value = String(index + 1);
    document.body.dataset.frame = String(index);
}
function tick(now: number): void {
    if (frames.length && header) {
        if (playback.playing && now - last >= 1000 / header.hz) {
            const advance = Math.floor(((now - last) * header.hz) / 1000);
            playback.advance(advance);
            last += (advance * 1000) / header.hz;
        }
        if (!playback.playing) last = now;
        show();
    }
    requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
async function follow(): Promise<void> {
    try {
        await updateRun();
        await poll();
    } catch (error) {
        status.hidden = false;
        status.value = String(error);
    }
    setTimeout(follow, 250);
}
void follow();
