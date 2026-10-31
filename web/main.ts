import { runApp } from "@dylanebert/shallot";
import { worldToViewport } from "@dylanebert/shallot/rendering";
import { frameBytes, HEADER_BYTES, parseHeader, type RecordHeader, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { drawCurves } from "./curves";
import { Playback } from "./playback";

const replay = new URL(location.href).searchParams.get("replay");
const source = document.querySelector<HTMLOutputElement>("#source")!;
const params = new URL(location.href).searchParams;
source.value = replay
    ? `Standard physics · ${params.get("checkpoint")} · seed 0`
    : "Live training worlds";
const checkpointSelect = document.querySelector<HTMLSelectElement>("#checkpoint")!;
const replayButton = document.querySelector<HTMLButtonElement>("#replay")!;
let replayBusy = false;
replayButton.onclick = async () => {
    replayBusy = true;
    replayButton.disabled = true;
    source.value = `Recording standard physics · ${checkpointSelect.value}…`;
    try {
        const response = await fetch("/replay", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ checkpoint: checkpointSelect.value, seed: 0 }),
        });
        if (!response.ok) throw new Error(await response.text());
        const { id } = await response.json();
        location.search = new URLSearchParams({
            replay: id,
            checkpoint: checkpointSelect.value,
        }).toString();
    } catch (error) {
        source.value = String(error);
        replayBusy = false;
        replayButton.disabled = false;
    }
};
document.querySelector<HTMLButtonElement>("#training")!.onclick = () => {
    location.search = "";
};
async function updateRun() {
    const response = await fetch("/run", { cache: "no-store" });
    const run = await response.json();
    document.querySelector<HTMLElement>("#run")!.hidden = !run;
    if (!run) {
        if (!replay) source.value = "Recorded worlds";
        return;
    }
    drawCurves(run.metrics, run.evaluations, document.querySelector<HTMLElement>("#curves")!);
    const previous = checkpointSelect.value || params.get("checkpoint") || "";
    if (
        Array.from(checkpointSelect.options, (option) => option.value).join("\n") !==
        run.checkpoints.join("\n")
    ) {
        checkpointSelect.replaceChildren(
            ...run.checkpoints.map((name: string) => new Option(name, name)),
        );
    }
    if (run.checkpoints.includes(previous)) checkpointSelect.value = previous;
    replayButton.disabled = replayBusy || !run.checkpoints.length;
}

const status = document.querySelector<HTMLOutputElement>("#status")!;
const scrub = document.querySelector<HTMLInputElement>("#scrub")!;
const live = document.querySelector<HTMLButtonElement>("#live")!;
const play = document.querySelector<HTMLButtonElement>("#play")!;
const readout = document.querySelector<HTMLElement>("#worlds")!;
const frames: Uint8Array[] = [];
let pending = new Uint8Array();
let offset = 0;
let header: RecordHeader | undefined;
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
const playback = new Playback();
const episodes: number[][] = [];
let episodeCounts: number[] = [];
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
        new ResizeObserver(() =>
            scene.resize(app.world, canvas.clientWidth, canvas.clientHeight),
        ).observe(canvas);
        episodeCounts = Array(header.worlds).fill(0);
        readout.replaceChildren(
            ...Array.from({ length: header.worlds }, (_, w) => {
                const row = document.createElement("output");
                row.dataset.world = String(w);
                return row;
            }),
        );
    }
    if (header) {
        const size = frameBytes(header);
        let used = 0;
        while (pending.length - used >= size) {
            const frame = pending.slice(used, used + size);
            // Poses are post-autoreset; a boundary frame belongs to the new episode.
            readFrame(header, frame).forEach((world, w) => {
                if (world.ended) episodeCounts[w]++;
            });
            episodes.push([...episodeCounts]);
            frames.push(frame);
            used += size;
        }
        pending = pending.slice(used);
        scrub.max = String(Math.max(0, frames.length - 1));
        playback.update(frames.length, response.headers.get("X-Record-Complete") === "false");
    }
}
play.onclick = () => {
    playback.playing = !playback.playing;
};
scrub.oninput = () => {
    playback.scrub(Number(scrub.value));
    show();
};
live.onclick = () => {
    playback.live();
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
    live.hidden = !playback.showLive;
    play.textContent = playback.playing ? "Pause" : "Play";
    scrub.value = String(index);
    document.querySelector<HTMLOutputElement>("#step-value")!.value = String(index + 1);
    frame.forEach((world, w) => {
        const label = readout.children[w] as HTMLOutputElement;
        label.textContent = `episode ${episodes[index][w]}, step ${world.episodeStep}\nreward ${world.reward.toFixed(3)}`;
        const bounds = scene.readoutBounds(w);
        const topLeft = worldToViewport(app.world, scene.camera, [bounds.left, bounds.top, 0]);
        const bottomRight = worldToViewport(app.world, scene.camera, [
            bounds.right,
            bounds.bottom,
            0,
        ]);
        label.hidden = !topLeft || !bottomRight;
        if (topLeft && bottomRight) {
            label.style.left = `${topLeft[0]}px`;
            label.style.top = `${topLeft[1]}px`;
            label.style.width = `${bottomRight[0] - topLeft[0]}px`;
            label.style.height = `${bottomRight[1] - topLeft[1]}px`;
            label.style.fontSize = `${(bottomRight[1] - topLeft[1]) / 2.8}px`;
        }
    });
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
