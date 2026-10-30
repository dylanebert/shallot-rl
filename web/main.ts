import { runApp } from "@dylanebert/shallot";
import { worldToViewport } from "@dylanebert/shallot/rendering";
import { frameBytes, HEADER_BYTES, parseHeader, type RecordHeader, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { Playback } from "./playback";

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
    const response = await fetch(`/record?offset=${offset}`, { cache: "no-store" });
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
for (const control of document.querySelectorAll<HTMLElement>("button,input")) {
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
        await poll();
    } catch (error) {
        status.hidden = false;
        status.value = String(error);
    }
    setTimeout(follow, 250);
}
void follow();
