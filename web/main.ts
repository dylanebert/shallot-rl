import { runApp } from "@dylanebert/shallot";
import { frameBytes, HEADER_BYTES, parseHeader, type RecordHeader, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";

const status = document.querySelector<HTMLOutputElement>("#status")!;
const scrub = document.querySelector<HTMLInputElement>("#scrub")!;
const live = document.querySelector<HTMLInputElement>("#live")!;
const play = document.querySelector<HTMLButtonElement>("#play")!;
const readout = document.querySelector<HTMLElement>("#worlds")!;
const frames: Uint8Array[] = [];
let pending = new Uint8Array();
let offset = 0;
let header: RecordHeader | undefined;
let scene: ReplayScene;
let app: Awaited<ReturnType<typeof runApp>>;
let index = 0;
let playing = true;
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
    }
}
play.onclick = () => {
    playing = !playing;
    live.checked = false;
    play.textContent = playing ? "Pause" : "Play";
};
scrub.oninput = () => {
    index = Number(scrub.value);
    playing = false;
    live.checked = false;
    play.textContent = "Play";
    show();
};
live.onchange = () => {
    if (live.checked) {
        playing = true;
        play.textContent = "Pause";
    }
};
for (const control of document.querySelectorAll<HTMLElement>("button,input")) {
    control.tabIndex = -1;
    control.addEventListener("pointerup", () => control.blur());
}
function show(): void {
    if (!header || !frames.length) return;
    const frame = readFrame(header, frames[index]);
    scene.pose(app.world, frame);
    status.value = `${index + 1} / ${frames.length}`;
    scrub.value = String(index);
    document.querySelector<HTMLOutputElement>("#step-value")!.value = String(index + 1);
    frame.forEach((world, w) => {
        readout.children[w].textContent =
            `World ${w} · step ${index + 1} · episode ${episodes[index][w]}:${world.episodeStep} · reward ${world.reward.toFixed(3)} · action ${world.action.toFixed(2)}`;
    });
    document.body.dataset.frame = String(index);
}
function tick(now: number): void {
    if (frames.length && header) {
        if (live.checked) index = frames.length - 1;
        else if (playing && now - last >= 1000 / header.hz) {
            const advance = Math.floor(((now - last) * header.hz) / 1000);
            index = Math.min(frames.length - 1, index + advance);
            last += (advance * 1000) / header.hz;
        }
        if (!playing || live.checked) last = now;
        show();
    }
    requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
async function follow(): Promise<void> {
    try {
        await poll();
    } catch (error) {
        status.value = String(error);
    }
    setTimeout(follow, 250);
}
void follow();
