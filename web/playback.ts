import { frameAtStep } from "./frame-info";

export function checkpointStep(name: string): number {
    return Number(name.slice(11, -4));
}

export function replaySearch(id: string, checkpoint: string): string {
    return new URLSearchParams({ replay: id, checkpoint }).toString();
}

export function trainingSearch(step: number): string {
    return new URLSearchParams({ step: String(Math.round(step)) }).toString();
}

export class Playback {
    index = 0;
    length = 0;
    playing = true;
    growing = false;
    private following = true;
    readonly replay: string | null;
    readonly checkpoint: string;
    constructor(private readonly params = new URLSearchParams()) {
        this.replay = params.get("replay");
        this.checkpoint = params.get("checkpoint") || "";
    }
    start(length: number, stepsPerFrame: number): void {
        const step = this.params.get("step");
        if (step !== null) this.scrubStep(Number(step), length, stepsPerFrame);
    }
    shownStep(stepsPerFrame: number): number {
        return this.replay ? checkpointStep(this.checkpoint) : (this.index + 1) * stepsPerFrame;
    }
    scrubStep(step: number, length: number, stepsPerFrame: number): void {
        this.scrub(frameAtStep(step, length, stepsPerFrame));
    }
    get showLive(): boolean {
        return this.growing && this.index < this.length - 1;
    }
    update(length: number, growing: boolean): void {
        const follow = this.following && this.playing && (growing || this.growing);
        this.length = length;
        this.growing = growing;
        if (follow) this.index = Math.max(0, length - 1);
    }
    scrub(index: number): void {
        this.index = index;
        this.playing = false;
        this.following = false;
    }
    live(): void {
        this.index = Math.max(0, this.length - 1);
        this.playing = true;
        this.following = true;
    }
    advance(steps: number): void {
        if (this.replay && this.index + steps >= this.length) {
            this.index = (this.index + steps) % this.length;
            return;
        }
        this.index = Math.min(this.length - 1, this.index + steps);
        if (this.index === this.length - 1) this.following = true;
    }
}
