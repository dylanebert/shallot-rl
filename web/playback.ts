export class Playback {
    index = 0;
    length = 0;
    playing = true;
    growing = false;
    private following = true;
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
        this.index = Math.min(this.length - 1, this.index + steps);
        if (this.index === this.length - 1) this.following = true;
    }
}
