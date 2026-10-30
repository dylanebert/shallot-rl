import { expect, test } from "bun:test";
import { Playback } from "../web/playback";

test("Live exists only behind a growing record and resumes following", () => {
    const playback = new Playback();
    playback.update(10, true);
    expect(playback.index).toBe(9);
    expect(playback.showLive).toBe(false);
    playback.scrub(3);
    expect(playback.showLive).toBe(true);
    playback.update(12, true);
    expect(playback.index).toBe(3);
    playback.live();
    expect(playback.showLive).toBe(false);
    playback.update(15, true);
    expect(playback.index).toBe(14);
    playback.scrub(1);
    playback.update(15, false);
    expect(playback.showLive).toBe(false);
    playback.live();
    expect(playback.showLive).toBe(false);
    const complete = new Playback();
    complete.update(15, false);
    expect(complete.index).toBe(0);
    expect(complete.showLive).toBe(false);
});
