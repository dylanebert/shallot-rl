import { expect, test } from "bun:test";
import { Playback, replaySearch, trainingSearch } from "../web/playback";

const fromSearch = (search: string) => new Playback(new URLSearchParams(search));

test("selecting a checkpoint shows its training step throughout replay", () => {
    const replay = fromSearch(replaySearch("replay+1", "checkpoint-983040.bin"));
    expect(replay.replay).toBe("replay+1");
    expect(replay.checkpoint).toBe("checkpoint-983040.bin");
    replay.update(10, false);
    replay.advance(3);
    expect(replay.shownStep(2048)).toBe(983040);
});

test("replay wraps and keeps playing while training clamps to the last frame", () => {
    const replay = fromSearch(replaySearch("id", "checkpoint-983040.bin"));
    const training = new Playback();
    for (const playback of [replay, training]) {
        playback.update(10, false);
        playback.advance(9);
        playback.advance(14);
    }
    expect(replay.index).toBe(3);
    expect(replay.playing).toBe(true);
    expect(training.index).toBe(9);
});

test("scrubbing out of a replay opens training held at the requested step", () => {
    const search = trainingSearch(80.6);
    expect(search).toBe("step=81");
    const training = fromSearch(search);
    training.start(12, 20);
    training.update(12, true);
    expect(training.index).toBe(3);
    expect(training.playing).toBe(false);
    training.update(20, true);
    expect(training.index).toBe(3);
});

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
