import { expect, test } from "bun:test";
import { Playback, replaySearch, trainingSearch } from "../web/playback";
import { random } from "./random";

const fromSearch = (search: string) => new Playback(new URLSearchParams(search));

test("selecting a checkpoint shows its training step throughout replay", () => {
    const replay = fromSearch(replaySearch("replay+1", "checkpoint-983040.bin"));
    expect(replay.replay).toBe("replay+1");
    expect(replay.checkpoint).toBe("checkpoint-983040.bin");
    replay.update(10, false);
    replay.advance(3);
    expect(replay.shownStep(2048)).toBe(983040);
    const training = new Playback();
    training.update(10, false);
    training.advance(3);
    expect(training.shownStep(2048)).toBe(4 * 2048);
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

test("in any order, play follows a growing record until a scrub and a replay wraps", () => {
    const reached = { followed: 0, caughtUp: 0, wrapped: 0, finished: 0 };
    for (let seed = 0; seed < 200; seed++) {
        const draw = random(seed);
        const replaying = seed % 3 === 0;
        const playback = replaying
            ? fromSearch(replaySearch("id", "checkpoint-7.bin"))
            : new Playback();
        let [length, index, playing, following] = [1 + draw(5), 0, true, true];
        let growing = !replaying;
        playback.start(length, 1);
        playback.update(length, growing);
        if (growing) index = length - 1;
        for (let i = 0; i < 40; i++) {
            const action = draw(5);
            if (action === 0) {
                const wasGrowing = growing;
                if (growing) length += draw(6);
                if (growing && draw(8) === 0) growing = false;
                playback.update(length, growing);
                // The frames that end the record are followed too.
                if (wasGrowing && following && playing) {
                    index = length - 1;
                    reached.followed++;
                    reached.finished += Number(!growing);
                }
            } else if (action === 1) {
                index = draw(length);
                [playing, following] = [false, false];
                playback.scrubStep((index + 1) * 20, length, 20);
            } else if (action === 2) {
                playing = !playing;
                playback.playing = playing;
            } else if (playing) {
                const steps = 1 + draw(4);
                playback.advance(steps);
                if (replaying) {
                    reached.wrapped += Number(index + steps >= length);
                    index = (index + steps) % length;
                } else {
                    index = Math.min(length - 1, index + steps);
                    if (index === length - 1) {
                        reached.caughtUp += Number(!following);
                        following = true;
                    }
                }
            }
            expect({ index: playback.index, playing: playback.playing }).toEqual({
                index,
                playing,
            });
        }
    }
    for (const count of Object.values(reached)) expect(count).toBeGreaterThan(10);
});
