import { expect, test } from "bun:test";
import { op3Task } from "../src/op3-task";

test("OP3 race-scale task preserves units, reward weighting and physical clocks", () => {
    const s = 1.83;
    const t = Math.sqrt(s);
    const base = op3Task();
    const race = op3Task(s);
    expect(race.hz).toBe(60);
    expect(race.dt).toBe(1 / 60);
    expect(race.episodeSteps).toBe(1623);
    expect(race.command.holdSteps).toBe(813);
    expect(race.reward.terminationSteps).toBe(812);
    for (const k of [0, 1, 2]) {
        const velocity = k === 2 ? 1 / t : t;
        expect(race.command.lower[k]).toBeCloseTo(base.command.lower[k] * velocity, 12);
        expect(race.command.upper[k]).toBeCloseTo(base.command.upper[k] * velocity, 12);
        expect(race.reward.commandUnits[k]).toBeCloseTo(velocity, 12);
    }
    for (const k of [0, 1]) {
        expect(race.kicks.waitSeconds[k]).toBeCloseTo(base.kicks.waitSeconds[k] * t, 12);
        expect(race.kicks.durationSeconds[k]).toBeCloseTo(base.kicks.durationSeconds[k] * t, 12);
        expect(race.kicks.velocity[k]).toBeCloseTo(base.kicks.velocity[k] * t, 12);
    }
    expect(race.fall.height).toBeCloseTo(base.fall.height * s, 12);
    expect(race.floor.halfExtent).toBeCloseTo(base.floor.halfExtent * s, 12);
    expect(race.floor.bottomDepth).toBeCloseTo(base.floor.bottomDepth * s, 12);
    expect(race.reward.clearanceHeight).toBeCloseTo(base.reward.clearanceHeight * s, 12);
    for (const [i, foot] of race.feet.entries()) {
        expect(foot.site).toEqual(base.feet[i].site.map((x) => x * s));
    }
    const { weights, ...reward } = race.reward;
    expect(reward.linearSigma).toBeCloseTo(base.reward.linearSigma * s, 12);
    expect(reward.angularSigma).toBeCloseTo(base.reward.angularSigma / s, 12);
    expect(reward.dt).toBe(0.02);
    expect(reward.cap).toBe(base.reward.cap);
    expect(reward.commandThreshold).toBe(base.reward.commandThreshold);
    expect(weights).toEqual({
        ...base.reward.weights,
        verticalVelocity: expect.closeTo(base.reward.weights.verticalVelocity / s, 12),
        horizontalAngularVelocity: expect.closeTo(
            base.reward.weights.horizontalAngularVelocity * s,
            12,
        ),
        feetSlip: expect.closeTo(base.reward.weights.feetSlip / s, 12),
        torques: expect.closeTo(base.reward.weights.torques / s ** 4, 12),
        energy: expect.closeTo(base.reward.weights.energy / s ** 3.5, 12),
    });
    expect(race.actionScale).toBe(base.actionScale);
    expect(race.controlBound).toBe(base.controlBound);
    expect(race.fall.up).toBe(base.fall.up);
    expect(race.command.zeroProbability).toBe(base.command.zeroProbability);
});
