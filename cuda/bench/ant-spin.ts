import { antModel, BODY_LAYOUT as B, conjugate, qmul } from "@dylanebert/shallot-gpu-physics/rows";
import type { CudaAntTask } from "../src/ant-task";
import { native } from "../src/native";

/** Relative angular velocity projected onto the child's capsule axis.
 * A perfect hinge has zero such spin: its allowed axis is perpendicular. */
export function antSpin(env: CudaAntTask) {
    const model = antModel();
    const links = model.motors.map(({ a, b }, motor) => {
        const axis = model.bodies[b - 1].center;
        const norm = Math.hypot(...axis);
        return {
            a,
            b,
            motor,
            axis: [...axis.map((x) => x / norm), 0] as [number, number, number, number],
        };
    });
    const peak = new Float32Array(env.worlds);
    const alive = new Uint8Array(env.worlds).fill(1);
    const actions = env.devicePointers().actions;
    const streaks = new Uint16Array(env.worlds * env.actionWidth);
    let longestSaturatedStreak = 0;
    let saturated = 0;
    let samples = 0;
    let highSpin = 0;
    let highSpinSaturated = 0;
    let highSpinAfterSustainedSaturation = 0;
    let earlyFalls = 0;
    let fallsAfterHighSpin = 0;
    let fallsWithHighSpin = 0;
    const steps = 180;
    const threshold = 100;
    return {
        steps,
        sample() {
            const poses = env.readBodies();
            const rows = env.readResults();
            const controls = native.deviceBuffer(env.worlds * env.actionWidth, actions);
            for (let w = 0; w < env.worlds; w++) {
                if (!alive[w]) continue;
                const previousPeak = peak[w];
                const base = w * env.bodyCount * B.stride;
                for (const { a, b, axis, motor } of links) {
                    const parent = base + a * B.stride + B.angularVelocity;
                    const child = base + b * B.stride;
                    const r = child + B.rotation;
                    const q = [poses[r], poses[r + 1], poses[r + 2], poses[r + 3]] as const;
                    const [x, y, z] = qmul(qmul(q, axis), conjugate(q));
                    const v = child + B.angularVelocity;
                    const spin = Math.abs(
                        x * (poses[v] - poses[parent]) +
                            y * (poses[v + 1] - poses[parent + 1]) +
                            z * (poses[v + 2] - poses[parent + 2]),
                    );
                    const lane = w * env.actionWidth + motor;
                    const atLimit = Math.abs(controls[lane]) >= 0.95;
                    const streak = (streaks[lane] = atLimit ? streaks[lane] + 1 : 0);
                    longestSaturatedStreak = Math.max(longestSaturatedStreak, streak);
                    highSpinAfterSustainedSaturation += Number(spin >= threshold && streak >= 4);
                    samples++;
                    saturated += Number(atLimit);
                    highSpin += Number(spin >= threshold);
                    highSpinSaturated += Number(spin >= threshold && atLimit);
                    peak[w] = Math.max(peak[w], spin);
                }
                if (rows[w * env.resultLayout.stride + env.resultLayout.terminated]) {
                    alive[w] = 0;
                    earlyFalls++;
                    fallsAfterHighSpin += Number(previousPeak >= threshold);
                    fallsWithHighSpin += Number(peak[w] >= threshold);
                }
            }
        },
        report() {
            const sorted = peak.sort();
            return {
                steps,
                thresholdRadPerSecond: threshold,
                sampleCount: samples,
                saturatedSamples: saturated,
                longestSaturatedStreak,
                highSpinAfterSustainedSaturation,
                highSpinSamples: highSpin,
                highSpinSaturatedSamples: highSpinSaturated,
                worldsWithHighSpin: sorted.filter((x) => x >= threshold).length,
                medianWorldPeak: sorted[Math.floor(sorted.length * 0.5)],
                p95WorldPeak: sorted[Math.floor(sorted.length * 0.95)],
                maxWorldPeak: sorted[sorted.length - 1],
                earlyFalls,
                fallsAfterHighSpin,
                fallsWithHighSpin,
            };
        },
    };
}
