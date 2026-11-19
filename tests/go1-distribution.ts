import { BODY_LAYOUT, go1Model } from "@dylanebert/shallot-gpu-physics";

import { GO1_HISTORY_LAYOUT as H, GO1_RESULT_LAYOUT as R } from "../src/go1-layout";

const center = go1Model()[0].center;
const resetSamples = [
    ["reset x", 0.5],
    ["reset y", 0.5],
    ["yaw", 3.14],
    ...Array.from({ length: 3 }, (_, i) => [`base linear ${i}`, 0.5] as const),
    ...Array.from({ length: 3 }, (_, i) => [`base angular ${i}`, 0.5] as const),
    ["command x", 1.5],
    ["command y", 0.8],
    ["command yaw", 1.2],
] as const;
const noise = Array.from(
    { length: 33 },
    (_, i) =>
        [`noise ${i}`, i < 3 ? 0.1 : i < 6 ? 0.2 : i < 9 ? 0.05 : i < 21 ? 0.03 : 1.5] as const,
);

export function checkDistributions(rows: Float32Array, result: Float32Array, timers: Uint32Array) {
    const size = result.length / R.stride;
    const samples = [...resetSamples, ...noise];
    const stats = samples.map(() => ({ sum: 0, min: Infinity, max: -Infinity }));
    let waitSum = 0,
        waitMin = Infinity,
        waitMax = -Infinity;
    for (let w = 0; w < size; w++) {
        const o = (w * 14 + 1) * BODY_LAYOUT.stride;
        const r = w * R.stride;
        const value = result.subarray(r + R.valueObservation, r + R.finalValueObservation);
        const [x, y, z, qw] = rows.subarray(o + 4, o + 8);
        // q = yaw(y-up) * x(-pi/2); x and w encode the half yaw.
        const yaw = 2 * Math.atan2(y, qw);
        const originX =
            rows[o] -
            (1 - 2 * (y * y + z * z)) * center[0] -
            2 * (x * y - z * qw) * center[1] -
            2 * (x * z + y * qw) * center[2];
        const originZ =
            rows[o + 2] -
            2 * (x * z - y * qw) * center[0] -
            2 * (y * z + x * qw) * center[1] -
            (1 - 2 * (x * x + y * y)) * center[2];
        const [vx, vy, vz] = rows.subarray(o + 8, o + 11);
        const [wx, wy, wz] = rows.subarray(o + 12, o + 15);
        const dx = rows[o] - originX,
            dy = rows[o + 1] - 0.278,
            dz = rows[o + 2] - originZ;
        const [gx, gy, gz] = [
            vx - wy * dz + wz * dy,
            vy - wz * dx + wx * dz,
            vz - wx * dy + wy * dx,
        ];
        const clean = [
            ...value.subarray(57, 60),
            ...value.subarray(48, 51),
            ...value.subarray(54, 57),
            ...value.subarray(63, 87),
        ];
        const quantities = [
            originX,
            originZ,
            yaw,
            gx,
            gy,
            gz,
            ...value.subarray(48, 51),
            ...value.subarray(45, 48),
            ...clean.map((x, i) => value[i] - x),
        ];
        quantities.forEach((x, i) => {
            const s = stats[i];
            s.sum += x;
            s.min = Math.min(s.min, x);
            s.max = Math.max(s.max, x);
        });
        const wait = timers[w * H.stride + H.wait];
        waitSum += wait;
        waitMin = Math.min(waitMin, wait);
        waitMax = Math.max(waitMax, wait);
    }
    const failures: string[] = [];
    for (let i = 0; i < samples.length; i++) {
        const [name, radius] = samples[i];
        const { sum, min, max } = stats[i];
        const mean = sum / size;
        if (
            !(
                Math.abs(mean) < 0.03 * radius &&
                min >= -radius - 1e-6 &&
                max <= radius + 1e-6 &&
                min < -0.99 * radius &&
                max > 0.99 * radius
            )
        )
            failures.push(
                `${name}: mean ${mean}, min ${min}, max ${max}, expected U(-${radius},${radius})`,
            );
    }
    const waitMean = waitSum / size / 60;
    if (!(Math.abs(waitMean - 5) < 0.25 && waitMin === 0 && waitMax / 60 > 30 && waitMax / 60 < 75))
        failures.push(
            `command wait: mean ${waitMean} seconds, range ${waitMin / 60}..${waitMax / 60} seconds`,
        );
    return failures;
}

export function checkCommandMixture(before: Float32Array, after: Float32Array) {
    const n = after.length / H.stride;
    const failures: string[] = [];
    for (const [lane, radius, p] of [
        [0, 1.5, 0.9],
        [1, 0.8, 0.25],
        [2, 1.2, 0.5],
    ]) {
        let held = 0,
            zero = 0,
            total = 0,
            min = Infinity,
            max = -Infinity;
        for (let w = 0; w < n; w++) {
            const i = w * H.stride + H.command + lane;
            const x = after[i];
            if (x === before[i]) held++;
            else if (x === 0) zero++;
            else {
                total += x;
                min = Math.min(min, x);
                max = Math.max(max, x);
            }
        }
        const mean = total / (n - held - zero);
        if (
            !(
                Math.abs(held / n - 0.5) < 0.025 &&
                Math.abs(zero / n - (1 - p) / 2) < 0.025 &&
                Math.abs(mean / radius) < 0.08 &&
                min >= -radius - 1e-6 &&
                max <= radius + 1e-6 &&
                min < -0.98 * radius &&
                max > 0.98 * radius
            )
        )
            failures.push(
                `resampled command ${lane}: held ${held / n}, zero ${zero / n}, fresh mean ${mean}, range ${min}..${max}`,
            );
    }
    return failures;
}
