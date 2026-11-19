import { test as bunTest, expect } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";

const test = bunTest.skipIf(!cudaAvailable());

// The binding's narrow check: row-major cuBLASLt GEMMs in each transpose the learner uses,
// against float64 on the CPU, within float32's summation bound k*2^-24*sum|a*b| per element.
for (const [m, n, k] of [
    [3, 5, 7],
    [30720, 32, 67],
    [67, 256, 30720],
] as const)
    for (const [ta, tb] of [
        [false, false],
        [true, false],
        [false, true],
    ] as const)
        test(`gemm ${m}x${n}x${k} transpose ${ta} ${tb}`, async () => {
            const { native } = await import("../src/native");
            const a = Float32Array.from({ length: m * k }, (_, i) => Math.sin(i * 0.37));
            const b = Float32Array.from({ length: k * n }, (_, i) => Math.cos(i * 0.11));
            const c = native.gemm(a, b, m, n, k, ta, tb);
            let worst = 0;
            for (let r = 0; r < m; r++)
                for (let col = 0; col < n; col++) {
                    let sum = 0;
                    let magnitude = 0;
                    for (let i = 0; i < k; i++) {
                        const p = a[ta ? i * m + r : r * k + i] * b[tb ? col * k + i : i * n + col];
                        sum += p;
                        magnitude += Math.abs(p);
                    }
                    worst = Math.max(
                        worst,
                        Math.abs(c[r * n + col] - sum) / (k * 2 ** -24 * magnitude),
                    );
                }
            console.log(`gemm ${m}x${n}x${k} ${ta} ${tb}: ${worst} of the bound`);
            expect(worst).toBeLessThanOrEqual(1);
        }, 60000);
