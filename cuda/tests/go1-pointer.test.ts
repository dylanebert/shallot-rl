import { expect, test } from "bun:test";
import { createRequire } from "node:module";
import { GO1_HOME } from "@dylanebert/shallot-gpu-physics";
import { CudaGo1Batch, cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";

interface Probe {
    contexts(pointer: bigint): [bigint, bigint];
    readBodies(pointer: bigint, out: Uint32Array): void;
    writeTargets(pointer: bigint, count: number): void;
}

function equalWords(actual: Uint32Array, expected: Uint32Array, label: string) {
    expect(actual.length).toBe(expected.length);
    const bytes = (words: Uint32Array) =>
        new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
    if (Buffer.compare(bytes(actual), bytes(expected)) === 0) return;
    const mismatch = actual.findIndex((word, i) => word !== expected[i]);
    if (mismatch !== -1)
        throw new Error(`${label}: word ${mismatch}: ${actual[mismatch]} != ${expected[mismatch]}`);
}

// Enough worlds that a read which does not wait for the step sees it unfinished.
for (const worlds of [1, 1024]) {
    test.skipIf(!cudaAvailable())(
        `Go1 device pointers: ${worlds} worlds`,
        () => {
            const probe: Probe = createRequire(import.meta.url)("../build/go1.node");
            const device = new CudaGo1Batch(worlds);
            const host = new CudaGo1Batch(worlds);
            try {
                const ptr = device.devicePointers();
                for (const address of Object.values(ptr)) {
                    const [owner, current] = probe.contexts(address);
                    expect(owner).not.toBe(0n);
                    expect(owner).toBe(current);
                }
                const [context] = probe.contexts(ptr.bodies);
                const out = new Uint32Array(device.rows(1).bodies.length * worlds);
                const count = worlds * GO1_HOME.length;
                host.setTargets(
                    Float32Array.from({ length: count }, (_, i) => (1 + (i % 17)) / 32),
                );
                // Enqueue write -> physics -> read in one legacy default stream. No intervening
                // readback, blocking allocation or explicit synchronization on this path.
                probe.writeTargets(ptr.targets, count);
                for (let frame = 0; frame < 3; frame++) device.step();
                probe.readBodies(ptr.bodies, out);
                const rows = device.rows().bodies;
                equalWords(out, rows, "physics -> rl-cuda");
                for (let frame = 0; frame < 3; frame++) host.step();
                equalWords(rows, host.rows().bodies, "rl-cuda -> physics");
                console.log(
                    `${worlds} worlds: ${rows.length} exact body words each direction, ${count} targets; ` +
                        `shared context 0x${context.toString(16)}, ordered on legacy default stream`,
                );
            } finally {
                host.dispose();
                device.dispose();
            }
        },
        10_000,
    );
}
