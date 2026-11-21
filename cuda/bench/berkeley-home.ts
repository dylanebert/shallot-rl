import { CudaBerkeleyHumanoidBatch } from "@dylanebert/shallot-gpu-physics/cuda";
import { BODY_LAYOUT, berkeleyModel } from "@dylanebert/shallot-gpu-physics/rows";
import { berkeleySensors } from "../../tests/berkeley-reference";

const batch = new CudaBerkeleyHumanoidBatch(1);
try {
    const clearance = Number(process.argv[2] ?? 0);
    if (clearance) {
        const reset = Float32Array.from(
            berkeleyModel().flatMap(({ position: [x, y, z], rotation }) => [
                x,
                y + clearance,
                z,
                0,
                ...rotation,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ]),
        );
        batch.reset(Uint32Array.of(1), reset);
    }
    let maxLinear = 0;
    let maxAngular = 0;
    let minHeight = Infinity;
    let maxTilt = 0;
    let last: ReturnType<typeof berkeleySensors> | undefined;
    for (let step = 0; step <= 1000; step++) {
        if (step > 0) batch.step();
        const words = batch.rows(1).bodies;
        const rows = new Float32Array(words.buffer, words.byteOffset, words.length);
        last = berkeleySensors(rows, undefined, []);
        if (step === 0)
            console.log({
                initialHeight: last.height,
                initialFootSiteHeight: last.footHeight,
                initialContact: last.contact,
            });
        minHeight = Math.min(minHeight, last.height);
        maxTilt = Math.max(maxTilt, Math.acos(Math.min(1, Math.max(-1, -last.gravity[2]))));
        for (let i = 1; i < 14; i++) {
            const o = i * BODY_LAYOUT.stride;
            maxLinear = Math.max(maxLinear, Math.hypot(...rows.subarray(o + 8, o + 11)));
            maxAngular = Math.max(maxAngular, Math.hypot(...rows.subarray(o + 12, o + 15)));
        }
    }
    console.log({
        maxLinear,
        maxAngular,
        minHeight,
        maxTilt,
        finalHeight: last?.height,
        finalFootSiteHeight: last?.footHeight,
    });
} finally {
    batch.dispose();
}
