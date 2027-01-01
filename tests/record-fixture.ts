import {
    frameBytes,
    headerBytes,
    RECORDED_TASKS,
    type RecordedTask,
    type RecordHeader,
    recordHeaderFromCounts,
} from "../src/record";

export function taskHeader(
    task: RecordedTask,
    worlds: number,
    policy = "test",
    numEnvs = worlds,
): RecordHeader {
    const { shape, words } = RECORDED_TASKS[task];
    const [, actions, bodies] = shape;
    const counts = { resultBytes: words * 4, actions, bodies };
    return recordHeaderFromCounts({ ...counts, numEnvs, worlds, policy, seed: 0 });
}

/** Distinct poses and actions in every world; crosses a 600-step timeout when long enough. */
export function recordFixture(header: RecordHeader, frames: number): Uint8Array[] {
    const size = frameBytes(header);
    const [observations, actions, bodies] = header.shape ?? [5, 1, 3];
    const bodyBytes = header.worlds * bodies * header.bodyStride * 4;
    const actionBytes = header.worlds * actions * 4;
    return [
        headerBytes(header),
        ...Array.from({ length: frames }, (_, step) => {
            const bytes = new Uint8Array(size);
            const row = new DataView(bytes.buffer);
            for (let i = 0; i < size / 4; i++) row.setFloat32(i * 4, Math.sin(step + i), true);
            for (let i = 0; i < header.worlds * bodies; i++) {
                const angle = Math.sin(i + step);
                const rotation = (i * header.bodyStride + header.rotation) * 4;
                row.setFloat32(rotation, 0, true);
                row.setFloat32(rotation + 4, Math.sin(angle / 2), true);
                row.setFloat32(rotation + 8, 0, true);
                row.setFloat32(rotation + 12, Math.cos(angle / 2), true);
            }
            for (let world = 0; world < header.worlds; world++) {
                const flags =
                    bodyBytes + actionBytes + world * header.resultBytes + observations * 8;
                row.setUint32(flags + 4, 0, true);
                row.setUint32(flags + 8, Number(step === 599), true);
                row.setUint32(flags + 12, (step % 600) + 1, true);
            }
            return bytes;
        }),
    ];
}
