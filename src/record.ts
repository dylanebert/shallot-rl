import { antModel, BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { ANT_PPO_SHAPE, ANT_RESULT_LAYOUT } from "./ant-task";
import { BERKELEY_RESULT, BERKELEY_TASK } from "./berkeley-task";
import { CARTPOLE_RESULT_LAYOUT, CARTPOLE_TASK } from "./cartpole-task";
import { GO1_RESULT_LAYOUT } from "./go1-layout";
import { HUMANOID_RESULT, HUMANOID_TASK } from "./humanoid-task";
import { OP3_ACTIONS, OP3_OBSERVATIONS, OP3_RESULT, op3Task } from "./op3-task";

export const BERKELEY_RECORD_SHAPE = [
    BERKELEY_RESULT.observations,
    BERKELEY_TASK.joints.length,
    BERKELEY_TASK.physics.bodyCount,
] as const;
export function isBerkeleyRecord(header: Pick<RecordHeader, "shape">): boolean {
    return BERKELEY_RECORD_SHAPE.every((count, i) => header.shape?.[i] === count);
}

export const ANT_RECORD_SHAPE = [
    ANT_PPO_SHAPE.observations,
    ANT_PPO_SHAPE.actions,
    antModel().bodies.length + 1,
] as const;
export function isAntRecord(header: Pick<RecordHeader, "shape">): boolean {
    return ANT_RECORD_SHAPE.every((count, i) => header.shape?.[i] === count);
}

export const OP3_RECORD_SHAPE = [
    OP3_OBSERVATIONS,
    OP3_ACTIONS,
    op3Task().physics.bodyCount,
] as const;
export function isOp3Record(header: Pick<RecordHeader, "shape">): boolean {
    return OP3_RECORD_SHAPE.every((count, i) => header.shape?.[i] === count);
}

export const HEADER_BYTES = 256;
export const GO1_RECORD_SHAPE = [GO1_RESULT_LAYOUT.observations, 12, 14] as const;
export const GO1_RESULT_WORDS = GO1_RESULT_LAYOUT.stride;
export function isGo1Record(header: Pick<RecordHeader, "shape">): boolean {
    return GO1_RECORD_SHAPE.every((count, i) => header.shape?.[i] === count);
}
/** Each task's observation, action and body counts, which tell its records and checkpoints apart, and its result row in words. */
export const RECORDED_TASKS = {
    cartpole: {
        shape: [CARTPOLE_TASK.observation.size, CARTPOLE_TASK.action.size, 3],
        words: CARTPOLE_RESULT_LAYOUT.stride,
    },
    humanoid: {
        shape: [HUMANOID_TASK.observations, HUMANOID_TASK.actions, 14],
        words: HUMANOID_RESULT.stride,
    },
    go1: { shape: GO1_RECORD_SHAPE, words: GO1_RESULT_WORDS },
    op3: { shape: OP3_RECORD_SHAPE, words: OP3_RESULT.stride },
    ant: { shape: ANT_RECORD_SHAPE, words: ANT_RESULT_LAYOUT.stride },
    "berkeley-humanoid": { shape: BERKELEY_RECORD_SHAPE, words: BERKELEY_RESULT.stride },
} as const;
export type RecordedTask = keyof typeof RECORDED_TASKS;

export interface RecordHeader {
    format: "shallot-cartpole-1" | "shallot-task-1";
    /** Observation, action and body counts for task records. */
    shape?: [number, number, number];
    complete?: boolean;
    scale?: number;
    /** Environment steps per saved frame. A record without it is a cartpole or humanoid one, at 2048 if of training. */
    stepsPerFrame?: number;
    worlds: number;
    hz: number;
    policy: string;
    seed: number;
    bodyStride: number;
    position: number;
    rotation: number;
    resultBytes: number;
}
export function recordHeaderFromCounts({
    resultBytes,
    actions,
    bodies,
    numEnvs,
    worlds,
    policy,
    seed,
}: {
    resultBytes: number;
    actions: number;
    bodies: number;
    numEnvs: number;
    worlds: number;
    policy: string;
    seed: number;
}): RecordHeader {
    const shape: [number, number, number] = [
        resultBytes === BERKELEY_RESULT.stride * 4
            ? BERKELEY_RESULT.observations
            : actions === ANT_RECORD_SHAPE[1] &&
                bodies === ANT_RECORD_SHAPE[2] &&
                resultBytes === ANT_RESULT_LAYOUT.stride * 4
              ? ANT_RECORD_SHAPE[0]
              : resultBytes === OP3_RESULT.stride * 4
                ? OP3_OBSERVATIONS
                : resultBytes === GO1_RESULT_WORDS * 4
                  ? GO1_RECORD_SHAPE[0]
                  : (resultBytes / 4 - 5) / 2,
        actions,
        bodies,
    ];
    const cartpole = shape[0] === 5 && shape[1] === 1 && shape[2] === 3;
    return {
        format: cartpole ? "shallot-cartpole-1" : "shallot-task-1",
        ...(cartpole ? {} : { shape }),
        stepsPerFrame: policy === "ppo" ? numEnvs : 1,
        worlds,
        hz: 60,
        policy,
        seed,
        bodyStride: BODY_LAYOUT.stride,
        position: BODY_LAYOUT.position,
        rotation: BODY_LAYOUT.rotation,
        resultBytes,
    };
}
export function headerBytes(header: RecordHeader): Uint8Array {
    const text = new TextEncoder().encode(JSON.stringify(header));
    if (text.length >= HEADER_BYTES) throw new Error("Record header too large");
    const bytes = new Uint8Array(HEADER_BYTES).fill(32);
    bytes.set(text);
    bytes[HEADER_BYTES - 1] = 10;
    return bytes;
}
export function parseHeader(bytes: Uint8Array): RecordHeader {
    const header = JSON.parse(
        new TextDecoder().decode(bytes.subarray(0, HEADER_BYTES)),
    ) as RecordHeader;
    if (
        (header.format !== "shallot-cartpole-1" && header.format !== "shallot-task-1") ||
        (header.format === "shallot-task-1" &&
            (!Array.isArray(header.shape) ||
                header.shape.length !== 3 ||
                header.shape.some((n) => !Number.isSafeInteger(n) || n < 1))) ||
        (header.stepsPerFrame !== undefined &&
            (!Number.isSafeInteger(header.stepsPerFrame) || header.stepsPerFrame < 1)) ||
        (header.scale !== undefined &&
            ((!isAntRecord(header) && !isOp3Record(header)) ||
                !Number.isFinite(header.scale) ||
                header.scale <= 0)) ||
        !Number.isInteger(header.worlds) ||
        header.worlds < 1 ||
        header.hz !== 60 ||
        header.bodyStride !== BODY_LAYOUT.stride ||
        header.position !== BODY_LAYOUT.position ||
        header.rotation !== BODY_LAYOUT.rotation ||
        header.resultBytes !==
            (isBerkeleyRecord(header)
                ? BERKELEY_RESULT.stride
                : isAntRecord(header)
                  ? ANT_RESULT_LAYOUT.stride
                  : isOp3Record(header)
                    ? OP3_RESULT.stride
                    : isGo1Record(header)
                      ? GO1_RESULT_WORDS
                      : (header.shape?.[0] ?? 5) * 2 + 5) *
                4
    )
        throw new Error("Unsupported rollout record");
    return header;
}
export function frameBytes(header: RecordHeader): number {
    const [, actions, bodies] = header.shape ?? [5, 1, 3];
    return header.worlds * (bodies * header.bodyStride * 4 + actions * 4 + header.resultBytes);
}
export interface RecordedWorld {
    poses: { position: number[]; rotation: number[] }[];
    action: number;
    actions?: number[];
    /** Body-local forward, left and yaw velocity targets for this transition. */
    command?: number[];
    reward: number;
    episodeStep: number;
    ended: boolean;
}
export function readFrame(header: RecordHeader, bytes: Uint8Array): RecordedWorld[] {
    if (bytes.byteLength !== frameBytes(header)) throw new Error("Incomplete frame");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const [observations, actions, bodies] = header.shape ?? [5, 1, 3];
    const bodyBytes = header.worlds * bodies * header.bodyStride * 4;
    return Array.from({ length: header.worlds }, (_, w) => {
        const result = bodyBytes + header.worlds * actions * 4 + w * header.resultBytes;
        const floats = (offset: number, n: number) =>
            Array.from({ length: n }, (_, i) => view.getFloat32(offset + i * 4, true));
        return {
            poses: Array.from({ length: bodies }, (_, b) => {
                const base = (w * bodies + b) * header.bodyStride * 4;
                return {
                    position: floats(base + header.position * 4, 3),
                    rotation: floats(base + header.rotation * 4, 4),
                };
            }),
            action: view.getFloat32(bodyBytes + w * actions * 4, true),
            ...(header.shape ? { actions: floats(bodyBytes + w * actions * 4, actions) } : {}),
            ...(isGo1Record(header)
                ? { command: floats(result + (observations + 45) * 4, 3) }
                : isOp3Record(header)
                  ? { command: floats(result + OP3_RESULT.command * 4, 3) }
                  : isBerkeleyRecord(header)
                    ? // Final observation has the scored command, before renewal or autoreset.
                      { command: floats(result + (BERKELEY_RESULT.finalObservation + 9) * 4, 3) }
                    : {}),
            reward: view.getFloat32(result + observations * 8, true),
            episodeStep: view.getUint32(result + observations * 8 + 12, true),
            ended:
                view.getUint32(result + observations * 8 + 4, true) !== 0 ||
                view.getUint32(result + observations * 8 + 8, true) !== 0,
        };
    });
}
