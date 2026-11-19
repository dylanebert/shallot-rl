import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import * as d from "typegpu/data";
import { GO1_RESULT_LAYOUT } from "./go1-layout";
import type { Environment } from "./task";

export const HEADER_BYTES = 256;
export const GO1_RECORD_SHAPE = [GO1_RESULT_LAYOUT.observations, 12, 14] as const;
export const GO1_RESULT_WORDS = GO1_RESULT_LAYOUT.stride;
export function isGo1Record(header: Pick<RecordHeader, "shape">): boolean {
    return GO1_RECORD_SHAPE.every((count, i) => header.shape?.[i] === count);
}
export interface RecordHeader {
    format: "shallot-cartpole-1" | "shallot-task-1";
    /** Observation, action and body counts for task records. */
    shape?: [number, number, number];
    complete?: boolean;
    /** Environment steps per saved frame; legacy training records use 2048. */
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
export function recordHeader(
    env: Environment,
    worlds: number,
    policy: string,
    seed: number,
): RecordHeader {
    return recordHeaderFromCounts({
        resultBytes: d.sizeOf(env.resultSchema),
        actions: env.actions.size / (env.numEnvs * 4),
        bodies: env.physics.bodies.size / (env.numEnvs * BODY_LAYOUT.stride * 4),
        numEnvs: env.numEnvs,
        worlds,
        policy,
        seed,
    });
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
        resultBytes === GO1_RESULT_WORDS * 4 ? GO1_RECORD_SHAPE[0] : (resultBytes / 4 - 5) / 2,
        actions,
        bodies,
    ];
    const cartpole = shape[0] === 5 && shape[1] === 1 && shape[2] === 3;
    return {
        format: cartpole ? "shallot-cartpole-1" : "shallot-task-1",
        ...(cartpole ? {} : { shape }),
        ...(isGo1Record({ shape }) ? { stepsPerFrame: policy === "ppo" ? numEnvs : 1 } : {}),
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
        !Number.isInteger(header.worlds) ||
        header.worlds < 1 ||
        header.hz !== 60 ||
        header.bodyStride !== BODY_LAYOUT.stride ||
        header.position !== BODY_LAYOUT.position ||
        header.rotation !== BODY_LAYOUT.rotation ||
        header.resultBytes !==
            (isGo1Record(header) ? GO1_RESULT_WORDS : (header.shape?.[0] ?? 5) * 2 + 5) * 4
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
    /** Go1's body-local forward, left and yaw velocity targets for this transition. */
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
                : {}),
            reward: view.getFloat32(result + observations * 8, true),
            episodeStep: view.getUint32(result + observations * 8 + 12, true),
            ended:
                view.getUint32(result + observations * 8 + 4, true) !== 0 ||
                view.getUint32(result + observations * 8 + 8, true) !== 0,
        };
    });
}

/** Copies the first worlds into a device ring. Only drain maps, once per batch. */
export class RolloutRecorder {
    readonly header: RecordHeader;
    private readonly ring: GPUBuffer;
    private readonly readback: GPUBuffer;
    private count = 0;
    constructor(
        private readonly env: Environment,
        worlds = 4,
        readonly interval = 120,
        policy = "random",
        seed = 0,
    ) {
        if (
            !Number.isInteger(worlds) ||
            worlds < 1 ||
            worlds > env.numEnvs ||
            !Number.isInteger(interval) ||
            interval < 1
        )
            throw new Error(
                "Recording worlds and interval must be positive integers within the environment",
            );
        this.header = recordHeader(env, worlds, policy, seed);
        const size = frameBytes(this.header) * interval;
        this.ring = env.device.createBuffer({
            size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        this.readback = env.device.createBuffer({
            size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
    }
    encode(encoder: GPUCommandEncoder): void {
        if (this.count === this.interval) throw new Error("Drain record ring before reuse");
        let offset = this.count++ * frameBytes(this.header);
        const bodies =
            this.header.worlds * (this.header.shape?.[2] ?? 3) * this.header.bodyStride * 4;
        const actions = this.header.worlds * (this.header.shape?.[1] ?? 1) * 4;
        encoder.copyBufferToBuffer(this.env.physics.bodies, 0, this.ring, offset, bodies);
        offset += bodies;
        encoder.copyBufferToBuffer(this.env.actions, 0, this.ring, offset, actions);
        offset += actions;
        encoder.copyBufferToBuffer(
            this.env.results,
            0,
            this.ring,
            offset,
            this.header.worlds * this.header.resultBytes,
        );
    }
    async drain(): Promise<Uint8Array> {
        if (!this.count) return new Uint8Array();
        const size = this.count * frameBytes(this.header);
        const encoder = this.env.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.ring, 0, this.readback, 0, size);
        this.env.device.queue.submit([encoder.finish()]);
        await this.readback.mapAsync(GPUMapMode.READ, 0, size);
        const bytes = new Uint8Array(this.readback.getMappedRange(0, size)).slice();
        this.readback.unmap();
        this.count = 0;
        return bytes;
    }
    dispose(): void {
        this.ring.destroy();
        this.readback.destroy();
    }
}
