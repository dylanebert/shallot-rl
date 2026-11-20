import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { BODY_LAYOUT, humanoidModel } from "@dylanebert/shallot-gpu-physics";
import {
    CudaHumanoidBatch,
    type HumanoidDevicePointers,
} from "@dylanebert/shallot-gpu-physics/cuda";
import { HUMANOID_RESULT as R, HUMANOID_TASK as T } from "@dylanebert/shallot-rl/humanoid-task";
import { native } from "./native";

type Vec = readonly number[];
const cross = (a: Vec, b: Vec) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const dot = (a: Vec, b: Vec) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const inverse = (q: Vec) => [-q[0], -q[1], -q[2], q[3]];
const multiply = (a: Vec, b: Vec) => [
    ...cross(a, b).map((v, i) => v + a[3] * b[i] + b[3] * a[i]),
    a[3] * b[3] - dot(a.slice(0, 3), b.slice(0, 3)),
];
function rotate(q: Vec, v: Vec) {
    const t = cross(q, v).map((x) => 2 * x);
    const c = cross(q, t);
    return v.map((x, i) => x + q[3] * t[i] + c[i]);
}
function parameters() {
    const model = humanoidModel();
    const { termination } = T;
    const lanes = {
        ...T.layout,
        ...T.reward,
        actions: T.actions,
        observations: T.observations,
        torso: T.torso,
        episodeLength: T.episodeLength,
        firstBody: termination.firstBody,
        invalidReward: termination.reward,
        quaternion: termination.quaternion,
        vectors: termination.vectors,
        bodyStride: BODY_LAYOUT.stride,
        position: BODY_LAYOUT.position,
        rotation: BODY_LAYOUT.rotation,
        linearVelocity: BODY_LAYOUT.linearVelocity,
        angularVelocity: BODY_LAYOUT.angularVelocity,
        head: T.head,
        landmarks: T.extremities.flatMap((p) => [
            p.body,
            ...("offset" in p ? p.offset : [0, 0, 0]),
        ]),
        bodies: model.bodies.flatMap((b) => [...b.center, b.mass]),
        groups: T.jointGroups.flatMap((group) => {
            const first = model.motors[group[0]];
            const last = model.motors[group[group.length - 1]];
            if (!("axis" in first) || !("axis" in last))
                throw new Error("Missing humanoid endpoint axis");
            const rest = multiply(
                inverse(model.bodies[first.a].rotation),
                model.bodies[first.b].rotation,
            );
            const a = rotate(inverse(rest), first.axis);
            const c = last.axis;
            const middle = model.motors[group[1]];
            const sign = group.length === 3 && "sign" in middle ? middle.sign : 1;
            const normal = group.length === 3 ? cross(a, c) : cross(c, a);
            const norm = Math.hypot(...normal);
            const b = group.length === 1 ? [0, 0, 0] : normal.map((v) => (sign * v) / norm);
            return [
                first.a,
                first.b,
                group.length,
                sign,
                dot(cross(a, b), c),
                ...inverse(rest),
                ...first.axis,
                ...a,
                ...b,
                ...c,
            ];
        }),
    };
    const values: number[] = [];
    const layout: Record<string, number> = {};
    for (const [key, value] of Object.entries(lanes)) {
        layout[key] = values.length;
        if (typeof value === "number") values.push(value);
        else values.push(...value);
    }
    layout.stride = values.length;
    return { values: Float64Array.from(values), layout, bodyCount: model.bodies.length };
}

interface Addon {
    createHumanoid(
        pointers: HumanoidDevicePointers & { worlds: number; results: bigint },
        params: Float64Array,
        result: typeof R,
        layout: Record<string, number>,
    ): object;
    humanoidCommand(handle: object, command: number): void;
}
const require = createRequire(import.meta.url);
const Command = { Reset: 0, Evaluate: 1, Observe: 2 } as const;

export class CudaHumanoidTask {
    readonly physics: CudaHumanoidBatch;
    readonly actionWidth = T.actions;
    readonly episodeSteps = T.episodeLength;
    readonly resultLayout = R;
    readonly bodyCount: number;
    private readonly addon: Addon;
    private results?: bigint;
    private handle?: object;
    private disposed = false;

    constructor(readonly worlds: number) {
        this.addon = require(fileURLToPath(new URL("../build/go1.node", import.meta.url)));
        const { values, layout, bodyCount } = parameters();
        this.bodyCount = bodyCount;
        this.physics = new CudaHumanoidBatch(worlds);
        try {
            this.results = native.deviceBuffer(worlds * R.stride);
            this.handle = this.addon.createHumanoid(
                { worlds, ...this.physics.devicePointers(), results: this.results },
                values,
                R,
                layout,
            );
            this.reset();
        } catch (error) {
            this.dispose();
            throw error;
        }
    }

    devicePointers() {
        if (!this.results) throw new Error("Disposed CUDA humanoid task");
        // The actor writes into the physics batch's actuator rows directly.
        return { actions: this.physics.devicePointers().actions, results: this.results };
    }

    private command(op: number) {
        if (!this.handle) throw new Error("Disposed CUDA humanoid task");
        this.addon.humanoidCommand(this.handle, op);
    }

    reset(seed: number = T.reset.defaultSeed) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.command(Command.Reset);
        this.physics.resetFromDevice();
        this.command(Command.Observe);
    }

    setActions(actions: Float32Array) {
        this.physics.setActions(actions);
    }

    evaluateBodies(beforeReset?: () => void) {
        this.command(Command.Evaluate);
        beforeReset?.();
        this.physics.resetFromDevice();
        this.command(Command.Observe);
    }

    step(beforeReset?: () => void, beforeEvaluation?: () => void) {
        this.physics.step();
        beforeEvaluation?.();
        this.evaluateBodies(beforeReset);
    }

    readResults() {
        const rows = native.deviceBuffer(this.worlds * R.stride, this.devicePointers().results);
        return new Uint32Array(rows.buffer, rows.byteOffset, rows.length);
    }

    readBodies() {
        return native.deviceBuffer(
            this.worlds * this.bodyCount * BODY_LAYOUT.stride,
            this.physics.devicePointers().bodies,
        );
    }

    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        if (this.results) native.deviceBuffer(0, this.results);
        this.results = undefined;
        this.handle = undefined;
        this.physics.dispose();
    }
}
