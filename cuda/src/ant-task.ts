import { createRequire } from "node:module";
import { type AntDevicePointers, CudaAntBatch } from "@dylanebert/shallot-gpu-physics/cuda";
import { antModel, BODY_LAYOUT, conjugate, qmul } from "@dylanebert/shallot-gpu-physics/rows";
import { antTask, ANT_RESULT_LAYOUT as R } from "@dylanebert/shallot-rl/tasks";
import { native } from "./native";

function parameters(scale: number) {
    const model = antModel(scale);
    const root = model.bodies[0];
    const task = antTask(scale);
    const bodyCount = model.bodies.length + 1;
    const lanes = {
        ...task,
        bodyCount,
        bodyStride: BODY_LAYOUT.stride,
        position: BODY_LAYOUT.position,
        rotation: BODY_LAYOUT.rotation,
        linearVelocity: BODY_LAYOUT.linearVelocity,
        angularVelocity: BODY_LAYOUT.angularVelocity,
        up: root.rotation,
        rootPosition: root.position,
        centers: model.bodies.flatMap((body) => body.center),
        // Generalized coordinates follow joint order, not actuator order.
        joints: model.joints.flatMap(({ a, b, axis, anchorA }) => {
            const rel = qmul(conjugate(model.bodies[a - 1].rotation), model.bodies[b - 1].rotation);
            const home =
                2 *
                Math.atan2(
                    axis.reduce((sum, x, i) => sum + x * rel[i], 0),
                    rel[3],
                );
            return [a, b, ...axis, ...anchorA, home];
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
    return { values: Float64Array.from(values), layout, bodyCount, task };
}

interface Addon {
    createAnt(
        pointers: AntDevicePointers & { worlds: number; results: bigint },
        params: Float64Array,
        result: typeof R,
        layout: Record<string, number>,
    ): object;
    antCommand(handle: object, command: number, seed?: number): void;
}
const require = createRequire(import.meta.url);
const Command = { Reset: 0, Evaluate: 1, Observe: 2 } as const;

export class CudaAntTask {
    readonly physics: CudaAntBatch;
    readonly actionWidth: number;
    readonly episodeSteps: number;
    readonly resultLayout = R;
    readonly bodyCount: number;
    private readonly addon: Addon;
    private results?: bigint;
    private handle?: object;
    private disposed = false;

    constructor(
        readonly worlds: number,
        scale = 1,
    ) {
        this.addon = require(new URL("../build/go1.node", import.meta.url).pathname);
        const { values, layout, bodyCount, task } = parameters(scale);
        this.actionWidth = task.actions;
        this.episodeSteps = task.episodeSteps;
        this.bodyCount = bodyCount;
        this.physics = new CudaAntBatch(worlds, scale);
        try {
            this.results = native.deviceBuffer(worlds * R.stride);
            this.handle = this.addon.createAnt(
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
        if (!this.results) throw new Error("Disposed CUDA Ant task");
        return { actions: this.physics.devicePointers().actions, results: this.results };
    }

    private command(op: number, seed?: number) {
        if (!this.handle) throw new Error("Disposed CUDA Ant task");
        if (seed === undefined) this.addon.antCommand(this.handle, op);
        else this.addon.antCommand(this.handle, op, seed);
    }

    private resetMaskedWorlds() {
        this.physics.resetFromDevice();
        this.command(Command.Observe);
    }

    reset(seed = 0) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.command(Command.Reset, seed);
        this.resetMaskedWorlds();
    }

    setActions(actions: Float32Array) {
        this.physics.setActions(actions);
    }

    /** Evaluate finalized rows; the optional callback sees them before masked resets. */
    evaluateBodies(beforeReset?: () => void) {
        this.command(Command.Evaluate);
        beforeReset?.();
        this.resetMaskedWorlds();
    }

    step(beforeReset?: () => void) {
        this.physics.step();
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
