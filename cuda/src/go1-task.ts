import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import {
    CudaGo1Batch,
    CudaPositionBatch,
    type Go1DevicePointers,
} from "@dylanebert/shallot-gpu-physics/cuda";
import {
    BODY_LAYOUT,
    GO1_HOME,
    GO1_KP,
    go1Joints,
    go1Model,
    go1Rows,
} from "@dylanebert/shallot-gpu-physics/rows";
import {
    type ForwardReward,
    forwardMinimumHeight,
    go1Task,
    GO1_HISTORY_LAYOUT as H,
    GO1_RESULT_LAYOUT as R,
    GO1_TASK as task,
} from "@dylanebert/shallot-rl/tasks";
import { cudaForwardParameters } from "./forward-reward";

// Offsets in float64 lanes. The native addon verifies the row at create.
function parameters(forward?: ForwardReward, distinctEndReasons = false) {
    const model = go1Model();
    const torso = model.findIndex((b) => b.parent < 0) + 1;
    const {
        command,
        reset,
        observationNoise: noise,
        floor,
        reward,
        forwardReward,
    } = go1Task(forward);
    const lever = (body: number, site: readonly number[]) =>
        site.map((x, i) => x - model[body - 1].center[i]);
    const w = reward.weights;
    const fields = {
        forward: cudaForwardParameters(
            forwardReward,
            distinctEndReasons,
            forwardMinimumHeight(model[torso - 1].position[1]),
        ),
        commandRange: command.range,
        nonzero: command.nonzeroProbability,
        replace: [command.replaceProbability],
        meanWait: [command.meanWaitSteps],
        translation: [reset.translation],
        halfYaw: [reset.halfYaw],
        linear: [reset.linearVelocity],
        angular: [reset.angularVelocity],
        pivot: [reset.pivotHeight],
        noise: Array.from({ length: 33 }, (_, k) =>
            k < 3
                ? noise.linear
                : k < 6
                  ? noise.gyro
                  : k < 9
                    ? noise.gravity
                    : k < 21
                      ? noise.jointAngle
                      : noise.jointRate,
        ),
        actionScale: [task.actionScale],
        driveGain: [GO1_KP],
        imuLever: lever(torso, task.imuSite),
        floorExtent: [floor.halfExtent],
        floorBottom: [floor.bottom],
        floorTop: [floor.top],
        radius: [task.footRadius],
        gravity: [task.gravity],
        hz: [task.controlHz],
        dt: [task.controlDt],
        episodeSteps: [task.episodeSteps],
        rewardDt: [reward.dt],
        rewardCap: [reward.cap],
        moving: [reward.commandThreshold],
        sigma: [reward.trackingSigma],
        swingHeight: [reward.swingHeight],
        airTime: [reward.airTime],
        weights: [
            w.linearTracking,
            w.yawTracking,
            w.verticalVelocity,
            w.horizontalSpin,
            w.tilt,
            w.standStill,
            w.fall,
            w.pose,
            w.force,
            w.actionRate,
            w.power,
            w.slip,
            w.clearance,
            w.swing,
            w.air,
            w.limits,
        ],
        pose: model.flatMap((b) => [...b.position, ...b.rotation, ...b.center]),
        joint: model.flatMap((b, i) => {
            const h = b.hinge;
            if (!h) return [];
            return [
                b.parent + 1,
                i + 1,
                ...h.axis,
                b.midpoint,
                ...h.range,
                h.maxForce,
                GO1_HOME[i - 1],
                ...h.range.map((x) =>
                    Math.fround(Math.fround(x) * Math.fround(reward.softLimitFactor)),
                ),
                i % 3 === 0 ? reward.kneePoseFactor : 1,
            ];
        }),
        foot: task.footBodies.flatMap((b) => [b, ...lever(b, task.footSite)]),
        bodyCount: [model.length + 1],
        resetBodyCount: [model.length],
        targetCount: [GO1_HOME.length],
        bodyStride: [BODY_LAYOUT.stride],
        position: [BODY_LAYOUT.position],
        rotation: [BODY_LAYOUT.rotation],
        linearVelocity: [BODY_LAYOUT.linearVelocity],
        angularVelocity: [BODY_LAYOUT.angularVelocity],
        torso: [torso],
    };
    const values: number[] = [];
    const layout: Record<string, number> = {};
    for (const [name, lanes] of Object.entries(fields)) {
        layout[name] = values.length;
        values.push(...lanes);
    }
    layout.stride = values.length;
    return {
        layout,
        row: new Float64Array(values),
        bodyWords: fields.bodyCount[0] * BODY_LAYOUT.stride,
    };
}

const Command = {
    Initialize: 0,
    Control: 1,
    Transition: 2,
    CacheFirst: 3,
    WriteActions: 4,
    Read: 5,
    WriteHistory: 6,
    ValueCapture: 7,
    Dispose: 8,
    AllocateRollout: 9,
    Retain: 10,
    ReadRollout: 11,
    CreateEvents: 12,
    MarkEvent: 13,
    ReadEvents: 14,
    DevicePointers: 15,
    BorrowEvent: 16,
    SetRaceTarget: 17,
} as const;
interface Addon {
    createTask(
        worlds: number,
        physics: Go1DevicePointers,
        data: Float64Array,
        valueSteps: number,
        result: typeof R,
        history: typeof H,
        params: Record<string, number>,
    ): object;
    taskCommand(handle: object, command: typeof Command.BorrowEvent, index: number): bigint;
    taskCommand(
        handle: object,
        command: number,
        arg?: number | Float32Array,
        data?: Uint32Array | Float32Array | bigint,
        steps?: number,
    ): { results: bigint; actions: bigint } | undefined;
}

/** Flat Go1 joystick task and its physics batch, ordered on CUDA's legacy stream. */
export class CudaGo1Task {
    readonly physics: CudaPositionBatch;
    readonly bodyCount = go1Model().length + 1;
    readonly actionWidth = GO1_HOME.length;
    readonly resultLayout = R;
    readonly episodeSteps = task.episodeSteps;
    private readonly addon: Addon;
    private handle?: object;
    private disposed = false;
    private readonly bodyWords: number;

    constructor(
        readonly worlds: number,
        readonly valueSteps = 0,
        forward?: ForwardReward,
        distinctEndReasons = false,
    ) {
        if (!Number.isSafeInteger(valueSteps) || valueSteps < 0 || valueSteps > 0xffffffff)
            throw new Error("Invalid Go1 value rollout length");
        const path = new URL("../build/go1.node", import.meta.url).pathname;
        if (!existsSync(path)) throw new Error(`${path} is missing; run bun run build`);
        this.addon = createRequire(import.meta.url)(path);
        const { row, layout, bodyWords } = parameters(forward, distinctEndReasons);
        this.bodyWords = bodyWords;
        if (forward?.race) {
            const model = go1Model();
            this.physics = new CudaPositionBatch(
                worlds,
                go1Rows(go1Task(forward).floor.halfExtent),
                go1Joints(model),
                GO1_HOME,
                (i) => ({ ...model[i].hinge!, midpoint: model[i].midpoint, kp: GO1_KP }),
            );
        } else this.physics = new CudaGo1Batch(worlds);
        try {
            this.handle = this.addon.createTask(
                worlds,
                this.physics.devicePointers(),
                row,
                valueSteps,
                R,
                H,
                layout,
            );
            this.reset();
        } catch (error) {
            this.dispose();
            throw error;
        }
    }

    private command(op: number, arg?: number | Float32Array, data?: Uint32Array | Float32Array) {
        if (!this.handle) throw new Error("Go1 task is disposed");
        return this.addon.taskCommand(this.handle, op, arg, data);
    }

    /** Borrowed CUDA pointers, valid until this task is disposed. */
    devicePointers() {
        return this.command(Command.DevicePointers)!;
    }

    reset(seed = 0) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.command(Command.Initialize, seed);
        this.physics.resetFromDevice();
        this.command(Command.CacheFirst);
    }

    setRaceTarget(target: number) {
        this.command(Command.SetRaceTarget, target);
    }

    setActions(actions: Float32Array) {
        this.command(Command.WriteActions, actions);
    }

    step(beforeReset?: () => void, mark?: (index: number) => void) {
        this.runStep(beforeReset, mark);
    }

    private runStep(beforeReset?: () => void, mark?: (index: number) => void) {
        mark?.(0);
        this.command(Command.Control);
        mark?.(1);
        this.physics.step();
        mark?.(2);
        this.command(Command.Transition);
        mark?.(3);
        try {
            beforeReset?.();
        } finally {
            this.physics.resetFromDevice();
        }
        mark?.(4);
    }

    allocateRollout(steps: number) {
        if (!Number.isInteger(steps) || steps < 1 || steps > 0xffffffff)
            throw new Error("Invalid Go1 rollout length");
        this.command(Command.AllocateRollout, steps);
        this.rolloutSteps = steps;
    }

    private rolloutSteps = 0;

    retain(step: number) {
        if (!Number.isInteger(step) || step < 0 || step >= this.rolloutSteps)
            throw new Error("Invalid Go1 rollout step");
        this.command(Command.Retain, step);
    }

    readRollout() {
        if (!this.rolloutSteps) throw new Error("Go1 rollout is not allocated");
        const words = R.observations + R.valueObservations + 3;
        const rollout = new Uint32Array(this.worlds * this.rolloutSteps * words);
        this.command(Command.ReadRollout, 0, rollout);
        return rollout;
    }

    profileRetainedStep() {
        if (!this.rolloutSteps) throw new Error("Go1 rollout is not allocated");
        this.command(Command.CreateEvents, 6);
        const mark = (index: number) => this.command(Command.MarkEvent, index);
        this.runStep(undefined, mark);
        this.retain(0);
        mark(5);
        const ms = new Float32Array(5);
        this.command(Command.ReadEvents, ms.length, ms);
        return { control: ms[0], physics: ms[1], transition: ms[2], reset: ms[3], retain: ms[4] };
    }

    /** Allocate legacy-stream timing markers, and borrow their handles until disposal. */
    rolloutTiming(count: number) {
        const handle = this.handle;
        if (!handle) throw new Error("Go1 task is disposed");
        this.command(Command.CreateEvents, count);
        return {
            events: Array.from({ length: count }, (_, i) =>
                this.addon.taskCommand(handle, Command.BorrowEvent, i),
            ),
            mark: (index: number) => this.command(Command.MarkEvent, index),
            read: (intervals = count - 1) => {
                const ms = new Float32Array(intervals);
                this.command(Command.ReadEvents, ms.length, ms);
                return ms;
            },
        };
    }

    readBodies() {
        const bodies = new Float32Array(this.worlds * this.bodyWords);
        this.command(Command.Read, 0, bodies);
        return bodies;
    }

    readResult() {
        const result = new Float32Array(this.worlds * R.stride);
        this.command(Command.Read, 1, result);
        return result;
    }

    readHistory() {
        const history = new Uint32Array(this.worlds * H.stride);
        this.command(Command.Read, 2, history);
        return history;
    }

    writeHistory(wordOffset: number, words: Uint32Array) {
        if (
            !Number.isSafeInteger(wordOffset) ||
            wordOffset < 0 ||
            wordOffset > this.worlds * H.stride
        )
            throw new Error("Invalid Go1 history offset");
        this.command(Command.WriteHistory, wordOffset, words);
    }

    captureValue(time: number) {
        if (!this.valueSteps || !Number.isInteger(time) || time < 0 || time > this.valueSteps)
            throw new Error("Invalid Go1 value capture time");
        this.command(Command.ValueCapture, time);
    }

    /** Capture into a borrowed learner shard on the legacy stream. */
    captureValueInto(time: number, steps: number, target: bigint) {
        if (!this.handle) throw new Error("Go1 task is disposed");
        this.addon.taskCommand(this.handle, Command.ValueCapture, time, target, steps);
    }

    readValues() {
        const values = new Float32Array(this.worlds * (this.valueSteps + 1) * R.valueObservations);
        this.command(Command.Read, 3, values);
        return values;
    }

    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        if (this.handle) {
            this.command(Command.Dispose);
            this.handle = undefined;
        }
        this.physics.dispose();
    }
}
