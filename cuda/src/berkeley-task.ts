import { createRequire } from "node:module";
import { CudaBerkeleyHumanoidBatch } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    BERKELEY_RESULT,
    berkeleyTask,
    type ForwardReward,
    forwardMinimumHeight,
    BERKELEY_TASK as T,
} from "@dylanebert/shallot-rl/tasks";
import { cudaForwardParameters } from "./forward-reward";
import { native } from "./native";

function parameters(forward?: ForwardReward, distinctEndReasons = false) {
    const p = berkeleyTask(forward);
    const fields = {
        forward: cudaForwardParameters(
            p.forwardReward,
            distinctEndReasons,
            forwardMinimumHeight(T.root[1]),
        ),
        dt: T.dt,
        episodeSteps: T.episodeSteps,
        actionScale: T.actionScale,
        commandRange: T.command.range,
        zeroProbability: T.command.zeroProbability,
        commandSteps: Math.round(T.command.holdSeconds * T.hz),
        pushInterval: T.pushes.interval,
        pushMagnitude: T.pushes.magnitude,
        translation: T.reset.translation,
        halfYaw: T.reset.halfYaw,
        poseScale: T.reset.poseScale,
        velocity: T.reset.velocity,
        initialPhase: T.gait.initialPhase,
        frequency: T.gait.frequency,
        noise: [
            ...Array(3).fill(T.noise.linear),
            ...Array(3).fill(T.noise.gyro),
            ...Array(3).fill(T.noise.gravity),
            ...T.noise.angle,
            ...T.noise.angle,
            ...Array(12).fill(T.noise.rate),
        ],
        floorExtent: p.floor.halfExtent,
        floorBottom: T.floor.bottom,
        floorTop: T.floor.top,
        footExtent: T.foot.halfExtents,
        footBody: T.foot.bodies,
        gravity: T.physics.gravity,
        rewardDt: T.reward.dt,
        rewardCap: T.reward.cap,
        sigma: T.reward.trackingSigma,
        threshold: T.reward.commandThreshold,
        heightTarget: T.reward.heightTarget,
        swingHeight: T.reward.swingHeight,
        phaseSigma: T.reward.phaseSigma,
        airTime: T.reward.airTime,
        softLimitFactor: T.reward.softLimitFactor,
        weights: Object.values(T.reward.weights),
        root: T.root,
        rootRotation: T.rootRotation,
        centers: T.centers.flat(),
        joints: T.joints.flatMap((j) => [
            j.parent,
            j.child,
            ...j.frameA,
            ...j.frameB,
            ...j.offset,
            ...j.rest,
            ...j.localFrame,
            ...j.anchor,
            j.midpoint,
            ...j.range,
            j.kp,
            j.maxForce,
            j.home,
            Number(j.hipDeviation),
            Number(j.kneeDeviation),
            j.poseWeight,
        ]),
    };
    const row: number[] = [];
    const layout: Record<string, number> = {};
    for (const [key, value] of Object.entries(fields)) {
        layout[key] = row.length;
        if (typeof value === "number") row.push(value);
        else row.push(...value);
    }
    layout.stride = row.length;
    return { row: Float64Array.from(row), layout };
}

interface Addon {
    createBerkeley(
        pointers: object,
        row: Float64Array,
        result: typeof BERKELEY_RESULT,
        layout: Record<string, number>,
    ): object;
    berkeleyCommand(handle: object, op: number, ...args: (number | bigint | Float64Array)[]): void;
}
const require = createRequire(import.meta.url);

export class CudaBerkeleyTask {
    readonly physics: CudaBerkeleyHumanoidBatch;
    readonly resultLayout = BERKELEY_RESULT;
    readonly actionWidth = T.joints.length;
    readonly episodeSteps = T.episodeSteps;
    readonly bodyCount = T.physics.bodyCount;
    private readonly addon: Addon;
    private actions?: bigint;
    private results?: bigint;
    private handle?: object;
    private disposed = false;

    constructor(
        readonly worlds: number,
        forward?: ForwardReward,
        distinctEndReasons = false,
    ) {
        this.addon = require(new URL("../build/go1.node", import.meta.url).pathname);
        this.physics = new CudaBerkeleyHumanoidBatch(
            worlds,
            forward?.race ? berkeleyTask(forward).floor.halfExtent : undefined,
        );
        try {
            this.actions = native.actorTestBuffer(worlds * this.actionWidth);
            this.results = native.deviceBuffer(worlds * BERKELEY_RESULT.stride);
            const { row, layout } = parameters(forward, distinctEndReasons);
            this.handle = this.addon.createBerkeley(
                { worlds, ...this.physics.devicePointers(), ...this.devicePointers() },
                row,
                BERKELEY_RESULT,
                layout,
            );
            this.reset();
        } catch (error) {
            this.dispose();
            throw error;
        }
    }
    devicePointers() {
        if (!this.actions || !this.results) throw new Error("Disposed CUDA Berkeley task");
        return { actions: this.actions, results: this.results };
    }
    private command(op: number, ...args: (number | bigint | Float64Array)[]) {
        if (!this.handle) throw new Error("Disposed CUDA Berkeley task");
        this.addon.berkeleyCommand(this.handle, op, ...args);
    }
    reset(seed = 0) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.command(0, seed);
        this.physics.resetFromDevice();
        this.command(3);
    }
    setRaceTarget(target: number) {
        this.command(8, target);
    }

    setActions(actions: Float32Array) {
        if (actions.length !== this.worlds * this.actionWidth)
            throw new Error("Invalid Berkeley action shape");
        native.actorTestBuffer(actions.length, this.devicePointers().actions, actions);
    }
    step(beforeReset?: () => void, afterControl?: () => void) {
        this.command(1);
        afterControl?.();
        this.physics.step();
        this.evaluateBodies(beforeReset);
    }
    /** Evaluate finalized body rows before applying any masked resets. */
    evaluateBodies(beforeReset?: () => void) {
        this.command(2);
        beforeReset?.();
        this.physics.resetFromDevice();
        this.command(3);
    }
    readResults() {
        const r = native.deviceBuffer(
            this.worlds * BERKELEY_RESULT.stride,
            this.devicePointers().results,
        );
        return new Uint32Array(r.buffer, r.byteOffset, r.length);
    }
    readBodies() {
        return native.deviceBuffer(
            this.worlds * this.bodyCount * T.physics.stride,
            this.physics.devicePointers().bodies,
        );
    }
    setFixtureClocks(world: number, episode: number, command: number, push: number) {
        this.command(6, world, episode, command, push);
    }
    resetDiagnostics() {
        const rows = new Float64Array(this.worlds * 2);
        this.command(5, rows);
        return rows;
    }
    eventCounts() {
        const rows = new Float64Array(this.worlds * 3);
        this.command(7, rows);
        return rows;
    }
    controlOnly() {
        this.command(1);
    }
    captureValueInto(time: number, steps: number, output: bigint) {
        this.command(4, output, steps, time);
    }
    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        this.handle = undefined;
        if (this.actions) native.actorTestBuffer(0, this.actions);
        if (this.results) native.deviceBuffer(0, this.results);
        this.actions = this.results = undefined;
        this.physics.dispose();
    }
}
