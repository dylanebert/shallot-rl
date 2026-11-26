import { createRequire } from "node:module";
import { CudaOp3Batch } from "@dylanebert/shallot-gpu-physics/cuda";
import { op3Model } from "@dylanebert/shallot-gpu-physics/rows";
import { type ForwardReward, OP3_ACTIONS, OP3_RESULT, op3Task } from "@dylanebert/shallot-rl/tasks";
import { cudaForwardParameters } from "./forward-reward";
import { native } from "./native";

function parameters(p: ReturnType<typeof op3Task>, distinctEndReasons = false) {
    const r = p.reward;
    const fields = {
        forward: cudaForwardParameters(p.forwardReward, distinctEndReasons, p.fall.height),
        dt: p.dt,
        episode: p.episodeSteps,
        actionScale: p.actionScale,
        bound: p.controlBound,
        lower: p.command.lower,
        upper: p.command.upper,
        zero: p.command.zeroProbability,
        hold: p.command.holdSteps,
        kickWait: p.kicks.waitSeconds,
        kickDuration: p.kicks.durationSeconds,
        kickVelocity: p.kicks.velocity,
        noise: p.noise,
        clip: p.observationClip,
        fallUp: p.fall.up,
        fallHeight: p.fall.height,
        floor: p.floor.halfExtent,
        floorDepth: p.floor.bottomDepth,
        rewardDt: r.dt,
        cap: r.cap,
        linearSigma: r.linearSigma,
        angularSigma: r.angularSigma,
        threshold: r.commandThreshold,
        units: r.commandUnits,
        terminationAge: r.terminationSteps,
        clearance: r.clearanceHeight,
        weights: Object.values(r.weights),
        centers: p.centers.flat(),
        joints: p.joints.flatMap((j) => [j.a, j.b, ...j.frame, j.home, j.kp, j.maxForce]),
        feet: p.feet.flatMap((f) => [
            f.body,
            ...f.site,
            ...f.boxes.flatMap((b) => [...b.center, ...b.halfExtents]),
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
    createOp3(
        pointers: object,
        row: Float64Array,
        result: object,
        layout: object,
        body: object,
        home: Float32Array,
    ): object;
    op3Command(handle: object, op: number, arg?: number | Float64Array): void;
}
const require = createRequire(import.meta.url);

export class CudaOp3Task {
    readonly physics: CudaOp3Batch;
    readonly params: ReturnType<typeof op3Task>;
    readonly resultLayout = OP3_RESULT;
    readonly actionWidth = OP3_ACTIONS;
    get bodyCount() {
        return this.params.physics.bodyCount;
    }
    private readonly addon: Addon;
    private actions?: bigint;
    private results?: bigint;
    private handle?: object;
    private disposed = false;

    constructor(
        readonly worlds: number,
        scale = 1,
        forward?: ForwardReward,
        distinctEndReasons = false,
    ) {
        this.addon = require(new URL("../build/go1.node", import.meta.url).pathname);
        this.params = op3Task(scale, forward);
        this.physics = new CudaOp3Batch(
            worlds,
            scale,
            forward?.race ? this.params.floor.halfExtent : undefined,
        );
        try {
            this.actions = native.actorTestBuffer(worlds * OP3_ACTIONS);
            this.results = native.deviceBuffer(worlds * OP3_RESULT.stride);
            const { row, layout } = parameters(this.params, distinctEndReasons);
            const home = Float32Array.from(
                op3Model(scale).flatMap((b) => [
                    ...b.position,
                    0,
                    ...b.rotation,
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
            this.handle = this.addon.createOp3(
                { worlds, ...this.physics.devicePointers(), ...this.devicePointers() },
                row,
                OP3_RESULT,
                layout,
                this.params.physics,
                home,
            );
            this.reset();
        } catch (error) {
            this.dispose();
            throw error;
        }
    }
    get episodeSteps() {
        return this.params.episodeSteps;
    }
    devicePointers() {
        if (!this.actions || !this.results) throw new Error("Disposed CUDA OP3 task");
        return { actions: this.actions, results: this.results };
    }
    private command(op: number, arg?: number | Float64Array) {
        if (!this.handle) throw new Error("Disposed CUDA OP3 task");
        if (arg === undefined) this.addon.op3Command(this.handle, op);
        else this.addon.op3Command(this.handle, op, arg);
    }
    reset(seed = 0) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.command(0, seed);
        this.physics.resetFromDevice();
        this.command(3);
    }
    setRaceTarget(target: number) {
        this.command(5, target);
    }

    setActions(actions: Float32Array) {
        if (actions.length !== this.worlds * OP3_ACTIONS)
            throw new Error("Invalid OP3 action shape");
        native.actorTestBuffer(actions.length, this.devicePointers().actions, actions);
    }
    step(beforeReset?: () => void, afterControl?: () => void) {
        this.command(1);
        afterControl?.();
        this.physics.step();
        this.evaluateBodies(beforeReset);
    }
    evaluateBodies(beforeReset?: () => void) {
        this.command(2);
        beforeReset?.();
        this.physics.resetFromDevice();
        this.command(3);
    }
    readResults() {
        return native.deviceBuffer(this.worlds * OP3_RESULT.stride, this.devicePointers().results);
    }
    readBodies() {
        const p = this.params.physics;
        return native.deviceBuffer(
            this.worlds * p.bodyCount * p.stride,
            this.physics.devicePointers().bodies,
        );
    }
    /** Unnoised commands and inert perturbation draws, for distribution fixtures. */
    diagnostics() {
        const rows = new Float64Array(this.worlds * 6);
        this.command(4, rows);
        return rows;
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
