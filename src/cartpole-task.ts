import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";
import {
    type CartpoleDevicePointers,
    CudaCartpoleBatch,
} from "@dylanebert/shallot-gpu-physics/cuda";
import { CARTPOLE_RESULT_LAYOUT as R, CARTPOLE_TASK as T } from "@dylanebert/shallot-rl";
// The pinned shallot-rl shares these constants with replay but does not export them.
import { CARTPOLE_RANDOM } from "../node_modules/@dylanebert/shallot-rl/src/cartpole-task";
import { native } from "./native";

const require = createRequire(import.meta.url);

function parameters() {
    const { reset, action, reward, termination, observation } = T;
    const { hashA, hashB, increment, uniformShift, uniformScale } = CARTPOLE_RANDOM;
    const floats = {
        ...reset,
        low: action.low,
        high: action.high,
        forceScale: action.forceScale,
        ...reward,
        gaussian: -2 * Math.log(0.1), // Playground Gaussian tolerance at the margin.
        phaseWidth: 2 * Math.PI,
        uniformScale,
    };
    const ints = {
        episodeLength: T.episodeLength,
        ...termination,
        hashA,
        hashB,
        increment,
        uniformShift,
        ...observation,
        actionSize: action.size,
    };
    const names = [...Object.keys(floats), ...Object.keys(ints)];
    const words = new Uint32Array(names.length);
    const f = new Float32Array(words.buffer);
    f.set(Object.values(floats));
    words.set(Object.values(ints), Object.keys(floats).length);
    const layout = Object.fromEntries(names.map((name, i) => [name, i]));
    return { words, layout: { ...layout, stride: words.length } };
}

const Command = { Start: 0, Force: 1, Evaluate: 2, Observe: 3, WriteActions: 4 } as const;
interface Addon {
    createCartpole(
        pointers: CartpoleDevicePointers & { worlds: number; actions: bigint; results: bigint },
        params: Uint32Array,
        result: typeof R,
        body: typeof BODY_LAYOUT & { count: number; cart: number; pole: number },
        paramsLayout: Record<string, number>,
    ): object;
    cartpoleCommand(handle: object, command: number, arg: number | Float32Array): void;
}

export class CudaCartpoleTask {
    readonly physics: CudaCartpoleBatch;
    readonly bodyCount: number;
    readonly actionWidth = T.action.size;
    readonly resultLayout = R;
    readonly episodeSteps = T.episodeLength;
    private readonly addon: Addon;
    private handle?: object;
    private actions?: bigint;
    private results?: bigint;
    private disposed = false;

    constructor(readonly worlds: number) {
        this.addon = require(fileURLToPath(new URL("../build/go1.node", import.meta.url)));
        const { words, layout } = parameters();
        this.physics = new CudaCartpoleBatch(worlds);
        try {
            const { bodies, joints } = this.physics.rows(1);
            this.bodyCount = bodies.length / BODY_LAYOUT.stride;
            this.actions = native.deviceBuffer(worlds * T.action.size);
            this.results = native.deviceBuffer(worlds * R.stride);
            this.handle = this.addon.createCartpole(
                { worlds, ...this.physics.devicePointers(), ...this.devicePointers() },
                words,
                R,
                {
                    ...BODY_LAYOUT,
                    count: this.bodyCount,
                    cart: joints[1],
                    pole: joints[joints.length / 2 + 1],
                },
                layout,
            );
            this.reset();
        } catch (error) {
            this.dispose();
            throw error;
        }
    }

    devicePointers() {
        if (!this.actions || !this.results) throw new Error("Disposed CUDA Cartpole task");
        return { actions: this.actions, results: this.results };
    }

    private command(op: number, arg: number | Float32Array = 0) {
        if (!this.handle) throw new Error("Disposed CUDA Cartpole task");
        this.addon.cartpoleCommand(this.handle, op, arg);
    }

    reset(seed = 0) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("Invalid Cartpole seed");
        this.command(Command.Start, seed);
        this.physics.resetFromDevice();
        this.command(Command.Observe);
    }

    setActions(actions: Float32Array) {
        this.command(Command.WriteActions, actions);
    }

    evaluateBodies(beforeReset?: () => void) {
        this.command(Command.Evaluate);
        beforeReset?.();
        this.physics.resetFromDevice();
        this.command(Command.Observe);
    }

    step(beforeReset?: () => void, beforeEvaluation?: () => void) {
        this.command(Command.Force);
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
        if (this.actions) native.deviceBuffer(0, this.actions);
        this.results = this.actions = undefined;
        this.handle = undefined;
        this.physics.dispose();
    }
}
