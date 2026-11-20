import type { PPOShape } from "@dylanebert/shallot-rl/tasks";
import {
    type ActorArguments,
    type Handle,
    type InitialState,
    type NativeState,
    native,
    type RolloutStep,
} from "./native";

/** Brax's float32 PPO update over device rollouts. */
export class CUDALearner {
    private handle?: Handle;
    constructor(
        readonly shape: PPOShape,
        state: InitialState,
    ) {
        this.handle = native.create(shape, state);
    }
    private get live() {
        if (!this.handle) throw new Error("CUDA learner was disposed");
        return this.handle;
    }
    /** Enqueue on the task's legacy stream. Pointers are borrowed device storage;
     * strides and offsets are in float32 words, and actions are packed by world. */
    act(args: ActorArguments, testDraws?: bigint) {
        native.act(this.live, args, testDraws);
    }
    /** Capture observations and act before stepping, then capture reward, flags and terminal rows. */
    rolloutBefore(step: RolloutStep) {
        native.rolloutStep(this.live, step, false);
    }
    rolloutAfter(step: RolloutStep) {
        native.rolloutStep(this.live, step, true);
    }
    /** Borrow a critic destination for one chunk, valid until this learner is disposed. */
    criticShard(worlds: number, chunk: number) {
        return native.criticShard(this.live, worlds, chunk);
    }
    /** Draw from the same counter as the rollout, then advance it once for the next iteration. */
    rolloutDraws(state: { readonly seed: number; counter: number }) {
        const { seed, counter } = state;
        native.rolloutDraws(this.live, seed, counter);
        state.counter = (counter + 1) >>> 0;
        return (seed + Math.imul(counter, 0x9e3779b9)) >>> 0;
    }
    updateDevice(worlds: number, noiseKey: number) {
        native.updateDevice(this.live, worlds, noiseKey);
    }
    /** Test-only fixture injection into the device input buffers. */
    writeRolloutForTest(rollout: Float32Array, permutation: Uint32Array, critic?: Float32Array) {
        native.rolloutTestWrite(this.live, rollout, permutation, critic);
    }
    readRolloutForTest(worlds: number) {
        const critic = this.shape.valueObservations
            ? native.rolloutTestRead(this.live, worlds, 2)
            : undefined;
        const cells = worlds * (this.shape.steps + 1) * (this.shape.valueObservations ?? 0);
        return {
            rollout: native.rolloutTestRead(this.live, worlds, 0),
            permutation: native.rolloutTestRead(this.live, worlds, 1),
            critic:
                critic &&
                Array.from({ length: this.shape.trajectories / worlds }, (_, i) =>
                    critic.subarray(i * cells, (i + 1) * cells),
                ),
        };
    }
    readCheckpointState() {
        return native.read(this.live, 1);
    }
    readMetrics() {
        return native.read(this.live, 2);
    }
    /** Every tensor the parity tests compare, including the last minibatch's intermediates. */
    read(): NativeState {
        return native.read(this.live);
    }
    /** The last update's milliseconds and launches by part, when SHALLOT_RL_CUDA_PROFILE is set. */
    profile(): Record<string, { ms: number; count: number }> {
        return native.profile(this.live);
    }
    dispose() {
        if (this.handle) native.destroy(this.handle);
        this.handle = undefined;
    }
}
