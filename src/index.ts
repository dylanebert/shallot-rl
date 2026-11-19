import type {
    HostLearnerParameters,
    Learner,
    LearnerFactory,
    Parameters,
    PPOShape,
    RolloutBatch,
} from "@dylanebert/shallot-rl";
import {
    type ActorArguments,
    type Handle,
    type InitialState,
    type NativeState,
    native,
} from "./native";

export { CudaGo1Task } from "./go1-task";
export type { ActorArguments } from "./native";

/** Brax's PPO update on cuBLASLt in float32. Its state stays on the CUDA device;
 * each update takes one host crossing of the rollout batch, as shallot-rl's seam settles.
 */
export class CUDALearner implements Learner {
    private handle?: Handle;
    /** Host milliseconds of the last update: the batch's readback (both reads overlap; each
     * part ends when its read resolves), then upload and update. */
    readonly time = { read: 0, readRollout: 0, readValue: 0, update: 0 };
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
    act(args: ActorArguments) {
        native.act(this.live, args);
    }
    /** Every tensor the parity tests compare, including the last minibatch's intermediates. */
    read(): NativeState {
        return native.read(this.live);
    }
    /** The last update's milliseconds and launches by part, when SHALLOT_RL_CUDA_PROFILE is set. */
    profile(): Record<string, { ms: number; count: number }> {
        return native.profile(this.live);
    }
    readonly parameters: Parameters = {
        readHost: async (): Promise<HostLearnerParameters> => {
            const { weights, mean, variance, deviation, counters, metrics, valueNormalizer } =
                this.read();
            return {
                weights,
                mean,
                variance,
                deviation,
                counters,
                metrics,
                ...(valueNormalizer && { valueNormalizer }),
            };
        },
    };
    async update(batch: RolloutBatch) {
        const start = performance.now();
        const ended = <T>(part: "readRollout" | "readValue", read: Promise<T>) =>
            read.then((value) => {
                this.time[part] = performance.now() - start;
                return value;
            });
        const [{ rollout, noiseKey, permutation }, value] = await Promise.all([
            ended("readRollout", batch.readHost()),
            ended(
                "readValue",
                Promise.resolve(
                    this.shape.valueObservations === undefined
                        ? undefined
                        : batch.readValueObservations?.(),
                ),
            ),
        ]);
        const read = performance.now();
        native.update(this.live, rollout, noiseKey, permutation, value);
        this.time.read = read - start;
        this.time.update = performance.now() - read;
        return this.parameters;
    }
    dispose() {
        if (this.handle) native.destroy(this.handle);
        this.handle = undefined;
    }
}

export const createLearner: LearnerFactory = async (shape, initial) =>
    new CUDALearner(shape, await initial.readHost());
