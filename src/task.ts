import type { AnyWgslData } from "typegpu/data";
import { CartpoleBalance as Cartpole } from "./cartpole";
import { CARTPOLE_TASK } from "./cartpole-task";

/** Packed results: observation, final observation, reward, terminated, truncated,
 * episode steps, task state, then optional task-specific channels. */
export interface Task {
    readonly observations: number;
    /** Distinct critic observation, when present, in f32 words of each result row. */
    readonly valueObservation?: {
        readonly size: number;
        readonly offset: number;
        readonly final: number;
    };
    readonly actions: number;
    readonly episodeLength: number;
    create(device: GPUDevice, worlds: number): Environment;
}
export interface Environment {
    readonly device: GPUDevice;
    readonly numEnvs: number;
    readonly actions: GPUBuffer;
    readonly results: GPUBuffer;
    readonly resultSchema: AnyWgslData;
    readonly physics: { readonly bodies: GPUBuffer };
    reset(seed?: number): GPUBuffer;
    encode(encoder: GPUCommandEncoder): void;
    /** Capture a completed transition before autoreset replaces its poses. */
    encodeBeforeReset?(
        encoder: GPUCommandEncoder,
        capture: (encoder: GPUCommandEncoder) => void,
    ): void;
    dispose(): void;
}

export function encodeStep(
    env: Environment,
    encoder: GPUCommandEncoder,
    capture?: (encoder: GPUCommandEncoder) => void,
): void {
    if (capture && env.encodeBeforeReset) env.encodeBeforeReset(encoder, capture);
    else {
        env.encode(encoder);
        capture?.(encoder);
    }
}

export const CARTPOLE: Task = {
    observations: CARTPOLE_TASK.observation.size,
    actions: CARTPOLE_TASK.action.size,
    episodeLength: CARTPOLE_TASK.episodeLength,
    create: (device, worlds) => new Cartpole(device, worlds),
};
