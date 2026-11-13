import type { AnyWgslData } from "typegpu/data";
import { CartpoleBalance as Cartpole } from "./cartpole";

/** Packed results: observation, final observation, reward, terminated, truncated,
 * episode steps, task state. All entries occupy one 32-bit word. */
export interface Task {
    readonly observations: number;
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
    dispose(): void;
}
export const CARTPOLE: Task = {
    observations: 5,
    actions: 1,
    episodeLength: 600,
    create: (device, worlds) => new Cartpole(device, worlds),
};
