import { test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { registerHumanoidWideTests } from "@dylanebert/shallot-rl/testing/humanoid";
import { cudaBackend } from "./humanoid-task-backend";

if (cudaAvailable()) {
    registerHumanoidWideTests("CUDA humanoid", await cudaBackend());
} else test.skip("CUDA humanoid wide task (requires linux-x64 and an NVIDIA device)", () => {});
