import { test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { registerHumanoidTests } from "@dylanebert/shallot-rl/testing/humanoid";
import { cudaBackend } from "./humanoid-task-backend";

if (cudaAvailable()) {
    registerHumanoidTests("CUDA humanoid", await cudaBackend());
} else test.skip("CUDA humanoid task (requires linux-x64 and an NVIDIA device)", () => {});
