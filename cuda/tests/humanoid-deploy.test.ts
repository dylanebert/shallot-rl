import { join } from "node:path";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";

const fixtures = join(import.meta.dir, "../node_modules/@dylanebert/shallot-rl/tests/fixtures");
if (cudaAvailable()) {
    const { registerCudaHumanoidDeploy } = await import("../bench/humanoid-standard");
    registerCudaHumanoidDeploy(
        "CUDA humanoid seed-0-final",
        join(fixtures, "humanoid/seed-0-final.bin"),
        "1d63807ff06726c8b429a4f2ca8a90b426bd992024f858d1cd927d32e112eb1c",
    );
    registerCudaHumanoidDeploy(
        "CUDA humanoid cuda-seed-4-final",
        join(fixtures, "humanoid/cuda-seed-4-final.bin"),
        "7e41094aa3651e81211623ebc8ff1fbbbad54d3084e10c400603b3ec887c2716",
    );
}
