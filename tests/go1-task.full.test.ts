import { test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { registerGo1WideTests } from "@dylanebert/shallot-rl/testing/go1";
import { cuda } from "./go1-task-backend";

if (cudaAvailable()) registerGo1WideTests("cuda", cuda);
else test.skip("cuda Go1 wide task (requires linux-x64 and /dev/nvidia0)", () => {});
