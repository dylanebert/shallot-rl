// Compiles native/learner.cu into build/learner.node against the pinned toolchain (scripts/toolchain.ts).
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { install } from "./toolchain";

const root = join(import.meta.dir, "..");
const prefix = await install();
const headers = join(root, "node_modules/node-api-headers/include");
mkdirSync(join(root, "build"), { recursive: true });
const command = [
    join(prefix, "bin/nvcc"),
    "-O3",
    "-std=c++17",
    "-shared",
    "-Xcompiler=-fPIC",
    // SASS for Ampere and Ada (the A10G is sm_86); PTX for newer devices.
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_89,code=[sm_89,compute_89]",
    `-I${headers}`,
    `-L${join(prefix, "lib")}`,
    `-Xlinker=-rpath,${join(prefix, "lib")}`,
    "-lcublasLt",
    "-o",
    join(root, "build/learner.node"),
    join(root, "native/learner.cu"),
];
const child = Bun.spawn(command, { stdout: "inherit", stderr: "inherit" });
if ((await child.exited) !== 0) process.exit(1);
