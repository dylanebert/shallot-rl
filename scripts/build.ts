import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { install } from "./toolchain";

const root = join(import.meta.dir, "..");
const physics = join(dirname(require.resolve("@dylanebert/shallot-gpu-physics/cuda")), "..");
if (["step", "step-nofmad"].some((name) => !existsSync(join(physics, `build/${name}.node`)))) {
    const child = Bun.spawn([process.execPath, "run", "build"], {
        cwd: physics,
        stdout: "inherit",
        stderr: "inherit",
    });
    if ((await child.exited) !== 0) process.exit(1);
}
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
    "--default-stream=legacy",
];
for (const [name, lib] of [
    ["learner", "-lcublasLt"],
    ["go1", "-Xlinker=-l:libcuda.so.1"],
]) {
    const child = Bun.spawn(
        [...command, lib, "-o", join(root, `build/${name}.node`), join(root, `native/${name}.cu`)],
        { stdout: "inherit", stderr: "inherit" },
    );
    if ((await child.exited) !== 0) process.exit(1);
}
