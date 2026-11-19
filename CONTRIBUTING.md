# Contributing

```sh
bun install --frozen-lockfile
bun run build
bun check
bun run lint
bun run test
```

- `bun check` and `bun run lint` are the package's checks, green on any host. `bun check` type-checks the shallot-rl sources the package imports, as shallot-rl's own check does Shallot's; a frozen install keeps their checker the lockfile's. `bun run build` and `bun run test` need linux-x86_64 and a CUDA device.
- `native/` holds the per-world, per-step kernels and learner update, plus their device allocation, transfer and launch code. Scene and model definitions, task parameters, checkpoint and record layouts, references, CLI, watch and replay stay in TypeScript.
- Go1 uploads a typed parameter row with a named layout derived from shallot-rl's `GO1_TASK` and shallot-gpu-physics's model. Do not duplicate task parameters in native code or generate CUDA source. At creation the addon checks the Result and History layouts and the borrowed physics row counts, stride, lanes and body IDs.
- Go1's task and physics exchange device pointers in one CUDA context on the legacy default stream. Host reads return typed rows; the shared Go1 tests hold both backends to the same float64 task reference. Learner tests import the float64 update reference (`@dylanebert/shallot-rl/reference`).
- Hold the learner to that reference at its WebGPU learner's tolerance, every tensor within 1e-4 of its largest magnitude, at cartpole's and the humanoid's sizes and at training's minibatch. Precision is the reference's: GEMMs use `CUBLAS_COMPUTE_32F`; a faster mode, such as TF32, lands only with its parity over a schedule.
- Show new assertions red with their behavior broken and record the result in the commit.
- The toolchain is NVIDIA's CUDA redistributables at the release in `cuda.json`, each archive checked by sha256; change the pin there, never by a system toolkit. The build records the prefix as the addon's rpath.
- On a shared GPU host, take its lock (`flock ~/.gpu.lock`) around tests and runs.
