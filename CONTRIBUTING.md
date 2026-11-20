# Contributing

```sh
bun install --frozen-lockfile
bun run build
bun check
bun run lint
bun run test
bun run test:full
```

- `bun check` and `bun run lint` are the package's checks, green on any host. `bun check` type-checks the shallot-rl sources the package imports, as shallot-rl's own check does Shallot's; a frozen install keeps their checker the lockfile's. `bun run build`, `bun run test`, and `bun run test:full` need linux-x86_64 and a CUDA device.
- `bun run test` is the loop tier. `bun run test:full` on the A10G checks every candidate before it lands; record the result in that commit. A test's tier is declared by its file's suffix: `*.full.test.ts` runs only in the full tier.
- Train here with `bun run train <cartpole|humanoid|go1> [flags]`. Watch, replay and `standard` run from the pinned shallot-rl checkout on any host.
- `native/` holds the per-world, per-step kernels and learner update, plus their device allocation, transfer and launch code. Scene and model definitions, task parameters, checkpoint and record layouts, references, CLI, watch and replay stay in TypeScript. Pass plain data across the boundary: typed-array rows with named layouts in, plain checkpoints and records out.
- Tasks get typed parameter rows from shallot-rl's `./tasks` and physics rows, models and layouts from shallot-gpu-physics's `./rows`. Neither entry imports the engine. Only standard physics and its replay and watch modules use Shallot; CUDA runtime modules do not. Do not duplicate task parameters in native code or generate CUDA source. Check the task and borrowed physics layouts at creation.
- Tasks and physics exchange device pointers in one CUDA context on the legacy default stream. The shared task suites check each backend against the same float64 references. Learner tests use `@dylanebert/shallot-rl/reference`.
- Hold every learner tensor within 1e-4 of its largest magnitude in that reference, at cartpole's and the humanoid's sizes and at training's minibatch. Precision is the reference's: GEMMs use `CUBLAS_COMPUTE_32F`; a faster mode, such as TF32, lands only with its parity over a schedule.
- Show new assertions red with their behavior broken and record the result in the commit.
- The toolchain is NVIDIA's CUDA redistributables at the release in `cuda.json`, each archive checked by sha256; change the pin there, never by a system toolkit. The build records the prefix as the addon's rpath.
- On a shared GPU host, take its lock (`flock ~/.gpu.lock`) around tests and runs.
