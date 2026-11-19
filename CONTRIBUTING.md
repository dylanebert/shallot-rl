# Contributing

```sh
bun install --frozen-lockfile
bun check
bun run lint
bun run test
```

- Import Shallot and shallot-gpu-physics only through their public exports.
- Keep environment stepping on the device; do not add a readback or a per-world host loop to `step` or `encode`.
- Keep scene and model definitions, task parameters, record and checkpoint layouts, references, CLI, watch and replay in TypeScript. CUDA packages own per-world stepping, policy compute and updates; pass plain data across the training backend boundary and keep rollout batches on the device.
- Keep Go1 task parameters and row layouts in TypeScript. Register the same task tests against every backend; keep the float64 reference independent of the task implementation.
- GPU tests run on headless Dawn and refuse missing/null adapters. Compare environment outputs to a float64 CPU reference from Playground, using the same step's body rows, within 1e-5. Physics rollout parity belongs to shallot-gpu-physics.
- Show new assertions red with their behavior broken and record the result in the commit.
- Keep dependencies pinned in `bun.lock`; authenticate private Git dependencies through Git's credential helper, not credentials in package files.
- `bench/` holds benchmarks, not tests. A measurement's method and result belong in the commit that records it; host runs pass the interval-CPU load gate in `bench/load.ts`.
