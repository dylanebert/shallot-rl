# Contributing

The replay tests also invoke Node.js; use a version with `Uint8Array.fromBase64` (Node.js 26 was verified).

```sh
bun install --frozen-lockfile
bun check
bun run lint
bun run test
```

- `./tasks` exports task parameters and layouts without importing the engine; it takes physics rows, models and layouts from `/shallot-gpu-physics/rows`. Only standard physics and its replay and watch modules use Shallot, through public exports.
- Keep scene and model definitions, task parameters, layouts, references, CPU policy, records, watch, replay and standard physics here in TypeScript. Run training on CUDA through shallot-rl-cuda.
- Pass plain data across `TrainingBackend`. The backend owns training-time per-world stepping, policy compute and updates; rollout batches stay on its device.
- Keep the shared task tests and independent float64 references here; run the device fixtures in shallot-rl-cuda. Compare task outputs using the same step's body rows. Physics rollout parity belongs to shallot-gpu-physics.
- Show new assertions red with their behavior broken and record the result in the commit.
- Keep dependencies pinned in `bun.lock`; authenticate private Git dependencies through Git's credential helper, not credentials in package files.
- `bench/` holds benchmarks, not tests. A measurement's method and result belong in the commit that records it; host runs pass the interval-CPU load gate in `bench/load.ts`.
