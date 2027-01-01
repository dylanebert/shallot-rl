# Contributing

The `watch` page is tested in Bun's own browser view, which is WebKit on a Mac and needs Chrome or Chromium installed elsewhere.

```sh
bun install --frozen-lockfile
bun check
bun run lint
bun run test
```

- `./tasks` exports task parameters and layouts and takes physics rows, models and layouts from shallot-gpu-physics's `./rows`. Neither entry imports the engine. Only standard physics and its replay and watch modules use Shallot, through public exports; CUDA runtime modules do not.
- Keep scene and model definitions, task parameters, checkpoint and record layouts, references, CPU policy, CLI, watch, replay and standard physics here in TypeScript. Watch, replay and `standard` run from the root on any host. Run training on CUDA through [`cuda/`](cuda/).
- Pass plain data across `TrainingBackend`. The backend owns training-time per-world stepping, policy compute and updates; rollout batches stay on its device.
- Keep the shared task tests and independent float64 references here; run the device fixtures in `cuda/`. The shared suites check each backend against the same references, comparing task outputs using the same step's body rows. Physics rollout parity belongs to shallot-gpu-physics.
- `tests/standard-reference.test.ts` holds every standard runner to the references, and `tests/training-orders.test.ts` holds `train` to a model of its schedule. Extend their tables before adding a test beside them.
- Show new assertions red with their behavior broken and record the result in the commit.
- Keep dependencies pinned in `bun.lock`; authenticate private Git dependencies through Git's credential helper, not credentials in package files.
- `bench/` holds benchmarks, not tests. A measurement's method and result belong in the commit that records it; host runs pass the interval-CPU load gate in `bench/load.ts`.

## CUDA package

Run these from `cuda/`, which has its own install and lockfile. Its `link:..` dependency installs `@dylanebert/shallot-rl` as one directory symlink to the root checkout, so root source edits are visible without reinstalling.

```sh
bun install --frozen-lockfile
bun run build
bun check
bun run lint
bun run test
bun run test:full
```

- `bun check` and `bun run lint` run on any host. CUDA's `bun check` type-checks the root sources it imports, just as the root's check type-checks Shallot's. A frozen install keeps the checker pinned by the lockfile. Build and tests need Linux x86-64 and a CUDA device.
- `bun run test` is the loop tier, under a minute on the A10G, and answers an edit. `*.full.test.ts` runs only in the full tier, about four minutes, and shows what size alone does: training's minibatches, thousands of worlds, and the 100 paired episodes of Go1's, Berkeley's and OP3's trained policies. Run `bun run test:full` on the A10G before landing every candidate and record the result in the commit.
- Both tiers run four files at once, in an order that changes, so the four that hold most device memory must fit together: 20.7 of the A10G's 23 GB. 8,192 Go1s are 6 GB, for a claim that needs them.
- Two kinds of test hold CUDA to standard physics. `paired-start.test.ts`, in the loop tier, plays the same actions from the same starts and bounds every link to 5 mm for 40 frames, so a drive, a mass or a contact that differs a little on one side shows there. `deploy.full.test.ts` and `humanoid-deploy.test.ts` ask whether a trained policy is paid alike, within 5%, over whole episodes, with the pushes and new commands that come after those frames. A policy corrects for small differences, so they miss them. Add a walker to the first, whether or not it has a trained policy.
- The device answers in milliseconds and the float64 references take the time. Let a wide test score a rotating share of its worlds, and hold a precision claim with a state chosen to strain it, as the captured humanoid rates and Go1's fast accelerometer are.
- `cuda/tests/backend-state.test.ts` holds every task's backend across a reset, and `task-lifetime` and `task-reset` its edges and its starts. Add a task to their tables.
- Train here with `bun run train <cartpole|humanoid|go1|op3|ant|berkeley-humanoid> [flags]`.
- `cuda/native/` holds the per-world, per-step kernels and learner update, plus their device allocation, transfer, and launch code. Pass typed-array rows with named layouts in, plain checkpoints and records out. Do not duplicate task parameters in native code or generate CUDA source. Check task and borrowed physics layouts at creation.
- Tasks and physics exchange device pointers in one CUDA context on the legacy default stream. Learner tests use `@dylanebert/shallot-rl/reference`.
- Hold every learner tensor within 1e-4 of its largest magnitude in that reference, at every task's sizes, and at training's minibatch for each pair of networks. Precision is the reference's: GEMMs use `CUBLAS_COMPUTE_32F`; a faster mode, such as TF32, lands only with its parity over a schedule.
- Use NVIDIA's CUDA redistributables at the release in `cuda/cuda.json`, each archive checked by sha256. Change the pin there, never by using a system toolkit. The build records the prefix as the addon's rpath.
- On a shared GPU host, take its lock (`flock ~/.gpu.lock`) around tests. `bench/gpu-run.ts` takes the lock itself; wrapping it in `flock` deadlocks.
