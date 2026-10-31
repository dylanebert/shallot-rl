# Benchmarks

Run from a Linux scratch checkout on omarchy after the package checks:

```sh
bun check
bun run lint
bun run test
```

These are benchmarks, not tests. Keep logs outside tracked source and record
hosts, adapters, drivers, versions, seeds, boundaries and results in the commit
that uses them. Do not pool load-invalid attempts with valid runs.

## Reference setup

The reference scripts use `~/kex/reference/mujoco-playground/.venv/bin/python`.
Install the reference's CUDA dependencies in that venv, not system Python or
CPU JAX. Check that its MJX, Warp and JAX CUDA packages are compatible; the
reference lockfile alone may not provide a working combination. For example:

```sh
uv sync --extra cuda
uv pip install 'mujoco==3.17.0' 'mujoco-mjx==3.17.0' 'mujoco-warp==3.17.0' 'warp-lang==1.18.0' 'jax[cuda12]==0.12.0.1'
```

`train_playground.py` documents its initialization/import compatibility shims.
Check those paths and installed versions before running the comparison; do not
edit the reference training math or silently override its precision.

## Environment throughput

Rerun the reference rollout sweep when comparing environment changes:

```sh
bash bench/qualify-playground.sh
```

`qualify-playground.sh` retries fresh attempts for at most 60 minutes total,
stopping at the first whole-run load-valid sweep. Each attempt starts on the
once-a-minute interval gate; any sampled competing interval CPU above 100%
invalidates the run. Its own process tree is excluded. Logs and outcomes stay
under `playground-correction/<session>/`.

Rerun port environment or physics-only sweeps with the TypeGPU preload:

```sh
bun --preload ./bench/preload.ts bench/environment.ts
bun --preload ./bench/preload.ts bench/environment.ts --physics-only
```

These refuse a busy start and mark load-invalid runs; retry rather than pool
them. Both accept explicit world counts after the options. Mac diagnostics
require `--diagnostic` before `--physics-only`; they are not qualification.

Environment boundaries:

- Port synchronized: sum of submit-through-completion intervals, encoding excluded.
- Port asynchronous: first submit through final completion, subsequent encoding/submission included, no intermediate waits.
- Playground: Vmap/Episode/AutoReset wrappers, `full_reset=False`, `impl="warp"`; one compiled call nests 16 unrolls of 30 steps. Policy and learner are excluded. Twenty-two asynchronous calls end with one synchronization.
- Throughput excludes reset, compilation and at least two seconds of warmup. Actions are zero. Timestamp profiling is a separate original-start rollout; query readback is not part of stage durations. Normal stepping has no profiling/readback.
- Physics-only omits environment kernels and automatic reset and starts upright. The environment sweep starts randomized. Compare individual stages as well as totals because trajectories affect cost.

## Learner throughput

Before an update-level kernel experiment, compare standalone operations at the
learner's value/policy hidden, first and last layer shapes:

```sh
bun --preload ./bench/preload.ts bench/gemm.ts --diagnostic # Mac
bun --preload ./bench/preload.ts bench/gemm.ts              # Linux, load gated
```

The bench checks each shape against a float64 binary-fraction fixture before
three alternating GPU-timestamp pairs. Weight-operation intervals include split-K
finishes and bias reductions; forward/delta intervals contain only their GEMM.
`base` uses a separate bias reduction; `fused` accumulates it in the weight GEMM.
Both use the portable 32 tile. Add `--tiles` to compare the bounded register/shared
tile candidates against `swizzle32`, with fused bias enabled in every weight
operation. Each candidate gets three alternating reference/candidate pairs.
Production chooses from the measured vendor/architecture table in
`src/ppo-tiles.ts`; an unknown adapter uses the portable 32 tile.
Inputs are synthetic, not PPO training data. These are narrow comparisons, not
qualified update or iteration throughput. Linux refuses competing interval CPU
above 100% at start or end; run under a detached 60-minute cap. Permanent shape
and fused-bias parity cases also run in `tests/gemm.gpu.test.ts`.

Compare reduction/consumer fusions separately from GEMMs:

```sh
bun --preload ./bench/preload.ts bench/fusion.ts --diagnostic # Mac
bun --preload ./bench/preload.ts bench/fusion.ts              # Linux, load gated
```

This checks synthetic float64 fixtures, warms each case for two seconds, then
runs three alternating GPU-timestamp pairs. Cases cover gradient finishes plus
Adam, loss sums plus total and step, and GAE plus advantage statistics. Partial
and optimizer state are resident; repeated sequences mutate scratch/state and
are not training updates. The GAE/mean fusion is selected only on the measured
Lovelace adapter; the Mac and unknown adapters retain separate mean reduction.
Linux uses the same start, once-minute and end interval-CPU gate. Run detached
under a 60-minute cap; keep its results separate from whole-update qualification.

Rerun the default-versus-highest reference precision comparison and the port
under one load-gated 60-minute cap:

```sh
bash bench/qualify-precision.sh
```

For a focused repeat of one boundary, use `qualify-learner.sh`:

```sh
bash bench/qualify-learner.sh brax
bash bench/qualify-learner.sh port
bash bench/qualify-learner.sh profile
```

`profile` warms a full iteration, then profiles all update dispatches, including
entropy draws and permutations. Logs, source hashes and attempt outcomes stay
under `learner-runs/`.

`learner.ts` alternates whole iterations and update-only calls after warmup at
2048 worlds. `iteration.ts` re-exports the production device rollout coupling.
`learner_brax.py` times the original Brax epoch and an AST-extracted unchanged
update suffix, recording precision and compiled matmul lines. Initialization
compatibility work is outside timing. Count the 983040-sample batch once,
despite sixteen SGD epochs. Update-only inputs are resident; whole iterations
include rollout. Port times include encoding/submission and final completion,
without intermediate readback. Random draws and permutations are included.

For ungated Mac diagnostics:

```sh
bun --preload ./bench/preload.ts bench/learner.ts --diagnostic
bun --preload ./bench/preload.ts bench/learner.ts --diagnostic --profile
```

`update-profile.ts` captures the encoded update's passes and bind groups, then
replays one update in order. Each pass gets start/end GPU timestamps; intervals
are aggregated by kernel name, without isolated kernel replays or scaling.
Command buffers split every 76 passes to avoid desktop watchdogs. Queries are
resolved per chunk and read back once after the update. The full interval includes
queue gaps; individual pass intervals do not. No gap or residual is assigned to a
kernel. Zero means below/coincident with the timer quantum, not free work. The
run fails if the unscaled kernel sum differs from the full-update GPU interval by
over 5%. Per-pass instrumentation can slow this diagnostic; its full interval is
not an uninstrumented update measurement. Scratch/state are mutated; this is not
training or parity evidence.
The table reports logical GEMM FLOPs (FMA=2) and compulsory f32 operand/output
bytes, including split-K partial outputs. Its arithmetic intensity is not a
measurement of DRAM traffic or a count of activation/derivative epilogue work.
Do not substitute these GPU intervals for encoding-through-completion wall time.

## Full-training comparison

Rerun three seeded reference and port jobs with `qualify-training.sh`:

```sh
bash bench/qualify-training.sh playground
BENCH_THRESHOLD=R bash bench/qualify-training.sh port
```

Each job runs seeds 0, 1 and 2, with the interval-CPU start gate, once-minute
monitoring, invalid-run retries and one 60-minute cap including gates/retries.
Set R to 95% of the median of the three reference final rewards per step.
Record first-observed threshold time and schedule-end time, plus actual
training steps divided by each full wall interval. Do not use Brax's reported
`training/sps`, whose numerator includes resets not timed by its denominator.
Logs and checkpoints stay under `training-runs/`.

The reference wrapper enters Playground's unchanged CLI PPO trainer and
stochastic evaluator, observing progress and skipping post-training video.
The port trains and writes checkpoints plus a four-world live record:

```sh
bun run cli train cartpole --seed 0 --out training-runs/mac-0 --threshold R
bun run cli watch training-runs/mac-0/train.slrl
```

Repeat Mac seeds sequentially, without concurrent project GPU tests or
benchmarks. Do not claim Linux load qualification for Mac diagnostics.

Training requests 60M steps at 2048 worlds, with 128 stochastic evaluation
worlds and ten evaluations including initial. Reproduce Brax's rounding:
`ceil(60M / (9 * 983040 * 10))` iterations per reset epoch, ten reset epochs
per evaluation. Reset training worlds after each iteration, retaining learner
state. Compare mean reward per episode step, not raw returns. Deployment's
deterministic policy is a separate evaluation.

Reference wall starts on entering the trainer, after environment/config
construction; port wall starts on entering `train`, before GPU construction.
Both include compilation, training, evaluation and checkpoints; the port also
includes recording readback/file append between iterations. Imports, CLI
startup and gate waits are outside. Persistent compilation caches are not
cleared. No port readback occurs inside production PPO iterations.

Name task differences when reporting comparisons: port 60 Hz/four substeps
and 600-step episodes versus reference 100 Hz/1000-step episodes (both 10 s);
no joint damping versus 2e-6/5e-4; Box3D versus MuJoCo limit response; fresh
versus cached autoresets; float32 port kernels versus JAX default precision
permitting TF32. This is not a cross-engine physics-parity claim.

## Recording overhead

Rerun alternating recording-off/on pairs on Mac after changing the recorder:

```sh
bun --preload ./bench/preload.ts bench/recording.ts
```

This measures the same port workload with and without four recorded worlds.
Keep its end-to-end append/readback boundary distinct from GPU timestamps.
Historical one-shot capture/localization tools and their evidence are in the
commits that used them; permanent numerical regressions live in `tests/`.
