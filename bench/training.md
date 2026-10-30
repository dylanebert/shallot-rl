# Full-training comparison

## Boundary

`bash bench/qualify-training.sh playground` runs Playground's
`train-jax-ppo --env_name CartpoleBalance --impl warp --seed N` training path
through `train_playground.py`. The wrapper observes its original progress
callback; it does not replace the training loop, loss, configuration, evaluator,
checkpoint writer or precision. It skips post-training video. The removed JAX
`device_put_replicated` API uses the same leading-axis NamedSharding replacement
as stage 7. The reference venv has Flax 0.11.2, incompatible with its JAX;
the script prepends stage 7's Flax 0.12.10 site directory. Installed mediapy
cannot subclass NumPy 2.5's NDArray alias; an empty module stands in for this
unused, post-training-video-only import. No installed source is edited.

The port command is `bun run cli train cartpole --seed N --out DIRECTORY`.
`BENCH_THRESHOLD=R bash bench/qualify-training.sh port` runs three seeds on
omarchy. `bun run cli watch DIRECTORY/train.slrl` follows the four recorded
worlds. A run continues to the end of the schedule even after reaching R.

Both use 2048 training worlds, 128 stochastic evaluation worlds, 60M requested
steps and ten evaluations including the initial evaluation. Brax computes
`ceil(60M / (9 * 983040 * 10)) = 1` iteration per training epoch, runs ten
reset epochs per evaluation, and therefore executes 90 iterations / 88,473,600
actual environment steps. The port reproduces this rounding and resets all
training worlds after each iteration, retaining optimizer/normalizer state.
Both use their own seeded device RNGs and LeCun uniform initialization;
integer-hash streams are not JAX-key-compatible.

Brax 0.14.2's `acting.Evaluator` uses the supplied stochastic policy factory
(`deterministic_eval=False`), resets its 128 worlds for each evaluation, and
accumulates each world's first episode. The port does likewise, with an active
mask for early termination. Mean episode rewards are divided by the episode
length (1000 reference, 600 port), not compared as raw returns. Stage 9's
WebAssembly deployment policy is deterministic; this training evaluator is not.

Reported wall time includes compilation, training, evaluation, checkpoints and,
for the port, recording/readback/file append. Reference wall starts on entering
the trainer, after CLI environment/config construction; port wall starts on
entering `train`, before adapter/device/learner construction. Import/CLI startup
and load-gate waits are outside both intervals. Persistent compilation caches
are not cleared. Rates are actual environment steps divided by this entire wall
interval, not Brax's `training/sps` (whose numerator includes ten resets although
its denominator times one epoch). No readback occurs inside a port iteration.
Evaluation reads 128 returns; checkpoints read parameters, moments, normalizer
and counters; recording reads four worlds' 480-frame ring between iterations.

Task differences: port 60 Hz with four substeps and 600-step episodes versus
reference 100 Hz and 1000-step episodes; no joint damping versus MuJoCo's
2e-6/5e-4 damping; Box3D's soft joint limits versus MuJoCo's limits; fresh random
autoresets versus Brax's cached autoreset; full float32 learner kernels versus
JAX default precision permitting TF32. Both simulate 10-second episodes. These
are not cross-engine physics-parity claims.

Each omarchy job uses the unchanged `bench/load.ts` one-second interval-CPU
measurement (top five competing processes, threshold 100%), retries its gate
once a minute, monitors once a minute and at the end, and reruns load-invalid
runs instead of pooling them. A 60-minute total cap includes gates and retries.
The reference's initial compatibility-failure attempts count against that cap.
Mac runs are sequential, without concurrent project GPU tests or benchmarks.

## Correctness evidence

Initial implementation: `bun check`, `bun run lint`, `bun run test`: 13 tests,
1,963,123 assertions. After the Metal tanh fix and non-finite guards: 40 tests,
1,963,160 assertions (`/tmp/rl-stage8-fixed-checks.log`). See
[nonfinite.md](nonfinite.md) for the captured failure, one-pass localization,
float64 parity proof and checkpoint audits.
The new evaluator test records all 128 worlds for 600 steps, independently sums
the recorded rewards, checks all episode counters and endings, requires sampled
actions, checks repeated/changing evaluation seeds and injects first-step done
flags to check the first-episode mask. Restored-green evidence is
`/tmp/rl-stage8-final-checks.log`.

Temporary kernel mutations, restored before measurement:

- Half reward accumulation: `/tmp/rl-stage8-eval-red-sum.log`, episode-return
  discrepancy 104.6247 against 0.001 tolerance.
- Zero action noise: `/tmp/rl-stage8-eval-red-noise.log`, zero moving actions
  against >60,000 requirement.
- Ignore evaluation index in reset/noise streams:
  `/tmp/rl-stage8-eval-red-seed.log`, changed-index reward equals original.
- Remove active-episode guard: `/tmp/rl-stage8-eval-red-active.log`, early-done
  return discrepancy 208.3141 against 1e-6 tolerance.

## Results

Full seeded runs are recorded in the results commit; this file defines their
boundary and correctness evidence.
