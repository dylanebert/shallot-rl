# Cartpole environment throughput

Run qualification on omarchy from a scratch checkout, after the package checks:

```sh
bash bench/qualify-playground.sh
```

Run detached through `bun /Users/dylan.ebert/kex/scripts/herdr/notify.ts <label> -- ssh omarchy '<command>'` from the Mac. The Playground-only supervisor retries fresh runs for at most 60 minutes total, stopping at the first whole-run load-valid result. Each attempt starts on the unchanged once-a-minute interval gate. Its own process tree is excluded; any sampled competing interval CPU above 100% invalidates the whole run. Every attempt's log and outcome is retained under `playground-correction/<session>/`. It does not rerun the port or physics, or require within-pair 5% agreement. Compare the corrected Playground result with the standing load-valid port evidence at 2048 worlds, retaining every other row; commit `34a128d` records the revised dominance criterion and earlier evidence.

The old pair/all-pairs/24-hour scripts remain as historical tooling, not this correction's procedure. Earlier Playground logs with a Python boundary every 30 steps are superseded, not reclassified or overwritten.

`playground.py` runs with `~/kex/reference/mujoco-playground/.venv/bin/python` from that reference checkout. Use uv to install its CUDA dependencies in that venv. The measured setup, after `uv sync --extra cuda`, uses:

```sh
uv pip install 'mujoco==3.17.0' 'mujoco-mjx==3.17.0' 'mujoco-warp==3.17.0' 'warp-lang==1.18.0' 'jax[cuda12]==0.12.0.1'
```

The standalone `mujoco-warp` package is also required by Playground's model setup. The reference's lockfile may not provide mutually compatible MJX, Warp and JAX CUDA plugin versions; record the actual installed versions with the results. Do not substitute system Python or CPU JAX.

Port standalone commands require the TypeGPU preload:

```sh
bun --preload ./bench/preload.ts bench/environment.ts
bun --preload ./bench/preload.ts bench/environment.ts --physics-only
```

Both accept explicit world counts after the options. `--diagnostic` must precede `--physics-only` and permits ungated Mac diagnostics, not qualification. No optimization should go to the 4090 without alternating Mac before/after pairs and stage timestamps supporting it.

## Boundaries

- Port synchronized: sum of 10200 submit-through-completion intervals, encoding excluded.
- Port asynchronous: first submit through final completion of 10200 steps, subsequent encoding/submission included, no intermediate waits.
- Playground: trainer Vmap/Episode/AutoReset wrappers, default `full_reset=False`, `impl="warp"`. One compiled call nests an outer scan of 16 unrolls, each containing a 30-step scan, returning observation/reward/done transitions: 16 × 30 = 480 steps/call. This is PPO's `batch_size * num_minibatches // num_envs` at 2048 (1024 × 32 / 2048 = 16), held fixed at every sweep count. Twenty-two asynchronous calls (10560 steps, at least 10200) end with one synchronization. This matches the trainer's rollout nesting within its compiled epoch, not the complete epoch: policy and learner remain excluded. The earlier 340 Python calls of only 30 steps paid host boundaries that PPO does not and are superseded.
- All exclude initial reset, compilation and at least two seconds of warmup. All use fixed zero actions. The port resets freshly at 600 steps; Playground restores cached initial data/observations at 1000. Port dt=1/60 with four substeps; Playground dt=0.01. The port omits joint damping and has Shallot's rather than MuJoCo's limit response.
- Timestamp profiling is a separate 1020-step original-start rollout, not throughput. `resetSpan` includes two empty bracketing passes because the upstream reset has no timestamp hook. Other stages sum pass durations. Query resolve/readback is excluded from stage sums. Normal `encode` has no timestamp instrumentation or readback.
- Physics-only uses the upstream upright initial state and omits environment kernels and automatic reset; the environment starts from its seeded randomized state. Report the individual physics stages on both, not just their total difference, so trajectory-dependent stage costs are visible.
