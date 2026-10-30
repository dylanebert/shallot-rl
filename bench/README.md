# Cartpole environment throughput

Run qualification on omarchy from a scratch checkout, after the package checks:

```sh
bash bench/qualify-until.sh
```

Run detached through `bun /Users/dylan.ebert/kex/scripts/herdr/notify.ts <label> -- ssh omarchy '<command>'` from the Mac. The standing supervisor retries fresh complete attempts for up to 24 hours. Each attempt checks the unchanged interval gate once a minute and starts at its first pass, then tries Playground, port and physics pairs in order. A failure restarts the entire attempt, not just its failed pair. Every attempt's logs, qualification markers and exit status are preserved under `qualification-attempts/<session>/`; `outcomes.tsv` records each outcome. No pairs or rows are substituted across attempts. Existing root-level run output must be preserved before starting the supervisor. `bash bench/qualify-all.sh` still makes just one complete attempt. Individual pairs can also run with `bash bench/qualify.sh playground|port|physics`. It excludes its own process tree from the copied stage-2 interval-CPU gate, rejects a whole run above 100% competing CPU, and requires two load-valid runs agreeing within 5% on every throughput row. It does not qualify the port against Playground automatically: compare simulated seconds per wall second at 2048 worlds, retaining every other row.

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
- Playground: trainer Vmap/Episode/AutoReset wrappers, default `full_reset=False`, `impl="warp"`. A jitted 30-step scan returns observation/reward/done transitions; 340 asynchronous calls (10200 steps) end with one synchronization. This excludes the policy and learner, not the environment's observation/reward/reset work.
- All exclude initial reset, compilation and at least two seconds of warmup. All use fixed zero actions. The port resets freshly at 600 steps; Playground restores cached initial data/observations at 1000. Port dt=1/60 with four substeps; Playground dt=0.01. The port omits joint damping and has Shallot's rather than MuJoCo's limit response.
- Timestamp profiling is a separate 1020-step original-start rollout, not throughput. `resetSpan` includes two empty bracketing passes because the upstream reset has no timestamp hook. Other stages sum pass durations. Query resolve/readback is excluded from stage sums. Normal `encode` has no timestamp instrumentation or readback.
- Physics-only uses the upstream upright initial state and omits environment kernels and automatic reset; the environment starts from its seeded randomized state. Report the individual physics stages on both, not just their total difference, so trajectory-dependent stage costs are visible.
