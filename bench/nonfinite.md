# Mac seed-0 non-finite update

## Original checkpoint audit

`audit-checkpoints.py` checks every saved parameter, first and second Adam
moment, and normalizer mean/variance/deviation. All ten evaluations of all six
original qualified runs were audited, plus the invalid 4090 seed-2 attempt.

| Run | First non-finite parameters | First non-finite moments | Normalizer |
| --- | --- | --- | --- |
| 4090 seeds 0, 1, 2 | none | none | finite throughout |
| 4090 seed 2, invalid attempt | none | none | finite throughout |
| Mac seed 0 | evaluation 9 | evaluation 9, both moments | finite throughout |
| Mac seeds 1, 2 | none | none | finite throughout |

Mac seed 0's final checkpoint has 3,426 non-finite policy parameters, and 3,426
non-finite entries in each moment; the value parameters/moments remain finite.
Its last finite checkpoint is evaluation 8, step 78,643,200. The original run
files are retained unchanged under `/tmp/rl-stage8-mac-measured` and on omarchy
under `~/kex/scratch/rl-cartpole-training/training-runs`. These are not fixed-run
results. The raw 0.134444 score printed by the defective evaluator path is not
a valid final policy score.

## One reproduction and one localization pass

On the same Apple M4 Max / Dawn Metal / macOS 26.7 (25G229), restore evaluation
8's saved parameters, moments, normalizer and counters, reconstruct iteration
80's RNG/reset streams and continue. `reproduce-nonfinite.ts` copies exact
pre-update device memory and inspects each Adam update's output. No second
seeded reproduction was needed.

The first non-finite state appears in zero-based iteration **88**, minibatch
**0**, Adam update **45,057**. The pre-update state, rollout, Gaussian noise and
permutation are saved under `/tmp/rl-stage8-mac-reproduction`. The existing
float64 scalar oracle runs on those exact f32 inputs, promoted to float64,
including the first-minibatch normalizer update and all 1,024×30 samples. It
finishes in 79.876 s with every parameter, moment, gradient and reported loss/
GAE/network output finite. Maximum gradient magnitude is 15,025.2788, maximum
parameter magnitude 1.9446713. No reference arithmetic was changed.

One replay with a device-side scan after each kernel finds the first new
non-finite output in **`loss/elements`**, policy-output delta offset 13,146,660
(sample 62, mean channel). Earlier normalization, forward, GAE and advantage
kernels are finite. The replay's entire output memory is byte-identical to the
reproduction capture (`cmp`), not just numerically close.

For sample 62, the exact captured loss-kernel inputs include:

- mean `6.342954158782959`
- scale logit `50.29890060424805`, softplus scale plus 0.001 ≈ `50.2999006`
- entropy Gaussian draw `2.0821533203125`
- entropy sample ≈ `111.0750592`
- rollout raw action `-28.987403869628906`
- old log probability `51.47504806518555`

Dawn/Metal's direct WGSL `tanh` returns NaN on that large positive finite
entropy sample, contaminating both policy-output deltas. The same direct `tanh`
in policy inference can produce a NaN action for a large positive raw action.
This is a backend transcendental defect exposed by our kernels, not a divergent
float64 update or a missing PPO epsilon/bound. Brax's stable tanh Jacobian is
`distribution.py:138–139`; its scale is softplus plus 0.001 at `:145,170–172`.
The port already matches those forms. Advantage normalization epsilon is 1e-8
in `losses.py:236–237`; normalizer std bounds are 1e-6..1e6 in
`acme/running_statistics.py:124–125,281–287`. None was changed.

## Fix and red/green evidence

Bound only the argument passed to `tanh` to [-10, 10] in inference and the
entropy derivative. Float32 tanh has already rounded to ±1 there. Neither the
Gaussian scale nor policy parameters/actions before squashing are bounded;
no PPO hyperparameter, normalizer bound or oracle tolerance changes.

`tests/ppo-saturation.gpu.test.ts` uses the captured sample's exact logits,
raw action, old log probability and entropy draw in an isolated network. Before
the fix, both inference and gradient/update parity cases fail on non-finite
output (`/tmp/rl-stage8-saturation-red.log`). After the fix both pass against
the unchanged float64 oracle (`/tmp/rl-stage8-saturation-green.log`).

A non-instrumented replay of the **entire captured update** is also finite and
matches every checked tensor at the existing 1e-4 relative-to-largest-tensor
threshold. Largest relative error is **2.205e-6**, in updated parameters;
gradients are **8.378e-7**, first moments **8.379e-7**, second moments
**5.655e-7**. Full results: `nonfinite-evidence.json` and
`/tmp/rl-stage8-fixed-capture.log`.

The CLI validates its already-read checkpoint and evaluation reward before
printing a score, throwing on any non-finite parameter, moment, normalizer
statistic or reward. The diagnostic binary is retained if validation fails.
With this guard disabled, 24 negative cases fail; restored, all 25 guard cases
pass (`/tmp/rl-stage8-guard-{red,green}.log`). The full fixed suite passes:
`bun check`, `bun run lint`, `bun run test`; **40 tests / 1,963,160 assertions**
(`/tmp/rl-stage8-fixed-checks.log`).

## Commands

These diagnostics deliberately read back inside updates; they are not training
or throughput boundaries. Do not run a reproduction concurrently with a measured
training job.

```sh
python3 bench/audit-checkpoints.py RUN_DIRECTORY ...
bun --preload ./bench/preload.ts bench/reproduce-nonfinite.ts CHECKPOINT.json CAPTURE_DIRECTORY
bun bench/reference-capture.ts CAPTURE_DIRECTORY
bun --preload ./bench/preload.ts bench/localize-nonfinite.ts CAPTURE_DIRECTORY
bun --preload ./bench/preload.ts bench/verify-capture.ts CAPTURE_DIRECTORY
```

`nonfinite-evidence.json` preserves the audits, capture metadata and SHA256s,
float64 summary, per-kernel localization and fixed full-update parity results.
The large raw captures stay outside the repository. Only fixed Mac seeded runs
are rerun; the original results and the 4090 results remain available unchanged.
