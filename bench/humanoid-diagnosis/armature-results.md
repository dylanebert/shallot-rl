# HumanoidWalk with hinge armature: A10G diagnostic

All three seeds reach 0.517 at the last evaluation (88,473,600 steps). This is
narrow evidence before the 4090, **not stage 11 qualification**: Playground's
retained runs below used the RTX 4090, not this A10G. No cross-host speed claim
follows. Stage 9's same-sitting throughput pair and stage 11's learner comparison
and 4090 training qualification remain outstanding.

## Method and provenance

Source: RL `07af4b6`, physics `0a79211e7251f528969d55de7c57c36db185f911`.
Detached sequential runs, no overlap, no retries or reward selection:
`bash ~/stage11/port.sh armature-0a79211-seedN ~/stage11/src-0a79211 --seed N --threshold 0.517`
for N = 0, 1, 2. The wrapper invokes `bun run cli train humanoid` and measures
process real time; it does not patch the source or apply the diagnostic load-gate
diff. Normal CLI settings: 2048 environments, policy 4x32, value 5x256,
unroll 30, 32 minibatches, 16 epochs, 90 iterations, 10 evaluations, 10 resets
per evaluation, stochastic evaluation on 128 environments. Requested 60M steps
round to 88,473,600, matching Playground's schedule. Threshold reporting does
not stop training. Learner, reward and configuration are unchanged.

CLI wall time starts at trainer entry (includes initialization, compilation and
initial evaluation), ends after the last evaluation/checkpoint; cumulative steps/s
is steps divided by this wall time. Per-evaluation wall time and steps/s, full
metadata, and exact rewards are in `armature-results.json`. Process real time
additionally includes CLI startup/shutdown. No interval-load monitoring was
applied: these are diagnostic wall times, not load-valid throughput results.

All runs: host dylan-gpu, AMD EPYC 7R32, Linux 7.0.0-1017-aws; NVIDIA A10G,
Ampere, vendor nvidia/device nvidia-a10g, driver 595.112.07 (adapter description
NVIDIA: 595.112.07 595.112.7.0); Bun 1.4.4, Shallot 0.10.3, GPU physics package
version 0.1.0 at the Git revision above, TypeGPU 0.12.9, webgpu 0.6.2.
All subprocess exit codes 0. UTC intervals on 2026-11-14:
seed 0 19:06:06–19:17:15; seed 1 19:17:15–19:28:22;
seed 2 19:28:23–19:39:31.
Raw logs/checkpoints: `dylan-gpu:~/stage11/runs/armature-0a79211-seed{0,1,2}/`.
Check logs: `~/stage11/{check,lint,test}-0a79211.log`; Mac logs during the
repin were `/tmp/humanoid-{check,lint,test}.log`. Both hosts passed check, lint
and all 110 tests, including HumanoidWalk's unchanged 1e-5 reference test.

## Curves beside Playground

Mean stochastic reward per step. Playground values are from `e137cfd`, seeds
0/1/2, unmodified HumanoidWalk on omarchy's RTX 4090 (driver 615.78.08),
Playground d59156e, Brax 0.14.2, JAX 0.12.0.1; full versions and load provenance
are in that commit. Episodes: port 1500 steps, Playground 1000 steps, both 25s.

| Steps | Port 0 | PG 0 | Port 1 | PG 1 | Port 2 | PG 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | .001356033 | .002654952 | .001947237 | .001983615 | .002361635 | .002715005 |
| 9830400 | .014983813 | .015091113 | .015383898 | .014957017 | .015115743 | .016704273 |
| 19660800 | .025030383 | .021477991 | .024667362 | .022627197 | .024023015 | .022863976 |
| 29491200 | .035868064 | .029172361 | .036578204 | .028094509 | .033466560 | .028629894 |
| 39321600 | .045077373 | .034840794 | .047977935 | .037776253 | .041169391 | .038050671 |
| 49152000 | .054933909 | .048724709 | .060232163 | .047135872 | .047235699 | .050070732 |
| 58982400 | .071224590 | .064450645 | .074226015 | .063365005 | .059174941 | .069795975 |
| 68812800 | .091320142 | .092122635 | .117392590 | .088152565 | .091306465 | .099974533 |
| 78643200 | .211712696 | .170139496 | .355558165 | .174058517 | .200012169 | .212386414 |
| 88473600 | .693062005 | .610060974 | .744560143 | .491558899 | .649315734 | .544274780 |

| Seed | Port first >=.517 (s) | Port total (s) | Port steps/s | Process real (s) | PG first >=.517 (s) | PG total (s) | PG steps/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 666.836876 | 666.846771 | 132674.557 | 668.674 | 301.692 | 301.692 | 293258.019 |
| 1 | 666.074731 | 666.084727 | 132826.345 | 667.933 | not reached | 304.971 | 290104.641 |
| 2 | 666.316295 | 666.328789 | 132777.694 | 668.196 | 308.937 | 308.937 | 286381.038 |

Playground's median final is .544274780; its exact 95% bar is .517061041.
All three port seeds also exceed this exact bar at the same evaluation. Port
median final is .693062005. The previous armature-free seed 0 reached .138 at
this schedule (4103187). This supports the armature diagnosis without claiming
the remaining physics translations are MuJoCo-equivalent.

## Named task differences

Port control 1/60 s with four 1/240 s substeps versus Playground control .025 s
with .005 s simulation steps. Grouped MJCF hinges use Box3D cone/swing and twist
limits rather than independent per-axis limits; grouped springs use Box3D's
joint representation rather than independent MJCF hinge springs. Contacts and
solver are Box3D, not MuJoCo. MJCF hinge armature .01 is now carried, but by
child-body inertia tensors with pose-dependent corrections rather than MuJoCo's
joint-space mass-matrix diagonal; it is no longer omitted. These runs compare
the translated task, not identical physics. No training or reward adjustment
was introduced to compensate for these differences.
