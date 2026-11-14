# Provisional walking checkpoint

`provisional.bin` and `provisional.json` are copied unchanged from
`dylan-gpu:~/stage11/runs/armature-0a79211-seed0/run/checkpoint-88473600.{bin,json}`.
Training source: `07af4b6`; three-seed evidence: `a6013e5`; physics:
`0a79211e7251f528969d55de7c57c36db185f911`. Stochastic training evaluation
reward/step: 0.6930620052814483 at 88,473,600 steps.

Binary SHA256:
`1d63807ff06726c8b429a4f2ca8a90b426bd992024f858d1cd927d32e112eb1c`.
The complete checkpoint is retained so `loadPolicy` and the standard CLI use
the original file format and the test does not depend on ignored local artifacts.

This is **provisional**, not stage 11's qualifying 4090 checkpoint. Redo this
comparison with that checkpoint when available. Stage 12's inherited stage 11
qualification is not satisfied by this fixture.

The regression test executes 100 full 1500-step deterministic closed loops per
backend. GPU inference uses zero Gaussian noise; standard physics uses CPU
`tanh(mean)` inference and the shipped `runStandardHumanoid` scene, composing
StandardPhysicsPlugin and HumanoidPlugin and applying the model's torques.
The port's 100 episodes run in parallel, the standard episodes sequentially.
Both reset to the task's exact default pose. HumanoidWalk ignores its reset seed
and has no stochastic dynamics or reset randomization: nominal episode seeds
0..99 are equivalent, and all 100 returns on each backend are identical. These
are repeated deterministic episodes, **not 100 independent randomized trials**.
No perturbation was added to manufacture seed diversity or mask rollout drift.

Mac results, Apple M4 Max, Bun 1.4.3, Metal on macOS 26.7 (25G229), Shallot
0.10.3, physics 0a79211, TypeGPU 0.12.9, webgpu 0.6.2:

- Port mean reward/step: **0.9513798828125022** (each episode 0.9513798828125).
- Standard mean: **0.9472474634266771** (each 0.9472474634266758).
- Relative mean difference: **0.004343606019509989**, or **0.43436%**, below 5%.
- Full-suite wall boundaries: port reset/rollout/readback **0.966533 s**;
  standard app creation/100 rollouts/disposal **39.439259 s**. GPU pipeline
  creation precedes the port timer; these are not comparative throughput claims.
- Standalone green: port 0.975550 s, standard 38.471487 s. The standard work is
  far below 10 minutes, so no sandbox fallback was needed.
- Red probe: temporarily multiply only standard policy actions by 0.5.
  Standard mean becomes **0.052060665293968675**, port remains
  0.9513798828125022; relative difference **94.52788%**, assertion fails.
  Red wall: port 0.972447 s, standard 40.032124 s. Mutation removed, full suite green.

Physics is the translated Box3D humanoid, not identical MuJoCo dynamics: 60 Hz,
four substeps, grouped cone/twist limits and springs, child-body armature with
pose corrections. The comparison here changes only the execution backend and
policy inference implementation, not these model choices. It measures
deterministic return, not the training evaluator's stochastic return.
