# Seed 0 final walking checkpoint

`seed-0-final.bin` is byte-identical to seed 0's final checkpoint from the
load-gated A10G sitting recorded in `5b54aa9`:
`dylan-gpu:~/kex/scratch/rl-humanoid-port-a10g/stage11/training-seed-0/checkpoint-88473600.bin`.
Training source and dependencies match `07af4b6`; physics:
`0a79211e7251f528969d55de7c57c36db185f911`. Stochastic training evaluation
reward/step: 0.6930620052814483 at 88,473,600 steps, above the A10G bar
0.403996371.

Binary SHA256, freshly read from this sitting:
`1d63807ff06726c8b429a4f2ca8a90b426bd992024f858d1cd927d32e112eb1c`.
Binary SHA256 of `ac4e88d`'s tracked checkpoint:
`1d63807ff06726c8b429a4f2ca8a90b426bd992024f858d1cd927d32e112eb1c`.
Thus `ac4e88d`'s measurement and red probe below already measure this final
checkpoint; neither the binary nor the comparison needs replacement.

The fixture originally came from
`dylan-gpu:~/stage11/runs/armature-0a79211-seed0/run/checkpoint-88473600.{bin,json}`
(`a6013e5`). `seed-0-final.json` retains that original sidecar unchanged;
its wall times are from the original run, not the later load-gated sitting.
The complete checkpoint is retained so `loadPolicy` and the standard CLI use
the original file format and the test does not depend on ignored local artifacts.

The checkpoint is no longer provisional. This identity establishes the
standard-against-port return measurement for the final checkpoint. The person
accepted the A10G physics gap on 2026-11-14: stage 9 closes on its environment
comparison, with the physics pair still recorded as missing Warp by 16.7%
(`fb26a8b`), not as meeting that speed bar.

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

# CUDA learner's seed 4 final checkpoint

`cuda-seed-4-final.{bin,json}` are byte-identical to seed 4's final checkpoint
from the CUDA learner's five-seed A10G set recorded in `4c84eae`:
`dylan-gpu:~/kex/scratch/rl-native-s4/stage4/cuda-seed-4/checkpoint-88473600.{bin,json}`
(shallot-rl `df61f7e`, shallot-rl-cuda `9d4efdc`). Seed 4 is the set's median
final: stochastic training evaluation reward/step 0.681175 at 88,473,600 steps.
Binary SHA256 `7e41094aa3651e81211623ebc8ff1fbbbad54d3084e10c400603b3ec887c2716`,
JSON SHA256 `c2dd48d7e2b01814271bd635d8fcfc619e2310ae8518f341b2b776397885f8e6`,
equal on both hosts.

Same test and method as above, on the same Mac (Apple M4 Max, Bun 1.4.3, Metal
on macOS 26.7, 25G229):

- Port mean reward/step: **0.9634351399739574** (each episode 0.9634351399739584).
- Standard mean: **0.9631241990248479** (each 0.9631241990248489).
- Relative mean difference: **0.0003227419638418467**, or **0.0323%**, below 5%.
- Wall: port 1.009 s, standard 44.048 s.
- Red probe: standard policy actions temporarily multiplied by 0.5. Standard
  mean **0.05343116099551244** against the port's 0.9634351399739574; relative
  difference **94.454%**, the assertion fails. Mutation removed.
