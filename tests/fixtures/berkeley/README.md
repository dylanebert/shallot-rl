`seed-0-final.{bin,json}` is the unmodified 160,563,200-step CUDA checkpoint of seed 0 that `c79534b` scored on standard physics (`~/kex/scratch/rl-cast-checkpoints/berkeley/seed0` on `dylan-gpu`). It was trained before `e1a423c` gave the body its full collision geometry, so it scores lower on both backends than it did then.

`cuda/tests/deploy.full.test.ts` pairs its episodes as Go1's [README](../go1/README.md) says.
