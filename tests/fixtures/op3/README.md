`seed-0-final.{bin,json}` is the unmodified 280,166,400-step CUDA checkpoint of seed 0 at the 1.83 race scale, trained on the joystick reward in `88aa78a` (`~/kex/scratch/rl-op3/stage12-pushout/seed0` on `dylan-gpu`).

`cuda/tests/deploy.full.test.ts` pairs its episodes as Go1's [README](../go1/README.md) says, over its own 1,623-step horizon.
