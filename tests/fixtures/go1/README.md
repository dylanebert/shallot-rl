`seed-0-final.{bin,json}` is the unmodified 206,438,400-step CUDA checkpoint from the load-gated A10G seed 0 run in `814463d` (`~/kex/scratch/rl-go1/stage9-clock/seed0` on `dylan-gpu`).

`tests/go1-standard.gpu.test.ts` compares its deterministic policy on the WebGPU port and standard WebAssembly physics. The 100 pairs share the port's seed-0 world streams (worlds 0–99), including randomized reset, observation noise and commands. Each score counts only the first episode, with zero reward for any remaining steps after a fall, over the fixed 1,200-step horizon.
