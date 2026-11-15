# shallot-rl-cuda

An opt-in CUDA learner for [shallot-rl](https://github.com/dylanebert/shallot-rl): Brax's PPO update on cuBLASLt in float32, loaded by Bun as a Node-API addon, behind shallot-rl's learner seam. Private and experimental; linux-x86_64 with an NVIDIA driver for CUDA 13.2 or newer.

```sh
bun install
bun run build    # fetches the pinned CUDA redistributables (cuda.json), then compiles native/learner.cu
bun run cli train humanoid --learner /path/to/shallot-rl-cuda/src/index.ts   # from shallot-rl
```

See [CONTRIBUTING.md](CONTRIBUTING.md).
