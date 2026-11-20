# shallot-rl-cuda

CUDA kernels for [shallot-rl](https://github.com/dylanebert/shallot-rl): the Go1 joystick, CartpoleBalance and HumanoidWalk tasks over shallot-gpu-physics device buffers, and Brax's float32 PPO update on cuBLASLt. Bun loads the Node-API addons on linux-x86_64 with an NVIDIA driver for CUDA 13.2 or newer. Private and experimental.

```sh
bun install
bun run build    # fetches the pinned CUDA redistributables (cuda.json), then builds the physics, task and learner addons
# From the pinned shallot-rl checkout:
bun run cli train go1 --backend /path/to/shallot-rl-cuda/src/training-backend.ts
bun run cli train cartpole --backend /path/to/shallot-rl-cuda/src/training-backend.ts
bun run cli train humanoid --backend /path/to/shallot-rl-cuda/src/training-backend.ts
```

See [CONTRIBUTING.md](CONTRIBUTING.md).
