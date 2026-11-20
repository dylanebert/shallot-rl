# shallot-rl-cuda

CUDA kernels for [shallot-rl](https://github.com/dylanebert/shallot-rl): the Go1 joystick, CartpoleBalance and HumanoidWalk tasks over shallot-gpu-physics device buffers, and Brax's float32 PPO update on cuBLASLt. Bun loads the Node-API addons on linux-x86_64 with an NVIDIA driver for CUDA 13.2 or newer. Private and experimental.

```sh
bun install
bun run build    # fetches the pinned CUDA redistributables (cuda.json), then builds the physics, task and learner addons
bun run train go1 --seed 0 --out runs/go1
# Also accepts cartpole and humanoid; flags and schedules come from shallot-rl.
```

On any host, use the pinned shallot-rl checkout to watch training (`bun run cli watch <run>`), replay records (`bun run cli watch <record>`), or run a checkpoint on standard physics (`bun run cli standard go1 --checkpoint <file>`).

See [CONTRIBUTING.md](CONTRIBUTING.md).
