# shallot-rl

Train simulated robots to walk with reinforcement learning, then run them in [Shallot](https://github.com/dylanebert/shallot) games. Training steps thousands of copies of a body at once on an NVIDIA GPU, in [shallot-gpu-physics](https://github.com/dylanebert/shallot-gpu-physics), a CUDA port of Box3D's solver, and updates the policy with PPO, ported from Brax. A trained policy runs on the CPU in Shallot's standard physics.

Experimental, not a general RL library: each body and task is fixed in the code.

## Where to look

- [`src/op3-task.ts`](src/op3-task.ts), [`src/go1-task.ts`](src/go1-task.ts), [`src/berkeley-task.ts`](src/berkeley-task.ts): each body's observations, actions and reward, after MuJoCo Playground's joystick tasks
- [`src/race-reward.ts`](src/race-reward.ts), [`src/forward-reward.ts`](src/forward-reward.ts): the reward for running forward, with a target speed that rises as the body gets faster
- [`src/ppo.ts`](src/ppo.ts): PPO's network sizes, batch and coefficients for each body
- [`src/ppo-reference.ts`](src/ppo-reference.ts): Brax's PPO loss and update, transcribed in plain float64 TypeScript as the reference the GPU learner is tested against
- [`cuda/native/learner.cu`](cuda/native/learner.cu): the PPO update on the GPU; [`cuda/native/`](cuda/native/) also holds each task's per-step kernel
- [`src/train.ts`](src/train.ts): the training loop, with its checkpoints and evaluations
- [`src/cpu-policy.ts`](src/cpu-policy.ts), [`src/standard-op3.ts`](src/standard-op3.ts): a checkpoint's policy running in a Shallot app
- [`web/`](web/): the viewer that watches a training run or replays its records

## Run it

Training needs Linux x86-64 and an NVIDIA GPU; see [`cuda/`](cuda/). This trains OP3 as the explainer video's was, until its speed stops improving or 40 minutes pass:

```sh
cd cuda && bun install && bun run build
bun run train op3 --scale 1.83 --reward race --lateral-bound 0.72 --plateau --wall-cap 2400 --out runs/op3
```

Watching and replaying run on any host, from this directory:

```sh
bun install
bun run cli watch cuda/runs/op3
bun run cli standard op3 --checkpoint /path/to/checkpoint.bin --record op3.slrl
bun run cli watch op3.slrl
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for checks and package boundaries. MIT licensed.
