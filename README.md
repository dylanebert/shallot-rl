# shallot-rl

Shared reinforcement-learning tasks, layouts, references, checkpoints and records for [Shallot](https://github.com/dylanebert/shallot). Train on CUDA in [shallot-rl-cuda](https://github.com/dylanebert/shallot-rl-cuda):

```sh
bun run train cartpole --out runs/cartpole
```

From this repository, watch a training run or replay its records. To run a checkpoint's CPU policy on standard physics, use `standard`:

```sh
bun run cli watch /path/to/runs/cartpole
bun run cli standard cartpole --checkpoint /path/to/checkpoint.bin --record standard.slrl
bun run cli watch standard.slrl
```

In Go1 replays, the gold arrow shows the target ground velocity and the turn readout shows the target yaw rate.

See [CONTRIBUTING.md](CONTRIBUTING.md).
