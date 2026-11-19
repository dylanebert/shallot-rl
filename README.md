# shallot-rl

Reinforcement learning for [Shallot](https://github.com/dylanebert/shallot), trained on the device over [shallot-gpu-physics](https://github.com/dylanebert/shallot-gpu-physics). Private and experimental.

```sh
bun run cli train cartpole --out runs/cartpole   # Brax PPO at Playground's CartpoleBalance settings
bun run cli watch runs/cartpole                  # curves, checkpoints and replays in the browser
bun run cli standard cartpole --checkpoint runs/cartpole/<checkpoint>.bin   # the policy on standard physics
```

To watch four Go1 worlds with a random policy:

```sh
bun run cli run go1 --worlds 4 --steps 180 --record go1.slrl
bun run cli watch go1.slrl
```

The gold arrow shows the target ground velocity; the turn readout shows the target yaw rate.

See [CONTRIBUTING.md](CONTRIBUTING.md).
