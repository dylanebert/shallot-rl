# shallot-rl

Reinforcement learning for [Shallot](https://github.com/dylanebert/shallot), trained on the device over [shallot-gpu-physics](https://github.com/dylanebert/shallot-gpu-physics). Private and experimental.

```sh
bun run cli train cartpole --out runs/cartpole   # Brax PPO at Playground's CartpoleBalance settings
bun run cli watch runs/cartpole                  # curves, checkpoints and replays in the browser
bun run cli standard cartpole --checkpoint runs/cartpole/<checkpoint>.bin   # the policy on standard physics
```

See [CONTRIBUTING.md](CONTRIBUTING.md).
