# shallot-rl

reinforcement learning for [shallot](https://github.com/dylanebert/shallot). trains robots to walk on the gpu, then runs them in shallot.

## quick start

```bash
bun install

# run the trained go1 dog and record it
bun run cli standard go1 --checkpoint tests/fixtures/go1/seed-0-final.bin --record go1.slrl

# watch it
bun run cli watch go1.slrl
```

open the url it prints.

## train

training needs linux and an nvidia gpu.

```bash
cd cuda
bun install
bun run build

# train op3, the humanoid from the video
bun run train op3 --scale 1.83 --reward race --lateral-bound 0.72 --plateau --wall-cap 2400 --out runs/op3

# watch it learn
cd .. && bun run cli watch cuda/runs/op3
```

## more

- the tasks are in [`src/`](src/), the gpu kernels in [`cuda/native/`](cuda/native/)
- physics: [shallot-gpu-physics](https://github.com/dylanebert/shallot-gpu-physics)
- changing it: [`CONTRIBUTING.md`](CONTRIBUTING.md)

mit, see [`LICENSE`](LICENSE).
