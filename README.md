# shallot-rl

Device-resident reinforcement learning environments for [Shallot](https://github.com/dylanebert/shallot). Private and experimental.

## CartpoleBalance

```ts
import { CartpoleBalance } from "@dylanebert/shallot-rl";

// In a Shallot plugin's initialize(world), on the world's existing device:
const env = new CartpoleBalance(world.gpu.device, 2048);
env.reset(123);
// A device policy writes one f32 action per world into env.actions.
env.step();
// A device learner consumes env.results using env.resultSchema.
// env.encode(encoder) encodes the same step without submitting.
// env.dispose() releases the environment's resources, not the shared device.
```

The caller owns `actions` and `results` access ordering, and must not destroy the shared device before disposing the environment. Outputs reuse the same storage buffer on each call: there are no promises, host tensors or implicit readbacks. Queue order determines action/step/result dependencies. `encode` permits batching multiple steps on one encoder; `reset` submits immediately, so call it before encoding a rollout, not in the middle of an unsubmitted encoder.

### Vector contract

- `numEnvs` is the number of worlds. `singleActionSpace` and `singleObservationSpace` are float32 Box descriptors of shapes `[1]` and `[5]`; `actionSpace` and `observationSpace` have shapes `[numEnvs, 1]` and `[numEnvs, 5]`. Actions have bounds [-1, 1]; observations are unbounded.
- `reset(seed = 0)` resets every world using a u32 seed and returns `results`. The constructor calls `reset(0)`. Reset reward, done flags, counters and `finalObservation` are zero.
- `step()` returns `results`. It encodes action scaling, four-substep physics at 60 Hz, observation/reward/done evaluation, and automatic reset of finished worlds in one command buffer, without host readback or a per-world host loop.
- `results` is a world-major array of `resultSchema` structs. Each row has `observation: array<f32,5>`, `finalObservation: array<f32,5>`, `reward: f32`, `terminated: u32`, `truncated: u32`, `steps: u32`, and `random: u32`. Use the exported instance schema with TypeGPU rather than duplicating byte offsets. `steps` and `random` are environment-owned episode-counter and generator state; consumers must not overwrite them.
- Autoreset is same-step: reward and flags describe the transition just completed; `finalObservation` retains its pre-reset observation. `observation` is the next policy input, already reset for finished worlds. On nonterminal steps both observations agree. `steps` is zero after reset. Non-finite position, rotation or velocity on either dynamic body terminates an episode, with zero reward; finite falling or out-of-balance states do not terminate it. An episode truncates at 600 steps (10 s), and the flags persist until the next step/reset.

### Task and device boundary

The task follows MuJoCo Playground's non-vision dense `CartpoleBalance`: observation is cart x, pole cosine and sine, cart x velocity, and pole hinge angular velocity. The matrix entries are mapped from MuJoCo's z-up frame into the port's y-up frame: sine is the pole's upright-axis x component (positive pole rotation about +z leans toward negative x). Hinge velocity is pole angular velocity about z **relative to the cart's**. Force is `10 * clamp(action, -1, 1)` N; reward's control penalty uses the supplied action, as Playground does.

Reset draws cart x uniformly in +/-0.1 m, pole angle uniformly in +/-0.034 rad and both velocities from `0.01 * N(0,1)`. A hashed counter generator and Box-Muller transform run per world on the device. The same seed reproduces on one device and driver, not necessarily across devices/drivers or against JAX's generator. Automatic resets advance only finished worlds' streams.

The environment imports `CartpoleBatch` and `BODY_LAYOUT` through the pinned physics package's public exports. TypeGPU wraps its device and buffers; `physics` exposes that batch for diagnostics. Joint damping is omitted, and the 60 Hz/four-substep timestep differs from Playground's 0.01 s. Physics accuracy against standard physics belongs to that package's tests.

## Train

```sh
bun run cli train cartpole --seed 0 --out runs/cartpole-0
bun run cli watch runs/cartpole-0
```

Training uses Playground's Brax PPO configuration: 2048 worlds, 16×30-step rollouts, 16 epochs of 32 minibatches, policy widths `[32,32,32,32]` and value widths `[256,256,256,256,256]`. Its 60M requested steps round up to 90 iterations (88,473,600 actual steps): ten training-world resets between each of nine evaluations after the initial evaluation. Evaluation uses a **stochastic** policy over 128 worlds for one full 600-step episode, as Playground's training evaluator does, and reports the mean of each episode's reward divided by its length (normally 600 steps). Stage 9's deployed policy is deterministic; this evaluator is not.

Each evaluation prints JSON with environment steps, reward per step, wall seconds (including compilation) and environment samples per second. `--threshold R` additionally reports the first evaluation reaching R; it does not shorten the schedule. The output directory must not contain a previous run. It receives `evaluations.jsonl`, a four-world `train.slrl` record appended between iterations, and a checkpoint at every evaluation, including step zero. No loss readback occurs between PPO minibatches; metrics are read once after each iteration, sharing the evaluation reward's map on evaluation iterations. Before printing an evaluation score, training aborts on non-finite checkpoint parameters, moments, normalizer statistics or reward.

`metrics.jsonl` is plain JSON Lines beside the checkpoints: one object per training iteration (1–90), also printed by the CLI. `iteration` is 1-based and `steps` counts environment transitions (983,040 per iteration). Initial evaluation remains in `evaluations.jsonl`; it is not a training iteration. Evaluation fields occur every tenth iteration, not as carried-forward scores.

All loss fields use Brax 0.14.2's `training/` names and definitions (`losses.py` 240–303):

- `total_loss`: sum of `policy_loss`, `v_loss`, and `entropy_loss`.
- `policy_loss`: negative mean of the minimum of the unclipped and clipped importance-ratio surrogates (clip range 0.7–1.3), using normalized GAE advantages.
- `v_loss`: mean squared value error times 0.25 (Brax's 0.5 times the configured value coefficient 0.5).
- `entropy_loss`: negative mean sampled tanh-normal entropy times 0.01.
- `kl_mean`: mean KL(old normal || new normal), before tanh, including Brax's `1e-5` inside the log (`distribution.py` 118–126).
- `policy_dist_mean_std`, `policy_dist_max_std`, `policy_dist_min_std`: mean/max/min of the normal scales, `softplus(raw_scale) + 0.001`.
- `policy_dist_mean_loc`, `policy_dist_max_loc`, `policy_dist_min_loc`: mean/max/min of the normal locations.

The device averages each minibatch's statistics over all 512 minibatches, equally, as Brax's `train.py` 660–688 does. In particular, distribution max/min fields are **averages of minibatch extrema**, not iteration-wide extrema. Brax's loss dictionary has no clip-fraction statistic. `training/sps` counts environment transitions once per iteration divided by its rollout/update seconds; `training/walltime` accumulates those seconds, excluding initialization, evaluation, checkpoint and recording I/O (`train.py` 691–701). At evaluation, `eval/episode_reward` is the mean episode return and `eval/episode_reward_per_step` is the mean of per-episode return/length over 128 worlds (`acting.py` 79–85, 155–167). Evaluation and training use separate worlds.

`bun --preload ./bench/preload.ts bench/metrics.ts` measures complete 2048-world iterations with loss collection on/off in eight alternating pairs after four off/on warmup pairs, including the enabled condition's final metrics copy/map. It compares total enabled/disabled time across the pairs against 1%. No per-minibatch readback is added.

Checkpoint `checkpoint-STEPS.json` describes the `shallot-ppo-1` layout and matching `.bin`: little-endian float32 parameter/gradient/Adam-moment/normalizer storage through `deviation`, followed at `countersOffset` by three uint32 counters (normalizer count low/high and Adam step). Scratch activations and rollouts are not saved. Checkpoints support policy loading; the CLI does not resume training.

`bench/qualify-training.sh playground` and `BENCH_THRESHOLD=R bash bench/qualify-training.sh port` run seeds 0, 1 and 2 on omarchy, with the existing interval-CPU gate, once-a-minute load monitoring, invalid-run retries and a total 60-minute cap per job. These are benchmarks, not tests. The reference wrapper enters Playground's CLI trainer without changing its training/evaluation configuration or precision, skips post-training video, and records compatibility accommodations in its source. See `bench/README.md` for comparison setup and measurement boundaries; results belong in the commit that records the run.

## Training page

`bun run cli watch <run-directory>` follows `metrics.jsonl`, `evaluations.jsonl`, the checkpoint list and `train.slrl`. The page draws evaluation reward per step and total, policy, value and entropy losses against environment transitions. Losses are unitless; each vertical axis names its scale and range. A series uses a logarithmic value axis when every value is positive, otherwise linear. Every plot shares the same environment-step range. Incomplete JSON Lines are held until their newline arrives. The initial evaluation at step zero is included; scores are not carried forward between evaluations. Curves show trends without hover readouts.

Choose a checkpoint and **Replay checkpoint** to record one 600-tick episode on standard physics, seed 0, through the same CLI path as `standard`. The source output names the playing checkpoint and backend; choosing another checkpoint alone does not change the scene. **Show live training** returns to the training worlds. Curves continue following the run during a replay. The panel title names the run. The scene occupies the space left of the panel, or below it on a phone; readouts stay at 12px/20px under their rails. The panel scrolls within its viewport bounds. Replay files are temporary outputs in `.replay`, not training checkpoints. `watch <record>` still opens a single record with play/pause, step scrub and live follow.

## Deterministic policy on standard physics

```sh
bun run cli standard cartpole --checkpoint runs/cartpole-0/checkpoint-88473600.bin --episodes 100 --seed 0 --record standard.slrl
bun run cli watch standard.slrl
# Benchmark, not a test: same initial states on both backends.
bun bench/standard.ts runs/cartpole-0/checkpoint-88473600.bin 100 0
```

`standard` builds a Shallot World with `StandardPhysicsPlugin` and the public `spawnCartpole`. Each tick reads public transforms and velocities, normalizes the five observations with the checkpoint statistics, runs an independent float32 CPU MLP, and applies `10 * clamp(tanh(mean), -1, 1)` N to the cart. No GPU inference runs in this scene. Episodes last 600 ticks; seeds increment from `--seed`. The JSON output contains each episode's mean reward per step and their mean. The record refuses overwrite and works with the existing viewer; its episode-ending frame retains the final pose (reset happens before the next episode), unlike the GPU environment's same-step autoreset.

The benchmark evaluates deterministic policies on both backends over the requested seeds. It reads each initial state from the port and supplies those same four float32 values to standard physics, then runs separate closed loops. It prints per-episode differences, means, population standard deviations, ranges, host/versions and the checkpoint SHA-256. It exits nonzero if the means differ by more than 5%. No trained checkpoint is required by the tests.

## Watch and replay

```sh
# Refuses to overwrite an existing record. Default: 3600 steps, seed 0.
bun run cli run cartpole --policy random --worlds 2048 --record cartpole.slrl
# Open the printed localhost URL in a WebGPU browser; no Bun window is created.
bun run cli watch cartpole.slrl --port 3000
```

`--policy scripted` applies a sinusoidal action; `random` hashes seed, world and step into actions in [-1, 1). Both policies run on the GPU. `--record-worlds 4` selects the first four worlds (default min(4, worlds)); `--readback-interval 120` drains the device ring every 120 steps. `--steps` and `--seed` select the rollout length and u32 seed. Ctrl-C finishes the current batch and closes the file. For a longer live run, use e.g. `--steps 360000` and start `watch` in another terminal once the record exists.

The page plays at 60 recorded steps per second. Pause, scrub to any recorded step, or enable **Follow live** to show the newest complete frame as the file grows. Disable follow to resume ordinary playback. The same command opens earlier files; it never resimulates them. A trailing partial frame is retained until its remaining bytes arrive. The server binds only to localhost and polls the selected file, not a directory. Playback retains the fetched frames in browser memory.

The scene uses Shallot's renderer with no physics: 0.4 × 0.2 × 0.3 m carts, radius 0.045 m poles with 1 m between capsule endpoints, and two radius 0.02 m rails with 4 m between endpoints at y=1, z=±0.07. Worlds are spaced 4.5 m apart for viewing. Transforms come from the record, without interpolation. The readout shows global step (1-based), episode (0-based), step within episode, transition reward and action. On an autoreset frame, poses and episode counter describe the **new** episode while action/reward describe the transition that ended the previous one.

### Record format v1

Little-endian, append-only, no compression or frame index. The first 256 bytes are a UTF-8 JSON object padded with spaces and ending in a newline. Its fields are `format: "shallot-cartpole-1"`, `worlds`, `hz: 60`, `policy`, `seed`, `bodyStride: 68`, `position: 0`, `rotation: 4`, and `resultBytes: 60`. The reader rejects incompatible layouts. Frame n follows at `256 + n * frameBytes`; one frame is appended per environment step, including resets, with no initial reset frame.

Each fixed-size frame concatenates:

1. `worlds * 3 * 68` f32 body rows, world-major, ground/cart/pole order. Position xyz starts at float 0 and quaternion xyzw at float 4 in each body row; the other floats are the physics package's body data, not needed for playback.
2. `worlds` f32 actions.
3. `worlds` result rows of 60 bytes: five f32 observations, five f32 final observations, f32 reward at byte 40, u32 terminated at 44, u32 truncated at 48, u32 episode steps at 52, u32 RNG state at 56.

Thus `frameBytes = worlds * 880` (3520 bytes with four recorded worlds). Frame index supplies time; there are no timestamps. `RolloutRecorder.encode` issues three device-to-device copies into a bounded ring after `env.encode`; it does not map, wait, or loop over environment worlds. Between batches, `drain` copies that ring to staging, maps once, copies the bytes and unmaps before reuse. The CLI appends the batch to the file. This bounds device memory and applies backpressure at the batch boundary, not inside the environment's step. Abrupt termination may leave an incomplete tail, which the player ignores until complete.

`bun --preload ./bench/preload.ts bench/recording.ts` compares recording on/off at 2048 worlds on the Mac, alternating order in four pairs. Its timed boundary includes GPU policy, environment encoding/submission, batch completion and, with recording enabled, readback and file append. Both conditions wait at the same 120-step batch boundary.

## Tests and installation

See [CONTRIBUTING.md](CONTRIBUTING.md). Tests use headless Dawn. At each of 600 fixed-action steps, all 1024 worlds' observation and reward are checked within 1e-5 against a float64 CPU transcription of Playground's `cartpole.py` (`_get_obs`, `_dense_reward`) and `reward.py` (`tolerance`, Gaussian/quadratic sigmoids), from the **same step's body rows**. Test-only GPU copies preserve terminal body rows before autoreset. Environment stepping never copies them back. A recording test compares 605 frames (including an autoreset and partial final batch) byte-for-byte with independent per-step copies, then plays the file through the page's scene under Node and checks every body's position and quaternion at every frame. Separate tests cover seeded reset reproducibility and distributions, force scaling/clamping, truncation/autoreset and non-finite termination.

The physics dependency uses `git+https://github.com/dylanebert/shallot-gpu-physics.git/#<commit>`. Bun rewrites the GitHub `git+https` form to an unauthenticated tarball API request unless the path ends in a slash; the trailing slash preserves Git transport and its credential-helper authentication for this private repository. Do not embed a token in the URL.
