# shallot-rl

Device-resident reinforcement learning environments for [Shallot](https://github.com/dylanebert/shallot). Private and experimental; no learner or training CLI yet.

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

## Tests and installation

See [CONTRIBUTING.md](CONTRIBUTING.md). Tests use headless Dawn. At each of 600 fixed-action steps, all 1024 worlds' observation and reward are checked within 1e-5 against a float64 CPU transcription of Playground's `cartpole.py` (`_get_obs`, `_dense_reward`) and `reward.py` (`tolerance`, Gaussian/quadratic sigmoids), from the **same step's body rows**. Test-only GPU copies preserve terminal body rows before autoreset. Production stepping never copies them back. Separate tests cover seeded reset reproducibility and distributions, force scaling/clamping, truncation/autoreset and non-finite termination.

The physics dependency uses `git+https://github.com/dylanebert/shallot-gpu-physics.git/#<commit>`. Bun rewrites the GitHub `git+https` form to an unauthenticated tarball API request unless the path ends in a slash; the trailing slash preserves Git transport and its credential-helper authentication for this private repository. Do not embed a token in the URL.
