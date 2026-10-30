"""Run in the reference Playground checkout's uv venv, not system Python."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jp
from mujoco_playground import registry
from mujoco_playground._src import wrapper
from mujoco_playground.config import dm_control_suite_params

invalid = False

def command(*args):
    return subprocess.check_output(args, text=True).strip()

def load(label):
    global invalid
    env = dict(os.environ, BENCH_ROOT_PID=os.environ.get("BENCH_ROOT_PID", str(os.getpid())))
    snapshot = json.loads(subprocess.check_output(["bun", str(Path(__file__).with_name("load.ts"))], text=True, env=env))
    invalid |= snapshot["competingCpu"] > 100
    print(json.dumps(dict(label=label, **snapshot)), flush=True)
    return snapshot["competingCpu"]

def clocks():
    print(command("nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw,utilization.gpu", "--format=csv"), flush=True)

if load("start") > 100:
    raise SystemExit("Competing CPU exceeds 100%; refusing to start")
clocks()
print(json.dumps(dict(host=platform.node(), platform=platform.platform(), python=sys.version,
    revision=command("git", "rev-parse", "HEAD"), devices=str(jax.devices()),
    versions={p: importlib.metadata.version(p) for p in ["playground", "brax", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "mujoco-mjx", "mujoco", "mujoco-warp", "warp-lang", "numpy"]})), flush=True)
print("Boundary: CartpoleBalance impl=warp with trainer Vmap/Episode/AutoReset wrappers (full_reset=False default, cached first data/obs). Fixed zero actions. One jitted call nests an outer lax.scan of 16 unrolls, each an inner lax.scan of 30 steps, emitting observation/reward/done transitions (16x30=480 steps/call, fixed at every world count). 22 asynchronous calls (10560 steps), final block_until_ready. This matches PPO rollout nesting, not its policy, learner or complete compiled epoch. Initial reset, JIT and >=2s warmup excluded; no state readback in interval. No policy or learner. dt=0.01; default episode_length=1000, action_repeat=1. Port dt=1/60, four substeps, episode=600, fresh random resets, no damping and different limit response.", flush=True)
params = dm_control_suite_params.brax_ppo_config("CartpoleBalance", impl="warp")
for count in map(int, sys.argv[1:] or [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]):
    env = wrapper.wrap_for_brax_training(registry.load("CartpoleBalance", config_overrides={"impl": "warp"}), episode_length=params.episode_length, action_repeat=params.action_repeat)
    reset = jax.jit(env.reset)
    initial = jax.block_until_ready(reset(jax.random.split(jax.random.PRNGKey(0), count)))
    actions = jp.zeros((count, env.action_size))
    @jax.jit
    def unroll(state):
        def rollout_unroll(s, _):
            def step(s, _):
                s = env.step(s, actions)
                return s, (s.obs, s.reward, s.done)
            return jax.lax.scan(step, s, None, length=params.unroll_length)
        # PPO: batch_size * num_minibatches // num_envs = 16 at 2048.
        # Keep this nesting fixed when sweeping other world counts.
        return jax.lax.scan(rollout_unroll, state, None, length=16)
    def rollout():
        state = initial
        output = None
        for _ in range(22):
            state, output = unroll(state)
        return jax.block_until_ready((state, output))
    rollout()
    start = time.perf_counter()
    while time.perf_counter() - start < 2:
        rollout()
    start = time.perf_counter()
    result = rollout()
    ms = (time.perf_counter() - start) * 1000
    ws = count * 10560 * 1000 / ms
    print(json.dumps(dict(count=count, boundary="asynchronous", ms=ms, worldStepsPerSecond=ws, simulatedSecondsPerSecond=ws * 0.01)), flush=True)
    load(f"after {count}")
    del initial, result, unroll, reset, env
    jax.clear_caches()
load("end")
clocks()
print("Run INVALID" if invalid else "Run valid", flush=True)
sys.exit(int(invalid))
