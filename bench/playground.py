"""Run in the reference Playground checkout's uv venv, not system Python."""
import argparse
from functools import partial
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import threading

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jp
from mujoco_playground import registry
from mujoco_playground._src import locomotion, wrapper
from mujoco_playground.config import dm_control_suite_params, locomotion_params

parser = argparse.ArgumentParser()
parser.add_argument("--env_name", default="CartpoleBalance")
parser.add_argument("--berkeley_policy", type=Path, help="Brax Berkeley checkpoint directory")
parser.add_argument("counts", type=int, nargs="*", default=[1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072])
parser.add_argument("--ant-reset-audit", action="store_true", help="Time 56 simulated seconds and replay to count Ant resets")
args = parser.parse_args()
if args.ant_reset_audit and args.env_name != "ant":
    parser.error("--ant-reset-audit requires --env_name ant")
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
stop = threading.Event()
def monitor():
    while not stop.wait(60):
        load("interval")
threading.Thread(target=monitor, daemon=True).start()
clocks()
print(json.dumps(dict(host=platform.node(), platform=platform.platform(), python=sys.version,
    revision=command("git", "rev-parse", "HEAD"), devices=str(jax.devices()),
    versions={p: importlib.metadata.version(p) for p in ["playground", "brax", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "mujoco-mjx", "mujoco", "mujoco-warp", "warp-lang", "numpy"]})), flush=True)
if args.env_name == "ant":
    from types import SimpleNamespace
    from brax.envs.wrappers.training import wrap
    from brax_ant import PPO, environment

    params = SimpleNamespace(**PPO)
    backend = "mjx"
else:
    config = locomotion_params if args.env_name in locomotion.ALL_ENVS else dm_control_suite_params
    params = config.brax_ppo_config(args.env_name, impl="warp")
    backend = "warp"
    wrap = wrapper.wrap_for_brax_training

    def environment():
        return registry.load(args.env_name, config_overrides={"impl": backend})
outer = params.batch_size * params.num_minibatches // params.num_envs
berkeley = args.env_name == "BerkeleyHumanoidJoystickFlatTerrain"
if berkeley:
    from export_berkeley_brax import load_berkeley

    if args.berkeley_policy is None:
        parser.error("Berkeley requires --berkeley_policy")
    _, infer = load_berkeley(args.berkeley_policy)
calls = 60 if berkeley else (14 if args.ant_reset_audit else 22)
steps = calls * outer * params.unroll_length
print(f"Boundary: {args.env_name} backend={backend} with default trainer Vmap/Episode/AutoReset wrappers. {'Recorded policy actions' if berkeley else 'Fixed zero actions'}. One jitted call nests {outer} unrolls of {params.unroll_length} steps, emitting observation/reward/done transitions; fixed at every world count. {calls} asynchronous calls ({steps} steps), final block_until_ready. PPO rollout nesting only: no policy or learner. Initial reset, JIT and >=2s warmup excluded; no state readback in interval. episode_length={params.episode_length}, action_repeat={params.action_repeat}.", flush=True)
def run_berkeley(count, dt, env, reset):
    key = jax.random.PRNGKey(42)
    initial = jax.block_until_ready(reset(jax.random.split(key, count)))
    if steps * dt != 24:
        raise ValueError("Expected 24 simulated seconds for Berkeley")
    @partial(jax.jit, static_argnames=("capture",))
    def unroll(state, events, controls, *, capture=False):
        def rollout_unroll(carry, actions):
            def step(carry, action):
                s, events = carry
                renew = s.info["step"] >= 500
                push = (s.info["push_step"] + 1) % s.info["push_interval_steps"] == 0
                if capture:
                    action, _ = infer(s.obs, key)
                s = env.step(s, action)
                events += jp.stack((renew, push, s.done != 0))
                return (s, events), action if capture else (s.obs, s.reward, s.done)
            return jax.lax.scan(step, carry, actions, length=params.unroll_length)
        return jax.lax.scan(rollout_unroll, (state, events), controls, length=outer)
    initial_events = jax.block_until_ready(jp.zeros((3, count), dtype=jp.int32))
    state, prelude_events = initial, initial_events
    # The original 8.8 s run is now a policy-driven prelude. Leave all task clocks intact.
    for _ in range(22):
        (state, prelude_events), _ = unroll(state, prelude_events, None, capture=True)
    start_state = jax.block_until_ready(state)
    captured_events = initial_events
    controls = []
    for _ in range(calls):
        (state, captured_events), output = unroll(state, captured_events, None, capture=True)
        controls.append(output)
    jax.block_until_ready((state, captured_events, controls))
    del state, output, captured_events
    def rollout(state, plan):
        events = initial_events
        output = None
        for actions in plan:
            (state, events), output = unroll(state, events, actions)
        return jax.block_until_ready((state, events, output))
    warm_controls = controls[:1]
    rollout(initial, warm_controls)
    start = time.perf_counter()
    while time.perf_counter() - start < 2:
        rollout(initial, warm_controls)
    start = time.perf_counter()
    result = rollout(start_state, controls)
    ms = (time.perf_counter() - start) * 1000
    ws = count * steps * 1000 / ms
    print(json.dumps(dict(env_name=args.env_name, count=count, dt=dt, boundary="asynchronous", ms=ms, worldStepsPerSecond=ws, simulatedSecondsPerSecond=ws * dt)), flush=True)
    events = jax.device_get(result[1])
    print(json.dumps(dict(eventsPerWorld={
        name: dict(total=int(row.sum()), mean=float(row.mean()), min=int(row.min()), max=int(row.max()))
        for name, row in zip(("commandRenewals", "pushes", "resets"), events)
    })), flush=True)
    load(f"after {count}")

for count in args.counts:
    task = environment()
    dt = float(task.dt)
    env = wrap(task, episode_length=params.episode_length, action_repeat=params.action_repeat)
    reset = jax.jit(env.reset)
    if berkeley:
        run_berkeley(count, dt, env, reset)
        del reset, env
        jax.clear_caches()
        continue
    initial = jax.block_until_ready(reset(jax.random.split(jax.random.PRNGKey(0), count)))
    actions = jp.zeros((count, env.action_size))
    @jax.jit
    def unroll(state):
        def rollout_unroll(s, _):
            def step(s, _):
                s = env.step(s, actions)
                return s, (s.obs, s.reward, s.done)
            return jax.lax.scan(step, s, None, length=params.unroll_length)
        # Keep the configured training nesting fixed across world counts.
        return jax.lax.scan(rollout_unroll, state, None, length=outer)
    def rollout():
        state = initial
        output = None
        for _ in range(calls):
            state, output = unroll(state)
        return jax.block_until_ready((state, output))
    rollout()
    start = time.perf_counter()
    while time.perf_counter() - start < 2:
        rollout()
    start = time.perf_counter()
    result = rollout()
    ms = (time.perf_counter() - start) * 1000
    ws = count * steps * 1000 / ms
    print(json.dumps(dict(env_name=args.env_name, count=count, dt=dt, boundary="asynchronous", ms=ms, steps=steps, msPerBatchedStep=ms / steps, worldStepsPerSecond=ws, simulatedSecondsPerSecond=ws * dt)), flush=True)
    load(f"after {count}")
    if args.ant_reset_audit:
        @jax.jit
        def audit(state):
            def step(s, _):
                s = env.step(s, actions)
                timeout = s.info['truncation']
                return s, jp.stack((jp.sum(s.done - timeout), jp.sum(timeout)))
            state, counts = jax.lax.scan(step, state, None, length=outer * params.unroll_length)
            return state, counts.sum(axis=0)
        state = initial
        totals = jp.zeros(2)
        for _ in range(calls):
            state, counts = audit(state)
            totals += counts
        terminated, truncated = map(int, totals)
        print(json.dumps(dict(terminated=terminated, truncated=truncated)), flush=True)
        del state, audit
    del initial, result, unroll, reset, env
    jax.clear_caches()
stop.set()
load("end")
clocks()
print("Run INVALID" if invalid else "Run valid", flush=True)
sys.exit(int(invalid))
