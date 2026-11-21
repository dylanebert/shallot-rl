"""Benchmark the installed Brax trainer, with AST-extracted update diagnostics.

The whole-iteration path is the original training_epoch, unmodified. A hook at
its timing wrapper stops training after measurement. Diagnostic rollout/update
functions split training_step at the existing normalizer update; no math changes.
Run from Playground's pinned checkout and its own venv.
--env_name selects CartpoleBalance (default), HumanoidWalk, Go1JoystickFlatTerrain,
BerkeleyHumanoidJoystickFlatTerrain, Op3Joystick, or ant. The locomotion tasks
measure only updates after warmup.
"""
import argparse
import ast
import copy
import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

update_only_tasks = ("Go1JoystickFlatTerrain", "BerkeleyHumanoidJoystickFlatTerrain", "Op3Joystick", "ant")
parser = argparse.ArgumentParser()
parser.add_argument("--env_name", choices=("CartpoleBalance", "HumanoidWalk", *update_only_tasks), default="CartpoleBalance")
args = parser.parse_args()

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jp
import numpy as np

requested_precision = os.environ.get("BENCH_MATMUL_PRECISION", "default")
if requested_precision not in ("default", "highest"):
    raise ValueError("BENCH_MATMUL_PRECISION must be default or highest")
if requested_precision == "highest":
    jax.config.update("jax_default_matmul_precision", "highest")
# Brax 0.14.2 initialization uses a removed JAX convenience API. Follow
# JAX's documented pmap migration replacement, outside all timed calls.
# This preserves its leading device axis, not new-style true replication.
replication_compat = not hasattr(jax, "device_put_replicated")
if replication_compat:
    def device_put_replicated(tree, devices):
        mesh = jax.sharding.Mesh(np.array(devices), ("replica",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("replica"))
        return jax.tree.map(lambda x: jax.device_put(jp.stack([x] * len(devices)), sharding), tree)
    jax.device_put_replicated = device_put_replicated
from brax.training.agents.ppo import train as trainer
from brax.training.agents.ppo import networks
from mujoco_playground import registry
from mujoco_playground._src import wrapper
from mujoco_playground.config import dm_control_suite_params, locomotion_params

ant = args.env_name == "ant"
update_only_task = args.env_name in update_only_tasks
if ant:
    from brax_ant import PPO, environment as ant_environment

    worlds, steps = PPO["num_envs"], PPO["unroll_length"]
    samples = PPO["batch_size"] * PPO["num_minibatches"] * steps
else:
    worlds, steps = 8192, 20
    samples = worlds * steps if update_only_task else 983040

invalid = False

def load(label):
    global invalid
    env = dict(os.environ, BENCH_ROOT_PID=os.environ.get("BENCH_ROOT_PID", str(os.getpid())))
    snapshot = json.loads(subprocess.check_output(["bun", str(Path(__file__).with_name("load.ts"))], text=True, env=env))
    invalid |= snapshot["competingCpu"] > 100
    print(json.dumps(dict(label=label, **snapshot)), flush=True)
    return snapshot["competingCpu"]

if load("start") > 100:
    raise SystemExit("Load gate refused start")
def clocks():
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw,utilization.gpu", "--format=csv"], text=True).strip(), flush=True)

clocks()
source = inspect.getsource(trainer)
print(json.dumps(dict(host=platform.node(), platform=platform.platform(), python=sys.version,
    devices=str(jax.devices()), playgroundRevision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), trainerFile=trainer.__file__, trainerSHA256=hashlib.sha256(source.encode()).hexdigest(), initializationReplicationShim=replication_compat,
    envName=args.env_name,
    versions={p: importlib.metadata.version(p) for p in ["playground", "brax", "flax", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "mujoco-mjx", "mujoco", "mujoco-warp", "warp-lang", "numpy"]})), flush=True)
print("The initialization-only device_put_replicated compatibility shim, when active, uses JAX's documented leading-axis NamedSharding replacement, outside timing. Flax's actual version is recorded above. The installed Brax source is not edited.", flush=True)
if update_only_task:
    print(f"{args.env_name}: Update only, {worlds} envs, {steps} steps per trajectory, 4 epochs x 32 minibatches. The original rollout prepares the resident batch; the unmodified training_step suffix includes normalization, draws, SGD and metrics. Compilation excluded; synchronize once at the end.", flush=True)
else:
    print(f"{args.env_name}: Whole: original Brax training_epoch pmap with one original training_step (16x30 rollout, normalizer, 16 epochs x32 minibatches, optimizer and metric reductions). Update: AST-extracted unchanged training_step suffix, normalizer through SGD and new TrainingState; fresh seeded JAX permutations/entropy draws included. Device-resident input batch generated by unchanged rollout prefix, outside update-only interval. Warmup/compilation excluded; final block_until_ready, no readback in an iteration. 2048 envs; both rates count the 983040-sample batch once, not sixteen times. Whole iterations include each task's differing physics; update-only uses resident data.", flush=True)

class Finished(Exception):
    pass

def benchmark_hook(training_state, env_state, key, epoch, rollout_fn, update_fn):
    rollout = jax.pmap(rollout_fn, axis_name=trainer._PMAP_AXIS_NAME)
    update = jax.pmap(update_fn, axis_name=trainer._PMAP_AXIS_NAME)
    print(json.dumps(dict(requestedPrecision=requested_precision,
        effectiveMatmulPrecision=jax.config.jax_default_matmul_precision,
        precisionEnvironment={k: v for k, v in os.environ.items() if "TF32" in k or k in ("XLA_FLAGS", "JAX_DEFAULT_MATMUL_PRECISION")})), flush=True)
    # Training's epoch donates state/env. Do not retain aliases across that call.
    def whole(ts, es, k):
        ts, es, metrics = epoch(ts, es, k)
        jax.block_until_ready((ts, es, metrics))
        return ts, es
    if not update_only_task:
        training_state, env_state = whole(training_state, env_state, key)
    env_state, data, key_sgd, new_key = jax.block_until_ready(rollout(training_state, env_state, key))
    training_state = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))[0][0]
    if update_only_task:
        # Use the update's own output sharding for the measured call, not the initializer's.
        for _ in range(3):
            training_state = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))[0][0]
        profile = os.environ.get("BENCH_PROFILE_DIR")
        if profile:
            Path(profile).mkdir(parents=True, exist_ok=True)
            Path(profile, "update.hlo.txt").write_text(update.lower(training_state, data, key_sgd, new_key, env_state).compile().as_text())
            with jax.profiler.trace(profile, create_perfetto_trace=True):
                for _ in range(2):
                    training_state = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))[0][0]
            print(json.dumps(dict(profile=profile)), flush=True)
            raise Finished()
        # BENCH_UPDATES timed updates, each its own synchronized interval.
        load("before timing")
        samples = []
        for _ in range(int(os.environ.get("BENCH_UPDATES", "5"))):
            start = time.perf_counter()
            training_state = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))[0][0]
            samples.append((time.perf_counter()-start)*1000)
            print(json.dumps(dict(updateOnly=True, ms=samples[-1])), flush=True)
        print(json.dumps(dict(updateOnly=True, medianMs=sorted(samples)[len(samples)//2], samples=samples)), flush=True)
        load("end")
        clocks()
        print("Run INVALID" if invalid else "Run valid", flush=True)
        raise Finished()
    # Exercise both call paths after the extracted update has established its
    # output shardings, before timing. The first epoch after that transition
    # can otherwise recompile even though an initial epoch already ran.
    for _ in range(3):
        training_state, env_state = whole(training_state, env_state, key)
        env_state, data, key_sgd, new_key = jax.block_until_ready(rollout(training_state, env_state, key))
        training_state = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))[0][0]
    # Inspect the optimized update executable outside every timed interval.
    compiled_text = update.lower(training_state, data, key_sgd, new_key, env_state).compile().as_text()
    matmul_lines = [line.strip() for line in compiled_text.splitlines()
                    if " dot(" in line or "operand_precision=" in line or "algorithm=" in line
                    or "__cublas" in line or "triton_gemm_config" in line]
    print(json.dumps(dict(compiledUpdateSHA256=hashlib.sha256(compiled_text.encode()).hexdigest(),
                          compiledUpdateMatmulLines=matmul_lines)), flush=True)
    # BENCH_PROFILE_DIR: instead of timing, trace two updates with JAX's profiler (its
    # perfetto trace lists every kernel) and keep the optimized HLO beside it.
    profile = os.environ.get("BENCH_PROFILE_DIR")
    if profile:
        Path(profile).mkdir(parents=True, exist_ok=True)
        Path(profile, "update.hlo.txt").write_text(compiled_text)
        with jax.profiler.trace(profile, create_perfetto_trace=True):
            for _ in range(2):
                output = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))
                training_state = output[0][0]
        print(json.dumps(dict(profile=profile)), flush=True)
        raise Finished()
    for pair in range(3):
        for update_only in ([False, True] if pair % 2 == 0 else [True, False]):
            start = time.perf_counter()
            if update_only:
                output = jax.block_until_ready(update(training_state, data, key_sgd, new_key, env_state))
                training_state = output[0][0]
            else:
                training_state, env_state = whole(training_state, env_state, key)
            ms = (time.perf_counter() - start) * 1000
            print(json.dumps(dict(pair=pair, updateOnly=update_only, ms=ms, samplesPerSecond=983040000/ms)), flush=True)
            load(f"pair {pair} {'update' if update_only else 'whole'}")
            # Do not retain an alias to data referencing a donated state.
            rollout_start = time.perf_counter()
            env_state, data, key_sgd, new_key = jax.block_until_ready(rollout(training_state, env_state, key))
            print(json.dumps(dict(pair=pair, rolloutDiagnosticMs=(time.perf_counter()-rollout_start)*1000)), flush=True)
    load("end")
    clocks()
    print("Run INVALID" if invalid else "Run valid", flush=True)
    raise Finished()

module = ast.parse(source)
train = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "train")
step = next(n for n in train.body if isinstance(n, ast.FunctionDef) and n.name == "training_step")
split = next(i for i, n in enumerate(step.body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "normalizer_params" for t in n.targets))
rollout = copy.deepcopy(step)
rollout.name = "benchmark_rollout"
rollout.args = ast.parse("def f(training_state, state, key): pass").body[0].args
rollout.returns = None
# Original first statement unpacks carry; explicit arguments replace it.
rollout.body = copy.deepcopy(step.body[1:split]) + ast.parse("return state, data, key_sgd, new_key").body
update = copy.deepcopy(step)
update.name = "benchmark_update"
update.args = ast.parse("def f(training_state, data, key_sgd, new_key, state): pass").body[0].args
update.returns = None
update.body = copy.deepcopy(step.body[split:])
idx = train.body.index(step) + 1
train.body[idx:idx] = [rollout, update]
timing = next(n for n in train.body if isinstance(n, ast.FunctionDef) and n.name == "training_epoch_with_timing")
timing.body = ast.parse("return benchmark_hook(training_state, env_state, key, training_epoch, benchmark_rollout, benchmark_update)").body
ast.fix_missing_locations(module)
namespace = dict(vars(trainer), benchmark_hook=benchmark_hook)
exec(compile(module, trainer.__file__, "exec"), namespace)
params = dict(PPO) if ant else dict((locomotion_params if update_only_task else dm_control_suite_params).brax_ppo_config(args.env_name, impl="warp"))
network = params.pop("network_factory", {})
params.update(num_timesteps=samples, num_evals=1, run_evals=False, log_training_metrics=False, seed=0,
              network_factory=functools.partial(networks.make_ppo_networks, **network))
print(json.dumps(dict(config={k: str(v) for k, v in params.items()})), flush=True)
environment = ant_environment() if ant else registry.load(args.env_name, config_overrides={"impl": "warp"})
print(json.dumps(dict(envName=args.env_name, observations=environment.observation_size,
                      actions=environment.action_size, dt=float(environment.dt),
                      episodeLength=params["episode_length"])), flush=True)
try:
    if not ant:
        params["wrap_env_fn"] = wrapper.wrap_for_brax_training
    namespace["train"](environment=environment, **params)
except Finished:
    sys.exit(int(invalid))
raise RuntimeError("Benchmark hook was not reached")
