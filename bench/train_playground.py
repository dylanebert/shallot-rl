"""Time Playground's CLI trainer, or Brax's published Ant PPO schedule on MJX.

Only compatibility replacement is Brax's removed initialization replication API.
The reported curve runs from trainer entry (including compilation) to its final
stochastic evaluation callback. Render checkpoints separately.
"""
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import types
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jp
import numpy as np

if not hasattr(jax, "device_put_replicated"):
    def replicate(tree, devices):
        mesh = jax.sharding.Mesh(np.array(devices), ("replica",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("replica"))
        return jax.tree.map(lambda x: jax.device_put(jp.stack([x] * len(devices)), sharding), tree)
    jax.device_put_replicated = replicate

from brax.training.agents.ppo import train as trainer


invalid = False
stop = threading.Event()
def load():
    global invalid
    value = json.loads(subprocess.check_output(["bun", str(Path(__file__).with_name("load.ts"))], text=True))
    invalid |= value["competingCpu"] > 100
    print(json.dumps(dict(load=value)), flush=True)
    return value["competingCpu"]

def monitor():
    while not stop.wait(60):
        load()

class Finished(Exception):
    pass

original = trainer.train
def train(*args, **kwargs):
    if load() > 100:
        raise SystemExit("Load gate refused start")
    print(json.dumps(dict(host=platform.node(), platform=platform.platform(), devices=str(jax.devices()), python=platform.python_version(),
        precision=jax.config.jax_default_matmul_precision,
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"],text=True).strip(),
        trainerSHA256=hashlib.sha256(inspect.getsource(trainer).encode()).hexdigest(),
        playgroundRevision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        versions={p:importlib.metadata.version(p) for p in ["playground","brax","flax","jax","jaxlib","jax-cuda12-plugin","jax-cuda12-pjrt","mujoco-mjx","mujoco","mujoco-warp","warp-lang","numpy"]})),flush=True)
    callback = kwargs.get("progress_fn", lambda *_: None)
    start = time.monotonic()
    threading.Thread(target=monitor, daemon=True).start()
    def progress(steps, metrics):
        elapsed = time.monotonic()-start
        print(json.dumps(dict(evaluation=dict(steps=int(steps), rewardPerStep=float(metrics["eval/episode_reward"])/kwargs["episode_length"],
            episodeReward=float(metrics["eval/episode_reward"]), wallSeconds=elapsed, samplesPerSecond=steps/elapsed,
            trainingSps=float(metrics.get("training/sps",0))))),flush=True)
        callback(steps,metrics)
    kwargs["progress_fn"] = progress
    original(*args, **kwargs)
    stop.set()
    load()
    print("Run INVALID" if invalid else "Run valid", flush=True)
    if invalid:
        raise SystemExit(1)
    raise Finished
trainer.train = train
try:
    if "--env_name=ant" in sys.argv or any(
        flag == "--env_name" and value == "ant" for flag, value in zip(sys.argv, sys.argv[1:])
    ):
        import argparse
        from brax_ant import PPO, environment, transfer_environment

        parser = argparse.ArgumentParser()
        parser.add_argument("--env_name", choices=["ant"], required=True)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--save_checkpoint_path")
        parser.add_argument("--ant_transfer", action="store_true")
        args = parser.parse_args()
        env = transfer_environment() if args.ant_transfer else environment()
        schedule = PPO | {"episode_length": 3000} if args.ant_transfer else PPO
        trainer.train(env, **schedule, seed=args.seed, save_checkpoint_path=args.save_checkpoint_path)
    else:
        # The CLI's unused video dependency cannot import with NumPy 2.5.
        sys.modules["mediapy"] = types.ModuleType("mediapy")
        from learning import train_jax_ppo as cli

        if os.environ.get("BENCH_ASSERT_BERKELEY_WARP_MASK") == "1":
            from mujoco_warp import OverflowType

            load_environment = cli.registry.load

            def checked_load(*args, **kwargs):
                env = load_environment(*args, **kwargs)
                mask = env.mjx_model.opt._impl.warn_overflow
                iteration_bits = OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS
                if int(mask) != 2559 or mask & iteration_bits:
                    raise RuntimeError(f"Expected stock Berkeley Warp warning mask 2559, got {mask}")
                print(json.dumps(dict(warnOverflow=int(mask))), flush=True)
                return env

            cli.registry.load = checked_load

        cli.run()
except Finished:
    pass
