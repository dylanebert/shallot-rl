"""Run testspeed throughput with an optional separate solver-iteration diagnostic.

Usage: <mujoco-warp venv>/bin/python bench/testspeed.py <model.xml> [world counts...] [--measure_solver]
Run from the pinned mujoco-warp checkout so its git revision is recorded.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading


def command(*args):
    return subprocess.check_output(args, text=True).strip()


parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("counts", type=int, nargs="*", default=[1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072])
parser.add_argument("--measure_solver", action="store_true")
args = parser.parse_args()
invalid = False


def load(label):
    global invalid
    from pathlib import Path

    env = dict(os.environ, BENCH_ROOT_PID=os.environ.get("BENCH_ROOT_PID", str(os.getpid())))
    snapshot = json.loads(subprocess.check_output(
        ["bun", str(Path(__file__).with_name("load.ts"))], text=True, env=env))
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
                      revision=command("git", "rev-parse", "HEAD"), model=os.path.abspath(args.model),
                      versions={p: importlib.metadata.version(p) for p in ["mujoco-warp", "mujoco", "warp-lang", "numpy"]})), flush=True)
print("Boundary: testspeed 1000 steps, per-step captured graph launch+synchronize wall intervals summed; callback readbacks outside intervals. overflow_behavior=continue permits the model's solver iteration limits; inspect reports for capacity overflows. Optional solver measurement is a separate diagnostic. Compilation excluded. No model overrides.", flush=True)
for count in args.counts:
    for diagnostic in ([None, "measure_solver"] if args.measure_solver else [None]):
        command_args = [sys.executable, "-m", "mujoco_warp.testspeed", args.model, "--nworld", str(count), "--format=human" if diagnostic else "--format=json", "--overflow_behavior", "continue"]
        if diagnostic:
            command_args.append(f"--{diagnostic}")
        print(json.dumps(dict(count=count, diagnostic=diagnostic, command=command_args)), flush=True)
        subprocess.run(command_args, check=True)
        load(f"after {count} diagnostic={diagnostic}")
stop.set()
load("end")
clocks()
print("Run INVALID" if invalid else "Run valid", flush=True)
sys.exit(int(invalid))
