"""Kernel time per name in a JAX profiler trace (learner_brax.py's BENCH_PROFILE_DIR).

python3 bench/trace_kernels.py <dir>/plugins/profile/<run>/<host>.trace.json.gz [updates=2]
Sums each GPU kernel's durations over the traced updates, divided by their count.
"""
import collections
import gzip
import json
import sys

trace = json.load(gzip.open(sys.argv[1]))["traceEvents"]
updates = int(sys.argv[2]) if len(sys.argv) > 2 else 2
devices = {e["pid"] for e in trace if e.get("ph") == "M" and e.get("name") == "process_name"
           and "/device:GPU" in e["args"]["name"]}
kernels = [e for e in trace if e.get("ph") == "X" and e["pid"] in devices]
total = collections.defaultdict(lambda: [0.0, 0])
for e in kernels:
    total[e["name"]][0] += e["dur"] / 1000 / updates
    total[e["name"]][1] += 1
gemm = sum(ms for name, (ms, _) in total.items() if "gemm" in name)
print(json.dumps(dict(updateMs=sum(ms for ms, _ in total.values()), gemmMs=gemm, kernels=len(total))))
for name, (ms, count) in sorted(total.items(), key=lambda x: -x[1][0]):
    print(f"{ms:9.1f} {count // updates:6d}  {name}")
