"""Summarize complete seeded jobs; never pool load-invalid attempts.

Usage: python3 bench/summarize-training.py PLAYGROUND_DIR PORT_DIR MAC_DIR
The first two directories contain seed-N-attempt-M/run.log. Mac contains
seed-N.log. All three valid seeds must have completed the full schedule.
"""
import json
import math
from pathlib import Path
import statistics
import struct
import sys


def read(path, require_load):
    text = path.read_text()
    if require_load and not text.rstrip().endswith("Run valid"):
        return None
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    evaluations = [row["evaluation"] for row in rows if "evaluation" in row]
    if len(evaluations) != 10 or evaluations[-1]["steps"] != 88473600:
        return None
    # Mac logs sit beside their checkpoint directory. Audit resident snapshots
    # rather than trusting reward math to propagate a NaN policy to the host.
    checkpoint_root = path.with_suffix("")
    for evaluation in evaluations:
        checkpoint = checkpoint_root / f"checkpoint-{evaluation['steps']}.json"
        if checkpoint.exists():
            meta = json.loads(checkpoint.read_text())
            data = checkpoint.with_suffix(".bin").read_bytes()
            values = struct.unpack_from(f"<{meta['layout']['parameters']}f", data)
            policy_end = meta["layout"]["v"]["layers"][0]["weight"]
            evaluation["nonFinitePolicyParameters"] = sum(not math.isfinite(x) for x in values[:policy_end])
            evaluation["nonFiniteValueParameters"] = sum(not math.isfinite(x) for x in values[policy_end:])
    host = next(row for row in rows if "host" in row)
    loads = [row["load"]["competingCpu"] for row in rows if "load" in row]
    return dict(log=str(path), host=host, evaluations=evaluations,
                maxCompetingCpu=max(loads) if loads else None)


def runs(root, load):
    result = []
    for seed in range(3):
        candidates = sorted(root.glob(f"seed-{seed}-attempt-*/run.log")) if load else [root / f"seed-{seed}.log"]
        valid = [run for path in candidates if path.exists() and (run := read(path, load)) is not None]
        if len(valid) != 1:
            raise SystemExit(f"Expected one complete valid seed {seed} in {root}; found {len(valid)}")
        result.append(dict(seed=seed, **valid[0]))
    return result


reference = runs(Path(sys.argv[1]), True)
port = runs(Path(sys.argv[2]), True)
mac = runs(Path(sys.argv[3]), False)
median = statistics.median(run["evaluations"][-1]["rewardPerStep"] for run in reference)
threshold = median * 0.95
for run in reference + port + mac:
    run["firstThreshold"] = next((e for e in run["evaluations"] if e["rewardPerStep"] >= threshold and e.get("nonFinitePolicyParameters", 0) == 0), None)
print(json.dumps(dict(referenceMedianFinal=median, threshold=threshold, playground=reference, port4090=port, portMac=mac), indent=4))
