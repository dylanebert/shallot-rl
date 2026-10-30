"""Audit saved float32 parameters, Adam moments and normalizer statistics."""
import glob
import json
import math
from pathlib import Path
import struct
import sys

for root in sys.argv[1:]:
    reports = []
    for name in sorted(glob.glob(root + "/checkpoint-*.json"), key=lambda p: int(Path(p).stem.split("-")[-1])):
        meta = json.loads(Path(name).read_text())
        layout = meta["layout"]
        data = Path(name).with_suffix(".bin").read_bytes()
        values = struct.unpack_from(f"<{len(data)//4}f", data)
        spans = dict(parameters=(0, layout["parameters"]), firstMoment=(layout["firstMoment"], layout["parameters"]),
                     secondMoment=(layout["secondMoment"], layout["parameters"]), mean=(layout["mean"], 5),
                     variance=(layout["variance"], 5), deviation=(layout["deviation"], 5))
        counts = {key: sum(not math.isfinite(x) for x in values[start:start+count]) for key, (start, count) in spans.items()}
        reports.append(dict(index=meta["evaluation"]["index"], steps=meta["evaluation"]["steps"], nonFinite=counts))
    print(json.dumps(dict(root=root, checkpoints=reports, firstNonFinite={key:next((r["index"] for r in reports if r["nonFinite"][key]), None) for key in (reports[0]["nonFinite"] if reports else [])})))
