#!/usr/bin/env bash
# One attempt; a load-invalid run or >5% disagreement stops qualification.
set -eu
root=$(pwd)
export BENCH_ROOT_PID=${BENCH_ROOT_PID:-$$}
mode=${1:?usage: bash bench/qualify.sh playground|port|physics}
case "$mode" in playground|port|physics) ;; *) exit 2 ;; esac
finish() { printf '%s mode=%s exit=%s\n' "$(date -u +%FT%TZ)" "$mode" "$?" > "$root/$mode.done"; }
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
rm -f "$mode-pair.qualified" "$mode.done"
for run in 1 2; do
    if [ "$mode" = playground ]; then
        (cd "$HOME/kex/reference/mujoco-playground"; .venv/bin/python "$root/bench/playground.py") > "$mode-$run.log" 2>&1
    elif [ "$mode" = physics ]; then
        bun --preload ./bench/preload.ts bench/environment.ts --physics-only > "$mode-$run.log" 2>&1
    else
        bun --preload ./bench/preload.ts bench/environment.ts > "$mode-$run.log" 2>&1
    fi
done
python3 - "$mode" <<'PY'
import json
import sys
from pathlib import Path
mode = sys.argv[1]
def rows(run):
    text = Path(f"{mode}-{run}.log").read_text()
    assert "Run valid" in text, "load-invalid or incomplete run"
    result = {}
    for line in text.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if "worldStepsPerSecond" in data:
            result[data["count"], data["boundary"]] = data["worldStepsPerSecond"]
    return result
first, second = rows(1), rows(2)
assert len(first) == (8 if mode == "playground" else 16) and first.keys() == second.keys(), "incomplete pair"
for key in first:
    difference = abs(first[key] - second[key]) / min(first[key], second[key])
    print(key, first[key], second[key], difference * 100, flush=True)
    assert difference <= 0.05, f"{key}: pair differs by >5%"
Path(f"{mode}-pair.qualified").write_text("Both runs load-valid; every throughput row agrees within 5%.\n")
PY
