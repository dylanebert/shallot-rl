#!/usr/bin/env bash
# Corrected reference only: stop at one whole-run load-valid sweep or 60 minutes.
set -eu
root=$(pwd)
export BENCH_ROOT_PID=${BENCH_ROOT_PID:-$$}
if [ "${1:-}" = --attempt ]; then
    while ! bun -e 'import { hostLoad } from "./bench/load"; const load = hostLoad(); console.log(JSON.stringify(load)); process.exit(load.competingCpu > 100 ? 1 : 0);'; do
        sleep 60
    done
    cd "$HOME/kex/reference/mujoco-playground"
    exec .venv/bin/python "$root/bench/playground.py"
fi
results="$root/playground-correction/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$results"
git rev-parse HEAD > "$results/revision"
printf 'attempt\tstart\tend\texit\n' > "$results/outcomes.tsv"
deadline=$(( $(date +%s) + 3600 ))
number=0
while :; do
    # Include the timeout kill grace within the overall cap.
    remaining=$(( deadline - $(date +%s) - 30 ))
    if [ "$remaining" -le 0 ]; then
        echo '60-minute cap reached without a load-valid run' | tee "$results/result"
        exit 124
    fi
    number=$(( number + 1 ))
    start=$(date -u +%FT%TZ)
    echo "Attempt $number started $start; logs $results/attempt-$number.log"
    status=0
    timeout --signal=TERM --kill-after=30s "${remaining}s" bash "$0" --attempt > "$results/attempt-$number.log" 2>&1 || status=$?
    end=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\t%s\n' "$number" "$start" "$end" "$status" | tee -a "$results/outcomes.tsv"
    if [ "$status" -eq 0 ]; then
        echo "First load-valid run: $results/attempt-$number.log" | tee "$results/result"
        exit 0
    fi
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
        echo '60-minute cap reached without a load-valid run' | tee "$results/result"
        exit "$status"
    fi
done
