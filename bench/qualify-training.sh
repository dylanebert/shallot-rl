#!/usr/bin/env bash
# One 60-minute cap includes the three seeds, gate waits and invalid retries.
set -eu
export BENCH_ROOT_PID=${BENCH_ROOT_PID:-$$}
root=$(pwd)
if [ "${2:-}" != --attempt ]; then
    kind=${1:?Use playground or port}
    export BENCH_RESULTS="$root/training-runs/$kind-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    mkdir -p "$BENCH_RESULTS"
    git rev-parse HEAD > "$BENCH_RESULTS/revision"
    find src bench -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum > "$BENCH_RESULTS/source-sha256"
    status=0
    timeout --signal=TERM --kill-after=30s "${BENCH_CAP_SECONDS:-3570}s" bash "$0" "$kind" --attempt > "$BENCH_RESULTS/job.log" 2>&1 || status=$?
    printf 'Exit %s (124/137: 60-minute cap); results %s\n' "$status" "$BENCH_RESULTS" | tee "$BENCH_RESULTS/result"
    exit "$status"
fi
kind=$1
for seed in 0 1 2; do
    attempt=0
    while :; do
        while ! bun -e 'import {hostLoad} from "./bench/load"; const l=hostLoad(); console.log(JSON.stringify(l)); process.exit(l.competingCpu>100?1:0)'; do sleep 60; done
        attempt=$((attempt+1))
        out="$BENCH_RESULTS/seed-$seed-attempt-$attempt"
        mkdir "$out"
        status=0
        if [ "$kind" = playground ]; then
            (cd "$HOME/kex/reference/mujoco-playground"; PYTHONPATH="$HOME/kex/scratch/rl-cartpole-learner/.venv/lib/python3.13/site-packages${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python "$root/bench/train_playground.py" --env_name CartpoleBalance --impl warp --seed "$seed" --logdir "$out/checkpoints") > "$out/run.log" 2>&1 || status=$?
        elif [ "$kind" = port ]; then
            bun bench/train.ts --seed "$seed" --out "$out/run" ${BENCH_THRESHOLD:+--threshold "$BENCH_THRESHOLD"} > "$out/run.log" 2>&1 || status=$?
        else exit 2; fi
        printf '%s\t%s\t%s\t%s\n' "$seed" "$attempt" "$status" "$out" >> "$BENCH_RESULTS/outcomes.tsv"
        if [ "$status" -eq 0 ]; then break; fi
        if ! grep -q 'Run INVALID\|Load gate refused start' "$out/run.log"; then
            echo "Implementation failed: $out/run.log"; exit "$status"
        fi
    done
done
