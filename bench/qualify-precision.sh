#!/usr/bin/env bash
# One cap covers all three measurements, load-gate waits, and invalid-run retries.
set -eu
export BENCH_ROOT_PID=${BENCH_ROOT_PID:-$$}
root=$(pwd)
if [ "${1:-}" = --attempt ]; then
    results=${BENCH_RESULTS:?}
    if ! (bun check && bun run lint && bun run test) > "$results/checks.log" 2>&1; then
        echo "Checks failed: $results/checks.log" | tee "$results/result"
        exit 1
    fi
    for name in brax-default brax-highest port; do
        number=0
        while :; do
            number=$((number + 1))
            log="$results/$name-attempt-$number.log"
            status=0
            start=$(date -u +%FT%TZ)
            if [ "$name" = port ]; then
                bash bench/qualify-learner.sh port --attempt > "$log" 2>&1 || status=$?
            else
                BENCH_MATMUL_PRECISION=${name#brax-} bash bench/qualify-learner.sh brax --attempt > "$log" 2>&1 || status=$?
            fi
            printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$number" "$start" "$(date -u +%FT%TZ)" "$status" | tee -a "$results/outcomes.tsv"
            if [ "$status" -eq 0 ]; then break; fi
            if ! grep -q 'Run INVALID\|Load gate refused start' "$log"; then
                echo "Implementation failed: $log" | tee "$results/result"
                exit "$status"
            fi
        done
    done
    echo "All three measurements load-valid" | tee "$results/result"
    exit 0
fi
export BENCH_RESULTS="$root/learner-runs/precision-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$BENCH_RESULTS"
export PYTHONPATH="$root/.venv/lib/python3.13/site-packages${PYTHONPATH:+:$PYTHONPATH}"
printf '%s\n' "${BENCH_BASE_REVISION:-$(git rev-parse HEAD)}" > "$BENCH_RESULTS/revision"
find src bench -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum > "$BENCH_RESULTS/source-sha256"
printf 'measurement\tattempt\tstart\tend\texit\n' > "$BENCH_RESULTS/outcomes.tsv"
status=0
# Reserve the final 30 seconds for termination; the timeout covers gate sleeps.
remaining=$((3570 - SECONDS))
timeout --signal=TERM --kill-after=30s "${remaining}s" bash "$0" --attempt > "$BENCH_RESULTS/job.log" 2>&1 || status=$?
if [ "$status" -ne 0 ]; then
    printf 'Job exit %s (124/137 means total cap reached)\n' "$status" | tee -a "$BENCH_RESULTS/result"
fi
printf 'Results: %s\n' "$BENCH_RESULTS"
exit "$status"
