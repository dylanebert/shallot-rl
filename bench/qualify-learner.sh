#!/usr/bin/env bash
# Each invocation includes gate waits and all attempts in one 60-minute cap.
set -eu
root=$(pwd)
export BENCH_ROOT_PID=${BENCH_ROOT_PID:-$$}
kind=${1:?Use brax, port, or profile}
case "$kind" in brax|port|profile) ;; *) exit 2 ;; esac
if [ "${2:-}" = --attempt ]; then
    while ! bun -e 'import { hostLoad } from "./bench/load"; const load = hostLoad(); console.log(JSON.stringify(load)); process.exit(load.competingCpu > 100 ? 1 : 0);'; do
        sleep 60
    done
    if [ "$kind" = brax ]; then
        cd "$HOME/kex/reference/mujoco-playground"
        exec .venv/bin/python "$root/bench/learner_brax.py"
    fi
    if [ "$kind" = profile ]; then
        exec bun --preload ./bench/preload.ts bench/learner.ts --profile
    fi
    exec bun --preload ./bench/preload.ts bench/learner.ts
fi
results="$root/learner-runs/$kind-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$results"
printf '%s\n' "${BENCH_BASE_REVISION:-$(git rev-parse HEAD)}" > "$results/revision"
find src bench -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum > "$results/source-sha256"
printf 'attempt\tstart\tend\texit\n' > "$results/outcomes.tsv"
deadline=$(( $(date +%s) + 3600 ))
number=0
while :; do
    remaining=$(( deadline - $(date +%s) - 30 ))
    if [ "$remaining" -le 0 ]; then
        echo '60-minute cap reached; stop and report' | tee "$results/result"
        exit 124
    fi
    number=$(( number + 1 ))
    start=$(date -u +%FT%TZ)
    status=0
    timeout --signal=TERM --kill-after=30s "${remaining}s" bash "$0" "$kind" --attempt > "$results/attempt-$number.log" 2>&1 || status=$?
    printf '%s\t%s\t%s\t%s\n' "$number" "$start" "$(date -u +%FT%TZ)" "$status" | tee -a "$results/outcomes.tsv"
    if [ "$status" -eq 0 ]; then
        echo "First load-valid run: $results/attempt-$number.log" | tee "$results/result"
        exit 0
    fi
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
        echo '60-minute cap reached; stop and report' | tee "$results/result"
        exit "$status"
    fi
    # Implementation errors are not competing-load retries.
    if ! grep -q 'Run INVALID\|Load gate refused start' "$results/attempt-$number.log"; then
        echo 'Implementation failed; stop and report' | tee "$results/result"
        exit "$status"
    fi
done
