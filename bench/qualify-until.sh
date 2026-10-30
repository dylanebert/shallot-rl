#!/usr/bin/env bash
# Linux/omarchy: fresh complete attempts, no retained pair across attempts.
set -eu
root=$(pwd)
for mode in playground port physics; do
    for file in "$mode-1.log" "$mode-2.log" "$mode-qualification.log" "$mode.done" "$mode-pair.qualified"; do
        if [ -e "$file" ]; then
            echo "Preserve existing output before starting: $file" >&2
            exit 2
        fi
    done
done
results="$root/qualification-attempts/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$results"
git rev-parse HEAD > "$results/revision"
printf 'attempt\tstart\tend\texit\tplayground\tport\tphysics\n' > "$results/outcomes.tsv"
deadline=$(( $(date +%s) + 86400 ))
number=0
while :; do
    # Reserve the kill grace inside the 24-hour cap.
    remaining=$(( deadline - $(date +%s) - 30 ))
    if [ "$remaining" -le 0 ]; then
        echo '24-hour qualification deadline reached' | tee "$results/result"
        exit 124
    fi
    number=$(( number + 1 ))
    attempt="$results/attempt-$number"
    mkdir "$attempt"
    start=$(date -u +%FT%TZ)
    echo "Attempt $number started $start; $remaining seconds remain; logs $attempt"
    # Every attempt starts on qualify-all's once-a-minute interval gate.
    # timeout terminates the attempt process group if the overall deadline arrives.
    status=0
    timeout --signal=TERM --kill-after=30s "${remaining}s" bash bench/qualify-all.sh > "$attempt/attempt.log" 2>&1 || status=$?
    qualified=()
    for mode in playground port physics; do
        if [ -f "$mode-pair.qualified" ]; then qualified+=(yes); else qualified+=(no); fi
        for file in "$mode-1.log" "$mode-2.log" "$mode-qualification.log" "$mode.done" "$mode-pair.qualified"; do
            if [ -f "$file" ]; then mv "$file" "$attempt/"; fi
        done
    done
    end=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$number" "$start" "$end" "$status" "${qualified[@]}" | tee -a "$results/outcomes.tsv"
    if [ "$status" -eq 0 ]; then
        test "${qualified[*]}" = 'yes yes yes'
        echo "Complete qualified attempt: $attempt" | tee "$results/result"
        exit 0
    fi
    if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
        echo '24-hour qualification deadline reached' | tee "$results/result"
        exit "$status"
    fi
done
