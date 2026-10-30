#!/usr/bin/env bash
# Wait at the unchanged interval gate, then attempt each pair once.
set -eu
export BENCH_ROOT_PID=$$
while ! bun -e 'import { hostLoad } from "./bench/load"; const load = hostLoad(); console.log(JSON.stringify(load)); process.exit(load.competingCpu > 100 ? 1 : 0);'; do
    sleep 60
done
for mode in playground port physics; do
    bash bench/qualify.sh "$mode" > "$mode-qualification.log" 2>&1
done
