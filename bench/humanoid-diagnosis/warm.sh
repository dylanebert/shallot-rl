#!/usr/bin/env bash
set -u
export PATH="$HOME/.bun/bin:$HOME/.local/node/bin:$PATH"
name=$1; shift
out=~/stage11/runs/$name; rm -rf $out; mkdir -p $out
cd ~/stage11/src-b22a636
printf '%s\n' "$*" > $out/args.txt
date -u +%FT%T > $out/started.txt
TIMEFORMAT=$'real %3R'
{ time timeout -s INT -k 10 2400s bun --preload ./bench/preload.ts scratch/warm.ts "$@" $out/run; } > $out/run.log 2>&1
echo $? > $out/exit-code.txt
date -u +%FT%T > $out/finished.txt
