#!/usr/bin/env bash
# Port training run from a source tree: port.sh <name> <srcdir> <cli args...>
set -u
export PATH="$HOME/.bun/bin:$HOME/.local/node/bin:$PATH"
name=$1; src=$2; shift 2
out=~/stage11/runs/$name; rm -rf $out; mkdir -p $out
cd $src
printf '%s\n' "$src $*" > $out/args.txt
date -u +%FT%T > $out/started.txt
TIMEFORMAT=$'real %3R'
{ time timeout -s INT -k 10 2400s bun run cli train humanoid "$@" --out $out/run; } > $out/run.log 2>&1
echo $? > $out/exit-code.txt
date -u +%FT%T > $out/finished.txt
