#!/usr/bin/env bash
# Playground HumanoidWalk via bench/train_playground.py; extra args passed through.
set -u
export PATH="$HOME/.bun/bin:$HOME/.local/node/bin:$PATH"
name=$1; shift
out=~/stage11/runs/$name; rm -rf $out; mkdir -p $out
cd ~/kex/reference/mujoco-playground
printf '%s\n' "$*" > $out/args.txt
date -u +%FT%T > $out/started.txt
TIMEFORMAT=$'real %3R'
{ time PYTHONPATH="$HOME/kex/scratch/rl-cartpole-learner/.venv/lib/python3.13/site-packages" timeout -s INT -k 10 2400s .venv/bin/python ${PRE:-} ~/stage11/src-b22a636/bench/diag_train_playground.py --env_name HumanoidWalk --impl warp --logdir $out/checkpoints "$@"; } > $out/run.log 2>&1
echo $? > $out/exit-code.txt
date -u +%FT%T > $out/finished.txt
