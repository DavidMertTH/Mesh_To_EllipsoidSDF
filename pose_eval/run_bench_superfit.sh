#!/usr/bin/env bash
# SuperFit in the animated and the static benchmark (bench_superfit.py), detached, alone on the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_bench_superfit.log
echo "$(date +%T) start | GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" > "$LOG"
# budget 200 for all methods first (timed, alone on the GPU), then SuperFit
for step in static dpc eval2; do
  echo "$(date +%T) == N=200 $step" >> "$LOG"
  $PY -u pose_eval/bench_smplx.py $step >> "$LOG" 2>&1
  echo "$(date +%T) N=200 $step exit $?" >> "$LOG"
done
for step in animated eval static; do
  echo "$(date +%T) == superfit $step" >> "$LOG"
  $PY -u pose_eval/bench_superfit.py $step >> "$LOG" 2>&1
  echo "$(date +%T) $step exit $?" >> "$LOG"
done
echo "$(date +%T) SUPERFIT DONE" >> "$LOG"
