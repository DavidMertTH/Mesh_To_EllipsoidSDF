#!/usr/bin/env bash
# Animated benchmark on SMPL-X bodies (bench_smplx.py), started detached and alone on the GPU.
# Order: warm-up (discarded), timed fits of the ApproxBench methods, timed DPC fits, evaluation.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_bench_smplx.log
echo "$(date +%T) start | GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" > "$LOG"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader >> "$LOG" 2>&1
for step in export warmup static dpc eval; do
  echo "$(date +%T) == $step" >> "$LOG"
  $PY -u pose_eval/bench_smplx.py $step >> "$LOG" 2>&1
  echo "$(date +%T) $step exit $?" >> "$LOG"
done
echo "$(date +%T) BENCH DONE" >> "$LOG"
