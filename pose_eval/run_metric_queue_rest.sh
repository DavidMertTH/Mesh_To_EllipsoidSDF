#!/usr/bin/env bash
# Rest of run_metric_queue.sh (paused 03.12.2026 15:05 for the base-fit speed-up work); sequential, alone on the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_metric_queue.log
echo "$(date +%T) resume | GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" >> "$LOG"
for cmd in "bench_superfit.py static" \
           "bench_smplx.py extra" "bench_query.py m_avg 100000" "bench_collision.py eval 10" \
           "field_eval.py smplx" "field_eval.py static"; do
  echo "$(date +%T) == $cmd" >> "$LOG"
  $PY -u pose_eval/$cmd >> "$LOG" 2>&1
  echo "$(date +%T) exit $? ($cmd)" >> "$LOG"
done
echo "$(date +%T) QUEUE DONE" >> "$LOG"
