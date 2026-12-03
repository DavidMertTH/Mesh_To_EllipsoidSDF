#!/usr/bin/env bash
# After SuperFit (03.12.2026): review controls (N = 160, N = 128 without zones), query cost and
# collision benchmark including N = 200.  Strictly sequential, alone on the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_followup.log
echo "$(date +%T) waiting for SuperFit" > "$LOG"
until grep -q "SUPERFIT DONE" pose_eval/run_bench_superfit.log 2>/dev/null; do sleep 30; done
for cmd in "bench_smplx.py extra" "bench_query.py m_avg 100000" "bench_collision.py eval 10"; do
  echo "$(date +%T) == $cmd" >> "$LOG"
  $PY -u pose_eval/$cmd >> "$LOG" 2>&1
  echo "$(date +%T) exit $?" >> "$LOG"
done
echo "$(date +%T) FOLLOWUP DONE" >> "$LOG"
