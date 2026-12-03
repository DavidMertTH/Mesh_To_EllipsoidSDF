#!/usr/bin/env bash
# Experiments requested by the reviews (03.12.2026): body-joint MLPs, fair attachment, protrusion tails.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_review_exps.log
echo "$(date +%T) start" > "$LOG"
for step in body_mlps eval2; do
  echo "$(date +%T) == $step" >> "$LOG"
  $PY -u pose_eval/bench_smplx.py $step >> "$LOG" 2>&1
  echo "$(date +%T) $step exit $?" >> "$LOG"
done
echo "$(date +%T) REVIEW EXPS DONE" >> "$LOG"
