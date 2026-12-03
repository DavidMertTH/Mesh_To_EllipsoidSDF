#!/usr/bin/env bash
# Second character (run_revision.sh, part "second character"), started detached and alone on the
# GPU.  Logs the GPU memory every minute to pose_eval/run_mannequin_vram.log, because the first
# run grew to 14.8 GB VRAM + 4.3 GB shared memory during the key fit and slowed down ~20x.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_mannequin.log
VRAM=pose_eval/run_mannequin_vram.log
echo "$(date +%T) start" > "$LOG"
: > "$VRAM"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) | $(tail -n 1 pose_eval/out/mannequin/fit_base_and_keys.log 2>/dev/null | cut -c1-90)" >> "$VRAM"; sleep 60; done ) &
MON=$!
DPC_GC_PER_KEY=1 DPC_MESH="Female Mannequin.fbx" DPC_LOCKED_ONLY=1 $PY -u pose_eval/fit_base_and_keys.py mannequin >> "$LOG" 2>&1
echo "$(date +%T) key fit exit $?" >> "$LOG"
if [ -f pose_eval/out/mannequin/morph_fit_locked.json ]; then
  $PY -u pose_eval/fit_models.py mannequin 100 200 300 >> "$LOG" 2>&1
  echo "$(date +%T) fit_models exit $?" >> "$LOG"
  DPC_SKIP_MODELS=morph,jf_keys $PY -u pose_eval/evaluate.py mannequin 40000 bind random systematic extrapolation >> "$LOG" 2>&1
  echo "$(date +%T) evaluate exit $?" >> "$LOG"
fi
kill $MON 2>/dev/null
echo "$(date +%T) MANNEQUIN DONE" >> "$LOG"
