#!/usr/bin/env bash
# Rest of run_revision.sh for the second character, after its key fit (started there) has
# finished: pose models and evaluation.  Started detached, so it survives the shell that
# launched it.  Argument: PID of the running fit_base_and_keys.py mannequin (0 = do not wait).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_mannequin_rest.log
PID=${1:-0}
echo "$(date +%T) waiting for PID $PID" > "$LOG"
while [ "$PID" != 0 ] && tasklist //FI "PID eq $PID" 2>/dev/null | grep -q "$PID"; do sleep 30; done
echo "$(date +%T) key fit finished" >> "$LOG"
tail -n 3 pose_eval/out/mannequin/fit_base_and_keys.log >> "$LOG"
if [ ! -f pose_eval/out/mannequin/morph_fit_locked.json ]; then
  echo "$(date +%T) ERROR: morph_fit_locked.json missing" >> "$LOG"; exit 1
fi
echo "$(date +%T) fit_models" >> "$LOG"
$PY -u pose_eval/fit_models.py mannequin 100 200 300 >> "$LOG" 2>&1
echo "$(date +%T) evaluate" >> "$LOG"
DPC_SKIP_MODELS=morph,jf_keys $PY -u pose_eval/evaluate.py mannequin 40000 bind random systematic extrapolation >> "$LOG" 2>&1
echo "$(date +%T) MANNEQUIN DONE" >> "$LOG"
