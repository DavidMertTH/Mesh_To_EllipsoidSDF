#!/usr/bin/env bash
# Steps 2-5 of the pose-model evaluation on run $1 (default: final).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:-final}
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY -u pose_eval/fit_models.py "$RUN" 100 200 300
$PY -u pose_eval/evaluate.py "$RUN" 40000
$PY -u pose_eval/temporal.py "$RUN"
$PY -u pose_eval/report.py "$RUN" 40000 > /dev/null
echo "ALL DONE"
