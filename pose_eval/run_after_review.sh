#!/usr/bin/env bash
# GPU queue after the review experiments, strictly sequential (03.12.2026):
#   1. wait for run_review_exps.sh, 2. query-cost micro-benchmark, 3. base-fit ablation repeats
#   (three runs per configuration), 4. SuperFit benchmark (run_bench_superfit.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=pose_eval/run_after_review.log
echo "$(date +%T) waiting for review experiments" > "$LOG"
until grep -q "REVIEW EXPS DONE" pose_eval/run_review_exps.log 2>/dev/null; do sleep 20; done
echo "$(date +%T) == query cost" >> "$LOG"
$PY -u pose_eval/bench_query.py m_avg 100000 >> "$LOG" 2>&1
echo "$(date +%T) query exit $?" >> "$LOG"
echo "$(date +%T) == ablation repeats" >> "$LOG"
for v in full3:'{}' sym_r2:'{"advanced":{"outside_penalty_weight":3.0}}' sym_r3:'{"advanced":{"outside_penalty_weight":3.0}}' \
         nonormal_r2:'{"advanced":{"normal_loss_weight":0.0}}' nonormal_r3:'{"advanced":{"normal_loss_weight":0.0}}' \
         nomaint_r2:'{"shape":{"superfit":false}}' nomaint_r3:'{"shape":{"superfit":false}}' \
         nozones_r2:'{"advanced":{"detail_zones":false}}' nozones_r3:'{"advanced":{"detail_zones":false}}' \
         nomotion_r2:'{"shared":{"bone_aware":false}}' nomotion_r3:'{"shared":{"bone_aware":false}}'; do
  name=${v%%:*}; ov=${v#*:}
  if [ ! -f "pose_eval/out/abl_$name/base_primitive_set.json" ]; then
    DPC_BASE_ONLY=1 DPC_OVERRIDE="$ov" $PY -u pose_eval/fit_base_and_keys.py "abl_$name" 2>&1 | grep -E "base only|Error|Traceback" >> "$LOG"
  fi
done
RUNS="abl_full3 abl_sym_r2 abl_sym_r3 abl_nonormal_r2 abl_nonormal_r3 abl_nomaint_r2 abl_nomaint_r3 abl_nozones_r2 abl_nozones_r3 abl_nomotion_r2 abl_nomotion_r3"
$PY -u pose_eval/base_ablation_eval.py $RUNS >> "$LOG" 2>&1
$PY -u pose_eval/base_ablation_extra.py $RUNS >> "$LOG" 2>&1
echo "$(date +%T) ablation exit $?" >> "$LOG"
echo "$(date +%T) == SuperFit" >> "$LOG"
bash pose_eval/run_bench_superfit.sh
echo "$(date +%T) QUEUE DONE" >> "$LOG"
