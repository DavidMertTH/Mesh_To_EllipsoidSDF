#!/usr/bin/env bash
# Experiments requested by the paper review (02.12.2026).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
echo "== JF ablations"; $PY -u pose_eval/jf_ablation.py final
echo "== evaluate ablations"; $PY -u pose_eval/evaluate.py final 40000
echo "== base-fit ablations"
for v in full2:'{}' sym:'{"advanced":{"outside_penalty_weight":3.0}}' nonormal:'{"advanced":{"normal_loss_weight":0.0}}' \
         nomaint:'{"shape":{"superfit":false}}' nozones:'{"advanced":{"detail_zones":false}}' nomotion:'{"shared":{"bone_aware":false}}'; do
  name=${v%%:*}; ov=${v#*:}
  DPC_BASE_ONLY=1 DPC_OVERRIDE="$ov" $PY -u pose_eval/fit_base_and_keys.py "abl_$name" 2>&1 | grep -E "base only|Error|Traceback"
done
$PY -u pose_eval/base_ablation_eval.py final abl_full2 abl_sym abl_nonormal abl_nomaint abl_nozones abl_nomotion
echo "== second character"
DPC_MESH="Female Mannequin.fbx" DPC_LOCKED_ONLY=1 $PY -u pose_eval/fit_base_and_keys.py mannequin 2>&1 | grep -E "^[0-9]{2}:.*(ready|keys|done|saved)|Error|Traceback"
$PY -u pose_eval/fit_models.py mannequin 100 200 300
DPC_SKIP_MODELS=morph,jf_keys $PY -u pose_eval/evaluate.py mannequin 40000 bind random systematic extrapolation
echo "REVISION DONE"
