#!/usr/bin/env bash
# Four teaser renders of one fit and the composed figure.
#   bash scripts/render_teaser.sh <run> <suffix> <output name>
#   bash scripts/render_teaser.sh sq300 300 teaser
set -uo pipefail
cd "$(dirname "$0")/.."
RUN=$1; SUF=$2; OUT=$3
B="/c/Program Files/Blender Foundation/Blender 4.5/blender.exe"
M="C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF"
PY="$M/.venv/Scripts/python.exe"
S="$M/pose_eval/out/$RUN/model_njf_direct_s100.json"
C="C:/Users/dmertens/DPC-Paper/renders/colors_$RUN.json"
R="C:/Users/dmertens/DPC-Paper/renders"
COUNT=$(grep -o '"count": [0-9]*' "$S" | head -1 | grep -o '[0-9]*')
for job in "T-Pose.fbx|-1|full|20|tpose|" "T-Pose.fbx|-1|arm|10|arm|" "T-Pose.fbx|-1|hip|35|hip|" \
           "Fight Idle.fbx|24|full|-10|fight|--face-camera"; do
  IFS='|' read fbx k view az name extra <<< "$job"
  for try in 1 2 3; do
    "$B" --background --factory-startup --python scripts/blender_teaser.py -- --fbx "$M/meshes/$fbx" --set "$S" \
      --sample $k --view $view --azim $az --out "$R/$name$SUF.png" --samples 256 --res 1600 --segments 72 \
      --colors "$C" $extra > "renders/$name$SUF.log" 2>&1
    rc=$?; [ $rc -eq 0 ] && break
  done
  echo "$name$SUF exit $rc (try $try)"
done
"$PY" scripts/teaser_compose.py "$SUF" "$COUNT" fight "$OUT"
