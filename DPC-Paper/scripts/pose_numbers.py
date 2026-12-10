"""All pose-evaluation numbers of the paper, in mm for a character scaled to 1.80 m.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/pose_numbers.py [run]
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EVAL = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval/out")
RUN = sys.argv[1] if len(sys.argv) > 1 else "final"
HEIGHT_MM = 1800.0
SETS = ["bind", "random", "systematic", "extrapolation", "fight", "dance"]


def group(model):
    for g in ("jf_direct", "njf_direct"):
        if model.startswith(g + "_s"):
            return g
    return model


def load(run):
    rows = list(csv.DictReader(open(EVAL / run / "metrics_M40000.csv", newline="", encoding="utf-8")))
    return rows


def height_norm(run):
    sys.path.insert(0, str(EVAL.parent))
    from common import Setup  # noqa: F401
    return None


def main():
    rows = load(RUN)
    # body height in normalized units, from the rig (bind pose)
    meta = EVAL / RUN / "height.txt"
    h = float(meta.read_text()) if meta.exists() else 1.983643889427185
    mm = HEIGHT_MM / h
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))   # set -> group -> model -> pose -> row
    for r in rows:
        data[r["set"]][group(r["model"])][r["model"]][int(r["pose"])] = r
    out = {"mm_per_unit": mm}
    for metric in ("chamfer", "rms", "completeness", "accuracy", "hd95"):
        table = {}
        for s in SETS:
            for g, models in data.get(s, {}).items():
                per_seed = [np.mean([float(r[metric]) for r in poses.values()]) * mm for poses in models.values()]
                table[f"{s}|{g}"] = (float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                                     len(next(iter(models.values()))))
        out[metric] = table
    (Path(__file__).with_name(f"pose_numbers_{RUN}.json")).write_text(json.dumps(out, indent=1))
    groups = ["rigid", "morph_locked", "jf_keys_locked", "jf_direct", "njf_direct", "abl_sys63", "abl_rand63", "abl_nocentre"]
    for metric in ("chamfer", "hd95", "completeness", "accuracy"):
        print(f"\n{metric} [mm]")
        print("set".ljust(14) + "".join(g[:12].rjust(13) for g in groups))
        for s in SETS:
            line = s.ljust(14)
            for g in groups:
                v = out[metric].get(f"{s}|{g}")
                line += (f"{v[0]:7.2f}±{v[1]:.2f}" if v and v[1] else (f"{v[0]:12.2f}" if v else "-".rjust(12))).rjust(13)
            print(line)


if __name__ == "__main__":
    main()
