"""Controlled SMPL-X body set for the static benchmark.

usage: python -m approx_bench.smplx_set [--full] [--out out/smplx_set]

Every mesh comes from the same parametric body model, so an error can be
traced to one factor:

* gender: ``neutral`` (reference), ``male``, ``female``
* shape:  betas[0], betas[1] in {-2, 0, +2} (reference 0, 0), rest 0
* pose:   ``a_pose`` (reference), ``t_pose``, ``arms_down``, ``arms_forward``,
          ``walk``, ``sit``; built from a few joint rotations, no self-contact
* hands:  ``relaxed`` (reference: the model's mean hand pose), ``flat``,
          ``fist`` (2.2 x the mean pose, fingers curled)

By default one factor is varied at a time around the reference (18 meshes);
``--full`` writes the full grid (486 meshes).

Poses, hands and mesh cleanup come from ``smplx_body`` (repository root),
shared with EllipSDF's SMPL-X tab.  Needs the SMPL-X model (smpl-x.is.tue.mpg.de: registration, non-commercial
research licence; the meshes must not be redistributed, the parameters may)
in ``third_party/smplx/models/smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz`` and the
PyPI package ``smplx``.  Expression, jaw and eyes stay at zero.

Output: ``meshes/<gender>_<shape>_<pose>_<hands>.obj`` (metres, Y up, facing
+Z) and ``manifest.jsonl`` with the parameters, the body height and mesh
checks.  Components other than the largest (the two eyeballs, separate
shells in SMPL-X) are removed because they are closed surfaces inside the
head; the one open boundary of the body, the mouth, is closed with a fan, so
every mesh is watertight.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys

from .paths import REPO_DIR

if str(REPO_DIR) not in sys.path:          # smplx_body lives at the repository root
    sys.path.insert(0, str(REPO_DIR))
import smplx_body  # noqa: E402
from smplx_body import GENDERS, HANDS, POSES  # noqa: E402

BETA_STEPS = [-2.0, 0.0, 2.0]
REFERENCE = ("neutral", (0.0, 0.0), "a_pose", "relaxed")


def shape_name(b: tuple[float, float]) -> str:
    return "b" + "_".join(f"{v:+.0f}" for v in b)


def combinations(full: bool):
    shapes = list(itertools.product(BETA_STEPS, BETA_STEPS))
    if full:
        yield from itertools.product(GENDERS, shapes, POSES, HANDS)
        return
    g0, s0, p0, h0 = REFERENCE
    seen = set()
    for combo in ([(g, s0, p0, h0) for g in GENDERS] + [(g0, s, p0, h0) for s in shapes]
                  + [(g0, s0, p, h0) for p in POSES] + [(g0, s0, p0, h) for h in HANDS]):
        if combo not in seen:
            seen.add(combo)
            yield combo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out/smplx_set")
    ap.add_argument("--full", action="store_true", help="full grid instead of one factor at a time")
    ap.add_argument("--keep-all-components", action="store_true")
    args = ap.parse_args(argv)
    import trimesh

    combos = list(combinations(args.full))
    for g in sorted({c[0] for c in combos}):
        if not smplx_body.model_available(gender=g):
            raise SystemExit(f"SMPL-X model not found: {smplx_body.DEFAULT_MODEL_DIR}/smplx/SMPLX_{g.upper()}.npz")
    out = REPO_DIR / args.out
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for gender, betas01, pose, hands in combos:
            name = f"{gender}_{shape_name(betas01)}_{pose}_{hands}"
            _, hand_mean = smplx_body._load_model(str(smplx_body.DEFAULT_MODEL_DIR), gender)
            v, f, _ = smplx_body.evaluate(gender, betas01, smplx_body.full_pose(pose, hands, hand_mean))
            n_components, n_holes = None, 0
            if not args.keep_all_components:
                v, f, _, n_components = smplx_body.largest_component(v, f)
                v, f, loops = smplx_body.close_holes(v, f)
                n_holes = len(loops)
            tm = trimesh.Trimesh(v, f, process=False)
            path = out / "meshes" / f"{name}.obj"
            tm.export(path)
            row = {"name": name, "path": str(path.relative_to(REPO_DIR)).replace("\\", "/"),
                   "gender": gender, "betas": list(betas01), "pose": pose, "hands": hands,
                   "reference": (gender, betas01, pose, hands) == REFERENCE,
                   "height_m": float(v[:, 1].max() - v[:, 1].min()),
                   "vertices": len(v), "faces": len(f), "components_before": n_components,
                   "holes_closed": n_holes, "watertight": bool(tm.is_watertight),
                   "volume_m3": float(abs(tm.volume))}
            manifest.write(json.dumps(row) + "\n")
            print(f"{name}: {len(f)} faces, height {row['height_m']:.3f} m, components "
                  f"{n_components}, holes closed {n_holes}, watertight {row['watertight']}", flush=True)
    print(f"{len(combos)} meshes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
