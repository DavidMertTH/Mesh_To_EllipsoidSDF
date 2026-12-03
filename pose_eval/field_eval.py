"""Re-evaluation of all benchmarks with the field metric (field_metric.py) instead of Chamfer.

    .venv/Scripts/python.exe pose_eval/field_eval.py smplx      # SMPL-X bodies, all methods
    .venv/Scripts/python.exe pose_eval/field_eval.py mixamo     # Mixamo character, all pose models
    .venv/Scripts/python.exe pose_eval/field_eval.py ablation   # base-fit ablation runs
    .venv/Scripts/python.exe pose_eval/field_eval.py static     # 12 static benchmark meshes

Same poses, models and attachments as before (evaluate.py, bench_smplx.evaluate2,
base_ablation_eval.py, the ApproxBench runs); only the metric changes.  Query points: 8 000 per
pose (static: 20 000 per mesh).  Results are appended to CSV files (resumable).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from common import OUT_ROOT, ROOT, Setup, random_test_poses

import numpy as np  # noqa: E402

from field_metric import PrimitiveField, field_metrics, field_target, static_target  # noqa: E402

KEYS = ("mae", "rms", "ne", "e95", "sign", "ne30")
S_POSE = 8000


class Writer:
    def __init__(self, path):
        self.path = Path(path)
        self.done = set()
        self.stream = self.writer = None
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as fh:
                self.done = {self.key(r) for r in csv.DictReader(fh)}

    @staticmethod
    def key(r):
        return tuple(str(r[k]) for k in ("set", "model", "budget", "seed") if k in r)

    def write(self, row):
        if self.writer is None:
            new = not self.path.exists()
            self.stream = open(self.path, "a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            if new:
                self.writer.writeheader()
        self.writer.writerow(row)

    def flush(self):
        if self.stream:
            self.stream.flush()


def smplx():
    import bench_smplx as bs
    import bench_superfit as bsf
    from approx_bench.core.primitives import PrimitiveSet
    from field_metric import MeshUnionField
    from primitive_set_io import load_primitive_set
    from skeleton import Pose
    w = Writer(bs.OUT / "animated_field.csv")
    static_rows = [json.loads(line) for line in (bs.OUT / "static" / "results.jsonl").read_text().splitlines()]
    for body in bs.BODIES:
        s = Setup((bs.OUT / "dpc" / f"{body}_N{bs.BUDGETS[0]}").relative_to(OUT_ROOT).as_posix())
        poses = [Pose.t_pose()] + bs.body_poses(s.skeleton, 30)
        targets = [field_target(s, p, S_POSE, np.random.default_rng(300 + k)) for k, p in enumerate(poses)]
        skin = [s.skeleton.compute_skin_matrices(p) for p in poses]
        models = []
        dpc_runs = [(bs.OUT / "dpc", n, "") for n in bs.BUDGETS + [160]] + [(bs.OUT / "dpc_nozones", 128, "_nozones")]
        for root, n, tag in dpc_runs:
            run = root / f"{body}_N{n}"
            if not (run / "model_njf_direct_s100.json").exists():
                continue
            d = Setup(run.relative_to(OUT_ROOT).as_posix())
            curves = load_primitive_set(d.rig, d.dir / "model_njf_direct_s100.json").curves
            models.append((f"dpc_mlp{tag}", n, d.base.num_ellipsoids,
                           lambda k, d=d, c=curves: PrimitiveField(d.world_primitives(c.evaluate(poses[k]), poses[k]))))
            models.append((f"dpc_rigid{tag}", n, d.base.num_ellipsoids,
                           lambda k, d=d: PrimitiveField(d.world_primitives(d.base, poses[k]))))
        for row in static_rows:
            if row["mesh"] != body:
                continue
            run = bs.OUT / "static" / "runs" / f"{body}_{row['budget']}_{row['method']}_s0.json"
            prims = PrimitiveSet.from_dict(json.loads(run.read_text(encoding="utf-8"))["result"]["primitives"])
            bb, bw = bs.attach_blended(prims, s.rig)
            models.append((row["method"], row["budget"], len(prims),
                           lambda k, p=prims, b=bb, ww=bw: PrimitiveField(bs.pose_blended(p, b, ww, skin[k]))))
            dom = bs.assign_bones(prims, s.rig)
            models.append((row["method"] + "@dom", row["budget"], len(prims),
                           lambda k, p=prims, b=dom: PrimitiveField(bs.pose_rigid(p, b, skin[k]))))
        for p in bsf.PARSIMONY:
            f = bsf.OUT / f"{body}_p{p:g}.npz"
            if not f.exists():
                continue
            with np.load(f) as z:
                meshes = bsf.split_primitives({k: z[k] for k in z.files})
            count = len(meshes)
            dom = bsf.assign_mesh_bones(meshes, s.rig)
            bb, bw = bs.attach_blended(bsf._Centers(meshes), s.rig)
            models.append(("superfit", count, count, lambda k, m=meshes, b=bb, ww=bw:
                           MeshUnionField(bsf.pose_meshes_blended(m, b, ww, skin[k]), 0.5 * s.h)))
            models.append(("superfit@dom", count, count, lambda k, m=meshes, b=dom:
                           MeshUnionField(bsf.pose_meshes(m, b, skin[k]), 0.5 * s.h)))
        for method, budget, count, fn in models:
            if (body, method, str(budget)) in {(k[0], k[1], k[2]) for k in w.done if len(k) == 3}:
                continue
            t0 = time.perf_counter()
            for k, target in enumerate(targets):
                m = field_metrics(target, fn(k))
                w.write({"set": body, "model": method, "budget": budget, "primitives": count, "pose": k - 1,
                         **{x: m[x] for x in KEYS}})
            w.flush()
            print(f"{body} {method} N={budget}: {time.perf_counter() - t0:.0f} s", flush=True)


def mixamo(run="final"):
    from evaluate import SETS, load_models, test_sets
    s = Setup(run)
    models = load_models(s)
    sets = test_sets(s, SETS)
    w = Writer(OUT_ROOT / run / "field_metrics.csv")
    done_pairs = {(k[0], k[1]) for k in w.done}
    nr = int(s.face_region.max()) + 1
    for set_name, poses in sets.items():
        todo = [m for m in models if (set_name, m) not in done_pairs]
        if not todo:
            continue
        t0 = time.perf_counter()
        for idx, pose in enumerate(poses):
            target = field_target(s, pose, S_POSE, np.random.default_rng(5000 + 97 * idx + len(set_name)))
            for name in todo:
                m = field_metrics(target, PrimitiveField(s.world_primitives(models[name].evaluate(pose), pose)))
                w.write({"set": set_name, "model": name, "pose": idx, **{x: m[x] for x in KEYS},
                         **{f"r{r}_{a}": m.get(f"r{r}_{a}", 0) for r in range(nr) for a in ("sum", "n")}})
            w.flush()
        print(f"{set_name}: {len(poses)} poses x {len(todo)} models, {time.perf_counter() - t0:.0f} s", flush=True)


def ablation():
    runs = ["final", "abl_full2", "abl_full3"] + [f"abl_{v}{r}" for v in ("sym", "nonormal", "nomaint", "nozones",
                                                                         "nomotion") for r in ("", "_r2", "_r3")]
    path = OUT_ROOT / "base_ablation_field.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    for run in runs:
        if run in result or not (OUT_ROOT / run).exists():
            continue
        s = Setup(run)
        row = {"primitives": int(s.base.num_ellipsoids)}
        for label, poses in (("bind", [s.base_pose]), ("random", random_test_poses(s.skeleton, 50, seed=9501))):
            vals = []
            for k, pose in enumerate(poses):
                target = field_target(s, pose, S_POSE, np.random.default_rng(700 + k))
                m = field_metrics(target, PrimitiveField(s.world_primitives(s.base, pose)))
                hand = 4
                m["hand_mae"] = m.get(f"r{hand}_sum", 0) / max(m.get(f"r{hand}_n", 1), 1)
                vals.append(m)
            row[label] = {x: float(np.mean([v[x] for v in vals])) for x in KEYS + ("hand_mae",)}
        result[run] = row
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(run, json.dumps(row), flush=True)


def static():
    from approx_bench.batch_static import MESHES
    from approx_bench.core.mesh import load_input_mesh
    from approx_bench.core.primitives import PrimitiveSet
    from direct_morph_fit import outward_face_signs
    from sdf_compute import SdfComputer
    new, base = ROOT / "out" / "approx_bench_ellipsdf_vs_mp", ROOT / "out" / "approx_static_benchmark"
    sources = [(new, ("ellipsdf_sq", "marching_primitives", "marching_primitives_g256")),
               (base, ("light_sq", "light_sq_g256", "morphit", "primitive_anything"))]
    w = Writer(ROOT / "out" / "static_field.csv")
    import bench_smplx as bs
    for mesh_key, (rel, _up, _cat) in MESHES.items():
        if mesh_key in bs.BODIES:
            continue
        inp = load_input_mesh(str(ROOT / rel))
        v, f = np.asarray(inp.mesh.vertices, np.float64), np.asarray(inp.mesh.faces, np.int64)
        sdf = SdfComputer(winding_sign=True)
        sdf.set_mesh(v.astype(np.float32), f.astype(np.int32))
        sign, _ = outward_face_signs(sdf, v, f)
        target = static_target(v, f, sdf, sign, 20000, np.random.default_rng(11))
        t0 = time.perf_counter()
        for folder, methods in sources:
            for path in sorted((folder / "runs").glob(f"{mesh_key}_*_s*.json")):
                parts = path.stem[len(mesh_key) + 1:].split("_")      # mesh keys may contain "_"
                if not parts[0].isdigit():
                    continue
                budget, seed = parts[0], parts[-1][1:]
                method = "_".join(parts[1:-1])
                if method not in methods or (mesh_key, method, budget, seed) in {
                        (k[0], k[1], k[2], k[3]) for k in w.done if len(k) == 4}:
                    continue
                prims = PrimitiveSet.from_dict(json.loads(path.read_text(encoding="utf-8"))["result"]["primitives"])
                m = field_metrics(target, PrimitiveField(prims))
                w.write({"set": mesh_key, "model": method, "budget": budget, "seed": seed,
                         "primitives": len(prims), **{x: m[x] for x in KEYS}})
        sf = ROOT / "out" / "approx_bench_superfit" / "runs" / f"{mesh_key}_superfit_s0.npz"
        if sf.exists() and (mesh_key, "superfit") not in {(k[0], k[1]) for k in w.done}:
            import bench_superfit as bsf
            from field_metric import MeshUnionField
            with np.load(sf) as z:
                meshes = bsf.split_primitives({k: z[k] for k in z.files})
            m = field_metrics(target, MeshUnionField(meshes, 1e-3))
            w.write({"set": mesh_key, "model": "superfit", "budget": len(meshes), "seed": 0,
                     "primitives": len(meshes), **{x: m[x] for x in KEYS}})
        w.flush()
        print(mesh_key, f"{time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    {"smplx": smplx, "mixamo": mixamo, "ablation": ablation, "static": static}[sys.argv[1]]()
