"""SuperFit (Ganeshan et al., CVPR 2026) in the static and the animated benchmark.

    .venv/Scripts/python.exe pose_eval/bench_superfit.py animated   # 4 SMPL-X bodies x parsimony
    .venv/Scripts/python.exe pose_eval/bench_superfit.py static     # the 12 meshes of Table 2
    .venv/Scripts/python.exe pose_eval/bench_superfit.py eval       # SMPL-X bodies, bind + body poses

SuperFit chooses its primitive count itself (pruning: surface IoU - parsimony x N), so there is no
budget N.  Static: the paper's default parsimony 1e-3.  Animated: 1e-3 and 2.5e-4 (more
primitives).  The original code runs in its own environment through pose_eval/superfit_prims_run.py,
which wraps ApproxBench's bridge unchanged and additionally meshes every primitive closed.

Static metrics: ApproxBench's evaluation of the assembly mesh, as for every other method.
Fit time: SuperFit's own time from preprocessing to the final pruning (``superfit_time``; output
meshing and process start not counted).  Parameters: 14 floats per SuperFrustum (8 shape
parameters, 3 translation, 3 rotation), like 11 for a superquadric.

Animation: every primitive mesh is attached rigidly to the bone with most skin weight inside it,
as in bench_smplx.py.  Metric: as common.composition_metrics, with the outer surface of the union of
the closed primitive meshes (triangles whose outside lies inside another primitive are dropped).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from common import OUT_ROOT, ROOT, Setup, pose_target

import numpy as np  # noqa: E402

import bench_smplx as bs  # noqa: E402

OUT = OUT_ROOT / "bench_smplx" / "superfit"
STATIC_OUT = ROOT / "out" / "approx_bench_superfit"
STATIC_SUBSET = ["bunny", "tpose", "lion", "mug", "horse", "boot"]   # 6 of 12 meshes: 15-25 min per fit
PARSIMONY = [1e-3]                 # 2.5e-4 dropped: about 25 min per fit, see README
FLOATS_PER_PRIMITIVE = 14
RUNNER = Path(__file__).resolve().parent / "superfit_prims_run.py"


def run_superfit(inp, parsimony, seed=42):
    from approx_bench.core.mesh import TriMesh
    from approx_bench.methods._bridge import run_bridge
    from approx_bench.methods.base import ApproxResult, RunContext
    from approx_bench.methods.superfit import SuperFit, _venv_python
    import os
    import tempfile
    params = SuperFit.default_params()
    params.update(parsimony=float(parsimony), seed=int(seed), prim_mesh_resolution=256)
    fd, out_path = tempfile.mkstemp(prefix="superfit_result_", suffix=".npz")
    os.close(fd)
    t0 = time.perf_counter()
    result = run_bridge(RUNNER, {"vertices": inp.mesh.vertices.astype(np.float32), "faces": inp.mesh.faces},
                        {"params": params, "out_path": out_path}, RunContext(), lambda msg: None, "SuperFit",
                        python=str(_venv_python()))
    wall = time.perf_counter() - t0
    with np.load(out_path) as d:
        arrays = {k: d[k] for k in d.files}
    Path(out_path).unlink(missing_ok=True)
    n = int(result["n_primitives"])
    info = dict(result.get("info") or {})
    res = ApproxResult(mesh=TriMesh(arrays["vertices"], arrays["faces"]), fit_time=float(info["superfit_time"]),
                       info=info, primitive_count=n, param_count=n * FLOATS_PER_PRIMITIVE,
                       mesh_owner=arrays["owner"].astype(np.int64))
    return res, arrays, wall, params


def split_primitives(arrays):
    meshes, vo, fo = [], 0, 0
    for nv, nf in zip(arrays["prim_vcount"], arrays["prim_fcount"]):
        v = arrays["prim_vertices"][vo:vo + nv].astype(np.float64)
        f = arrays["prim_faces"][fo:fo + nf].astype(np.int64)
        if nv and nf:
            meshes.append((v, f))
        vo, fo = vo + nv, fo + nf
    return meshes


def static():
    from approx_bench.batch_static import MESHES, REPO
    from approx_bench.core.mesh import load_input_mesh
    from approx_bench.metrics.definitions import EvalSettings
    from approx_bench.metrics.evaluate import GroundTruth, evaluate
    (STATIC_OUT / "runs").mkdir(parents=True, exist_ok=True)
    results = STATIC_OUT / "results.jsonl"
    done = {json.loads(line)["mesh"] for line in results.read_text().splitlines()} if results.exists() else set()
    settings = EvalSettings()
    for mesh_key, (rel, _up, category) in MESHES.items():
        if mesh_key in done or mesh_key in bs.BODIES or mesh_key not in STATIC_SUBSET:
            continue
        inp = load_input_mesh(str(REPO / rel))
        gt = GroundTruth(inp, settings)
        try:
            res, arrays, wall, params = run_superfit(inp, PARSIMONY[0])
        except Exception as exc:                     # noqa: BLE001
            print(mesh_key, "FAILED", exc, flush=True)
            continue
        ev = evaluate(gt, res, settings)
        np.savez_compressed(STATIC_OUT / "runs" / f"{mesh_key}_superfit_s0.npz", **arrays)
        row = {"mesh": mesh_key, "category": category, "budget": res.primitive_count, "method": "superfit",
               "label": "SuperFit", "seed": 0, "diagonal": float(gt.diagonal), "wall_time": wall,
               "eval_time": ev.eval_time, **ev.scalars, "parsimony": PARSIMONY[0],
               "info": {k: v for k, v in res.info.items() if isinstance(v, (int, float, str, bool, type(None)))}}
        with results.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{mesh_key}: n={res.primitive_count} chamfer={100 * row['chamfer_l1'] / row['diagonal']:.3f}%diag "
              f"fit {res.fit_time:.0f} s", flush=True)


def animated():
    from approx_bench.core.mesh import load_input_mesh
    OUT.mkdir(parents=True, exist_ok=True)
    for body in bs.BODIES:
        for p in PARSIMONY:
            out = OUT / f"{body}_p{p:g}.npz"
            if out.exists():
                continue
            inp = load_input_mesh(str(bs.OUT / "meshes" / f"{body}.obj"))
            res, arrays, wall, params = run_superfit(inp, p)
            np.savez_compressed(out, **arrays, fit_time=res.fit_time, wall_time=wall, n_primitives=res.primitive_count)
            print(f"{body} parsimony {p:g}: {res.primitive_count} primitives, fit {res.fit_time:.0f} s "
                  f"(wall {wall:.0f} s)", flush=True)


# ── animation and metric for closed primitive meshes ─────────────────────────

def union_surface(meshes, eps):
    """Outer surface of a union of closed meshes: a triangle is hidden when a point just
    outside it (along the normal that points away from its own primitive) lies inside the soup."""
    from approx_bench.core.mesh import TriMesh
    from sdf_compute import SdfComputer
    verts, faces, owner, off = [], [], [], 0
    for k, (v, f) in enumerate(meshes):
        verts.append(v)
        faces.append(f + off)
        owner.append(np.full(len(f), k))
        off += len(v)
    V, F, O = np.concatenate(verts), np.concatenate(faces), np.concatenate(owner)
    centers = np.stack([v.mean(0) for v, _ in meshes])
    tri = V[F]
    cen = tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    n *= np.sign(np.sum(n * (cen - centers[O]), axis=1, keepdims=True) + 1e-20)
    sdf = SdfComputer(winding_sign=True)
    sdf.set_mesh(V.astype(np.float32), F.astype(np.int32))
    hidden = sdf.query_points((cen + eps * n).astype(np.float32)) < 0
    return TriMesh(V, F[~hidden]).compact()


def union_metrics(target, meshes, M, rng, eps):
    from approx_bench.core.meshquery import MeshQuery
    from approx_bench.core.sampling import sample_surface
    surf = union_surface(meshes, eps)
    d_m2c, _, _ = MeshQuery(surf, winding=False).closest(target.mesh_points)
    pts, _ = sample_surface(surf, M, rng)
    d_c2m, _, _ = target.query.closest(pts)
    d_m2c, d_c2m = d_m2c.astype(np.float64), d_c2m.astype(np.float64)
    return {"completeness": float(d_m2c.mean()), "accuracy": float(d_c2m.mean()),
            "chamfer": 0.5 * (float(d_m2c.mean()) + float(d_c2m.mean())),
            "rms": float(np.sqrt(0.5 * (np.mean(d_m2c ** 2) + np.mean(d_c2m ** 2)))),
            "hd95": float(max(np.percentile(d_m2c, 95), np.percentile(d_c2m, 95))),
            "c2m_p999": float(np.percentile(d_c2m, 99.9)), "c2m_max": float(d_c2m.max())}


def assign_mesh_bones(meshes, rig):
    from sdf_compute import SdfComputer
    v = np.asarray(rig.vertices, np.float32)
    joints, weights = np.asarray(rig.skin_joints), np.asarray(rig.skin_weights, np.float64)
    nb = len(rig.skeleton.bones)
    bones = []
    for pv, pf in meshes:
        sdf = SdfComputer(winding_sign=True)
        sdf.set_mesh(pv.astype(np.float32), pf.astype(np.int32))
        inside = np.flatnonzero(sdf.query_points(v) < 0)
        if len(inside) == 0:
            inside = np.argsort(np.linalg.norm(v - pv.mean(0), axis=1))[:30]
        acc = np.zeros(nb)
        np.add.at(acc, joints[inside].ravel(), weights[inside].ravel())
        bones.append(int(np.argmax(acc)))
    return bones


def pose_meshes(meshes, bones, skin):
    out = []
    for (v, f), b in zip(meshes, bones):
        M = np.asarray(skin[b], np.float64)
        out.append((v @ M[:3, :3].T + M[:3, 3], f))
    return out


def pose_meshes_blended(meshes, bones, w, skin):
    """Eq. 8 for a closed primitive mesh: its vertex centroid moves like a skinned vertex, the
    mesh rotates about it by the averaged bone rotation."""
    M, Ravg = bs.blended_motion(skin, bones, w)
    out = []
    for (v, f), Mi, Ri in zip(meshes, M, Ravg):
        c = v.mean(0)
        out.append(((v - c) @ Ri.T + (Mi[:3, :3] @ c + Mi[:3, 3]), f))
    return out


class _Centers:
    def __init__(self, meshes):
        self.centers = np.stack([v.mean(0) for v, _ in meshes])

    def __len__(self):
        return len(self.centers)


def evaluate(n_poses=30, M=20000):
    """Writes ``superfit`` (DPC's blended attachment) and ``superfit@dom`` (dominant bone) rows
    into bench_smplx's animated_v2 table."""
    from skeleton import Pose
    path = bs.OUT / f"animated_v2_M{M}.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])
    done = {(r["body"], r["method"], int(r["budget"])) for r in rows}
    keys = ("chamfer", "rms", "hd95", "completeness", "accuracy", "c2m_p999", "c2m_max")
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        for body in bs.BODIES:
            s = Setup((bs.OUT / "dpc" / f"{body}_N{bs.BUDGETS[0]}").relative_to(OUT_ROOT).as_posix())
            mm = 1800.0 / s.height
            poses = [Pose.t_pose()] + bs.body_poses(s.skeleton, n_poses)
            targets = [pose_target(s, p, M, np.random.default_rng(100 + k)) for k, p in enumerate(poses)]
            skin = [s.skeleton.compute_skin_matrices(p) for p in poses]
            for p in PARSIMONY:
                if not (OUT / f"{body}_p{p:g}.npz").exists():
                    continue
                with np.load(OUT / f"{body}_p{p:g}.npz") as d:
                    arrays = {k: d[k] for k in d.files}
                meshes = split_primitives(arrays)
                count = len(meshes)
                dom = assign_mesh_bones(meshes, s.rig)
                bb, bw = bs.attach_blended(_Centers(meshes), s.rig)
                variants = {"superfit": lambda k: pose_meshes_blended(meshes, bb, bw, skin[k]),
                            "superfit@dom": lambda k: pose_meshes(meshes, dom, skin[k])}
                t0 = time.perf_counter()
                for method, fn in variants.items():
                    if (body, method, count) in done:
                        continue
                    for k, target in enumerate(targets):
                        m = union_metrics(target, fn(k), M, np.random.default_rng(7 + k), eps=0.5 * s.h)
                        writer.writerow({"body": body, "method": method, "budget": count, "primitives": count,
                                         "pose": k - 1, "buried": target.buried_share,
                                         **{key: m[key] * mm for key in keys}})
                fh.flush()
                print(f"{body} superfit p={p:g} ({count} primitives): {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    {"static": static, "animated": animated, "eval": evaluate}[sys.argv[1]]()
