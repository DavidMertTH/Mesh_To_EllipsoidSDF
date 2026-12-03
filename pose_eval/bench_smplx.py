"""Animated benchmark on SMPL-X bodies: every method fitted in the bind pose, then animated.

    .venv/Scripts/python.exe pose_eval/bench_smplx.py export          # bodies -> OBJ (bind mesh)
    .venv/Scripts/python.exe pose_eval/bench_smplx.py warmup          # one discarded run per method
    .venv/Scripts/python.exe pose_eval/bench_smplx.py static          # ApproxBench methods, timed
    .venv/Scripts/python.exe pose_eval/bench_smplx.py dpc             # DPC: bone-aware base + MLP, timed
    .venv/Scripts/python.exe pose_eval/bench_smplx.py eval [poses]    # bind pose + random poses

Bodies come from EllipSDF's SMPL-X interface (smplx_body.build_rig), in the rig's normalized
frame (longest side 2), which is also ApproxBench's input frame, so every method's primitives
live in the rig frame without conversion.

Animation.  DPC: its own pose models (rigid = primitives follow their bones; MLP = neural joint
functions fitted directly, fit_njf_only.py).  Other methods have no skeleton: every primitive is
attached rigidly to the bone that carries most skin weight inside it (nearest 30 vertices if it
contains none), the usual way to animate collision proxies.  The ApproxBench run of DPC
(``ellipsdf_sq``: no bone-aware fitting, no symmetry, no detail zones) is animated the same way.

Timing: every fit runs alone on the GPU, one after the other; warm-up runs first, so kernel
compilation and model loading are not counted.  ApproxBench: wall time of ``method.run`` (it
includes each method's own SDF or grid).  DPC: bind-pose SDF + base fit (+ MLP fit).

Metrics as in evaluate.py (visible skin vs. outer union surface), in mm for a body of height 1.80 m.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import OUT_ROOT, ROOT, Setup, composition_metrics, load_rig, pose_target, random_test_poses

import numpy as np  # noqa: E402

BODIES = {"f_slim": "smplx:female:1.5,-1.0", "f_round": "smplx:female:-1.5,1.5",
          "m_avg": "smplx:male:0,0", "m_heavy": "smplx:male:0,2.5"}
BUDGETS = [16, 32, 64, 128, 200]
METHODS = ["ellipsdf_sq", "marching_primitives", "marching_primitives_g256", "light_sq", "light_sq_g256",
           "morphit", "primitive_anything"]
OUT = OUT_ROOT / "bench_smplx"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def mesh_rel(body):
    return (OUT / "meshes" / f"{body}.obj").relative_to(ROOT).as_posix()


def export():
    (OUT / "meshes").mkdir(parents=True, exist_ok=True)
    for body, spec in BODIES.items():
        rig = load_rig(spec)
        v, f = np.asarray(rig.vertices, np.float64), np.asarray(rig.faces, np.int64)
        with open(OUT / "meshes" / f"{body}.obj", "w", encoding="utf-8") as fh:
            fh.write(f"# {spec}, EllipSDF rig frame (longest side 2, Y up)\n")
            fh.writelines(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in v)
            fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
        print(body, spec, len(v), "vertices", f"height {np.ptp(v[:, 1]):.4f}")


def register():
    from approx_bench import batch_static
    for body in BODIES:
        batch_static.MESHES[body] = (mesh_rel(body), "y", "character")
    return batch_static


def warmup():
    bs = register()
    bs.main(["--out", str(OUT / "warmup"), "--meshes", "m_avg", "--budgets", "8", "--methods", *METHODS])
    first = list(BODIES)[2]
    run_dpc(first, 8, OUT / "warmup_dpc")


def static():
    bs = register()
    bs.main(["--out", str(OUT / "static"), "--meshes", *BODIES, "--budgets", *map(str, BUDGETS),
             "--methods", *METHODS, "--seeds", "0"])


def run_dpc(body, n, root, extra=None):
    run = (root / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix()
    if (OUT_ROOT / run / f"njf_timing_s100.json").exists():
        return
    override = {"shared": {"num_ellipsoids": n, "max_ellipsoids": n}, **(extra or {})}
    env = dict(os.environ, DPC_BASE_ONLY="1", DPC_MESH=BODIES[body], PYTHONIOENCODING="utf-8",
               DPC_OVERRIDE=json.dumps(override))
    (OUT_ROOT / run).mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / run / "stdout.log", "w", encoding="utf-8") as log:
        subprocess.run([PY, "-u", str(ROOT / "pose_eval" / "fit_base_and_keys.py"), run], env=env, cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([PY, "-u", str(ROOT / "pose_eval" / "fit_njf_only.py"), run, "100"],
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"), cwd=ROOT / "pose_eval",
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    t = json.loads((OUT_ROOT / run / "fit_timing.json").read_text())
    j = json.loads((OUT_ROOT / run / "njf_timing_s100.json").read_text())
    print(f"{body} N={n}: {t['primitives']} prims, sdf {t['sdf_seconds']:.1f} s, base {t['base_seconds']:.1f} s, "
          f"MLP {j['njf_seconds']:.1f} s", flush=True)


def dpc():
    for body in BODIES:
        for n in BUDGETS:
            run_dpc(body, n, OUT / "dpc")


# ── animation of the static methods ──────────────────────────────────────────

DETAIL_BONES = r"Hand(Index|Middle|Ring|Pinky|Thumb)|Jaw|Eye"


def body_poses(skeleton, count, seed=9001):
    """Random test poses (same sampler and seed as evaluate.py) with fingers, jaw and eyes in the
    bind pose: at 16-128 primitives no method represents single fingers, so random finger curls
    would only add the same noise to every method."""
    import re
    from skeleton import Pose
    detail = {i for i, b in enumerate(skeleton.bones) if re.search(DETAIL_BONES, b.name)}
    return [Pose(name=p.name, bone_locals={i: m for i, m in p.bone_locals.items() if i not in detail})
            for p in random_test_poses(skeleton, count=count, seed=seed)]

def assign_bones(prims, rig):
    """Dominant skinning bone inside each primitive (nearest 30 vertices if none inside)."""
    from approx_bench.core.primitives import union_log_g
    v = np.asarray(rig.vertices, np.float32)
    joints, weights = np.asarray(rig.skin_joints), np.asarray(rig.skin_weights, np.float64)
    nb = len(rig.skeleton.bones)
    bones = np.zeros(len(prims), np.int64)
    for i in range(len(prims)):
        mask = np.zeros(len(prims), bool)
        mask[i] = True
        inside = np.flatnonzero(union_log_g(prims.subset(mask), v) < 0.0)
        if len(inside) == 0:
            inside = np.argsort(np.linalg.norm(v - prims.centers[i], axis=1))[:30]
        acc = np.zeros(nb)
        np.add.at(acc, joints[inside].ravel(), weights[inside].ravel())
        bones[i] = int(np.argmax(acc))
    return bones


def attach_blended(prims, rig, k=20, n_bones=4):
    """DPC's own attachment (Sec. 4.6): bones scored by the skin weights of the k mesh vertices
    closest to the primitive center, weighted by inverse distance; the best n_bones are kept
    with normalized weights."""
    v = np.asarray(rig.vertices, np.float64)
    joints, weights = np.asarray(rig.skin_joints), np.asarray(rig.skin_weights, np.float64)
    nb = len(rig.skeleton.bones)
    bones = np.zeros((len(prims), n_bones), np.int64)
    w = np.zeros((len(prims), n_bones))
    for i, c in enumerate(np.asarray(prims.centers, np.float64)):
        d = np.linalg.norm(v - c, axis=1)
        near = np.argsort(d)[:k]
        acc = np.zeros(nb)
        np.add.at(acc, joints[near].ravel(), (weights[near] / (d[near, None] + 1e-6)).ravel())
        top = np.argsort(-acc)[:n_bones]
        bones[i], w[i] = top, acc[top] / max(acc[top].sum(), 1e-12)
    return bones, w


def blended_motion(skin_mats, bones, w):
    """Per primitive: blended skinning matrix for the center (like a skinned vertex) and the
    normalized, sign-aligned weighted average of the bone rotations (Eq. 8)."""
    from approx_bench.core.primitives import matrix_to_quat, quat_to_matrix
    S = np.asarray(skin_mats, np.float64)[bones]                          # (n, k, 4, 4)
    M = np.einsum("nk,nkij->nij", w, S)
    q = matrix_to_quat(S[:, :, :3, :3].reshape(-1, 3, 3)).reshape(len(bones), -1, 4)
    q *= np.sign(np.sum(q * q[:, :1], axis=-1, keepdims=True) + 1e-12)
    qa = np.einsum("nk,nkj->nj", w, q)
    qa /= np.linalg.norm(qa, axis=1, keepdims=True)
    return M, quat_to_matrix(qa)


def pose_blended(prims, bones, w, skin_mats):
    from approx_bench.core.primitives import PrimitiveSet, matrix_to_quat
    M, Ravg = blended_motion(skin_mats, bones, w)
    c = np.einsum("nij,nj->ni", M[:, :3, :3], prims.centers.astype(np.float64)) + M[:, :3, 3]
    R = np.einsum("nij,njk->nik", Ravg, prims.rotation_matrices().astype(np.float64))
    return PrimitiveSet(prims.kind, c, prims.radii.copy(), matrix_to_quat(R), prims.eps.copy(), prims.types.copy())


def pose_rigid(prims, bones, skin_mats):
    """Move every primitive with the skinning matrix of its bone."""
    from approx_bench.core.primitives import PrimitiveSet, matrix_to_quat
    M = np.asarray(skin_mats, np.float64)[bones]                   # (n, 4, 4)
    c = np.einsum("nij,nj->ni", M[:, :3, :3], prims.centers.astype(np.float64)) + M[:, :3, 3]
    R = np.einsum("nij,njk->nik", M[:, :3, :3], prims.rotation_matrices().astype(np.float64))
    q = matrix_to_quat(R)
    return PrimitiveSet(prims.kind, c, prims.radii.copy(), q, prims.eps.copy(), prims.types.copy())


def evaluate(n_poses=30, M=20000):
    from approx_bench.core.primitives import PrimitiveSet
    from primitive_set_io import load_primitive_set
    from skeleton import Pose
    path = OUT / f"animated_M{M}.csv"
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            done = {(r["body"], r["method"], int(r["budget"])) for r in csv.DictReader(fh)}
    static_rows = [json.loads(line) for line in (OUT / "static" / "results.jsonl").read_text().splitlines()]
    stream, writer = None, None
    for body in BODIES:
        s = Setup((OUT / "dpc" / f"{body}_N{BUDGETS[0]}").relative_to(OUT_ROOT).as_posix())
        mm = 1800.0 / s.height
        poses = [Pose.t_pose()] + body_poses(s.skeleton, n_poses)
        targets = [pose_target(s, p, M, np.random.default_rng(100 + k)) for k, p in enumerate(poses)]
        skin = [s.skeleton.compute_skin_matrices(p) for p in poses]
        models = []                                      # (method, budget, n, fn(k) -> PrimitiveSet)
        for n in BUDGETS:
            d = Setup((OUT / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
            curves = load_primitive_set(d.rig, d.dir / "model_njf_direct_s100.json").curves
            models.append(("dpc_mlp", n, d.base.num_ellipsoids,
                           lambda k, d=d, c=curves: d.world_primitives(c.evaluate(poses[k]), poses[k])))
            models.append(("dpc_rigid", n, d.base.num_ellipsoids,
                           lambda k, d=d: d.world_primitives(d.base, poses[k])))
        for row in static_rows:
            if row["mesh"] != body:
                continue
            run = OUT / "static" / "runs" / f"{body}_{row['budget']}_{row['method']}_s0.json"
            prims = PrimitiveSet.from_dict(json.loads(run.read_text(encoding="utf-8"))["result"]["primitives"])
            bones = assign_bones(prims, s.rig)
            models.append((row["method"], row["budget"], len(prims),
                           lambda k, p=prims, b=bones: pose_rigid(p, b, skin[k])))
        for method, budget, count, fn in models:
            if (body, method, budget) in done:
                continue
            t0 = time.perf_counter()
            for k, target in enumerate(targets):
                m = composition_metrics(s, target, fn(k), M, np.random.default_rng(7 + k))
                row = {"body": body, "method": method, "budget": budget, "primitives": count,
                       "pose": k - 1, "buried": target.buried_share,
                       **{key: m[key] * mm for key in ("chamfer", "rms", "hd95", "completeness", "accuracy")}}
                if writer is None:
                    new = not path.exists()
                    stream = open(path, "a", newline="", encoding="utf-8")
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                writer.writerow(row)
            stream.flush()
            print(f"{body} {method} N={budget}: {time.perf_counter() - t0:.0f} s", flush=True)
    if stream:
        stream.close()


def evaluate2(n_poses=30, M=20000):
    """Second evaluation after the review: static methods animated with DPC's blended four-bone
    attachment (``<method>``) and with the dominant bone (``<method>@dom``); DPC with joint
    functions trained on all joints (``dpc_mlp``) and on body joints only (``dpc_mlp_body``, the
    joints the test poses move); protrusion tails (99.9th percentile and maximum)."""
    from approx_bench.core.primitives import PrimitiveSet
    from primitive_set_io import load_primitive_set
    from skeleton import Pose
    path = OUT / f"animated_v2_M{M}.csv"
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            done = {(r["body"], r["method"], int(r["budget"])) for r in csv.DictReader(fh)}
    static_rows = [json.loads(line) for line in (OUT / "static" / "results.jsonl").read_text().splitlines()]
    keys = ("chamfer", "rms", "hd95", "completeness", "accuracy", "c2m_p999", "c2m_max")
    stream, writer = None, None
    for body in BODIES:
        s = Setup((OUT / "dpc" / f"{body}_N{BUDGETS[0]}").relative_to(OUT_ROOT).as_posix())
        mm = 1800.0 / s.height
        poses = [Pose.t_pose()] + body_poses(s.skeleton, n_poses)
        targets = [pose_target(s, p, M, np.random.default_rng(100 + k)) for k, p in enumerate(poses)]
        skin = [s.skeleton.compute_skin_matrices(p) for p in poses]
        models = []
        for n in BUDGETS:
            d = Setup((OUT / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
            for tag, name in (("", "dpc_mlp"), ("_body", "dpc_mlp_body")):
                f = d.dir / f"model_njf_direct{tag}_s100.json"
                if f.exists():
                    curves = load_primitive_set(d.rig, f).curves
                    models.append((name, n, d.base.num_ellipsoids,
                                   lambda k, d=d, c=curves: d.world_primitives(c.evaluate(poses[k]), poses[k])))
            models.append(("dpc_rigid", n, d.base.num_ellipsoids, lambda k, d=d: d.world_primitives(d.base, poses[k])))
        for row in static_rows:
            if row["mesh"] != body:
                continue
            run = OUT / "static" / "runs" / f"{body}_{row['budget']}_{row['method']}_s0.json"
            prims = PrimitiveSet.from_dict(json.loads(run.read_text(encoding="utf-8"))["result"]["primitives"])
            bb, bw = attach_blended(prims, s.rig)
            models.append((row["method"], row["budget"], len(prims),
                           lambda k, p=prims, b=bb, w=bw: pose_blended(p, b, w, skin[k])))
            dom = assign_bones(prims, s.rig)
            models.append((row["method"] + "@dom", row["budget"], len(prims),
                           lambda k, p=prims, b=dom: pose_rigid(p, b, skin[k])))
        for method, budget, count, fn in models:
            if (body, method, budget) in done:
                continue
            t0 = time.perf_counter()
            for k, target in enumerate(targets):
                m = composition_metrics(s, target, fn(k), M, np.random.default_rng(7 + k))
                row = {"body": body, "method": method, "budget": budget, "primitives": count,
                       "pose": k - 1, "buried": target.buried_share, **{key: m[key] * mm for key in keys}}
                if writer is None:
                    new = not path.exists()
                    stream = open(path, "a", newline="", encoding="utf-8")
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                writer.writerow(row)
            stream.flush()
            print(f"{body} {method} N={budget}: {time.perf_counter() - t0:.0f} s", flush=True)
    if stream:
        stream.close()


def fit_body_mlps():
    """Neural joint functions trained on body joints only (fingers, jaw and eyes locked), the
    joints the test poses move."""
    for body in BODIES:
        for n in BUDGETS:
            run = (OUT / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix()
            if (OUT_ROOT / run / "model_njf_direct_body_s100.json").exists():
                continue
            env = dict(os.environ, PYTHONIOENCODING="utf-8", DPC_LOCK_BONES=DETAIL_BONES, DPC_NJF_TAG="_body")
            with open(OUT_ROOT / run / "stdout_body.log", "w", encoding="utf-8") as log:
                subprocess.run([PY, "-u", str(ROOT / "pose_eval" / "fit_njf_only.py"), run, "100"], env=env,
                               cwd=ROOT / "pose_eval", stdout=log, stderr=subprocess.STDOUT, check=True)
            j = json.loads((OUT_ROOT / run / "njf_timing_body_s100.json").read_text())
            print(f"{body} N={n}: body-joint MLP {j['njf_seconds']:.1f} s", flush=True)


def extra():
    """Controls asked for by the second review round: an intermediate budget (N = 160, default
    pipeline) and N = 128 without detail zones (all primitives go to the body).  Rows go to the
    animated_v2 table as dpc_mlp / dpc_rigid at N = 160 and dpc_mlp_nozones / dpc_rigid_nozones at
    N = 128."""
    from primitive_set_io import load_primitive_set
    from skeleton import Pose
    runs = [(OUT / "dpc", 160, None, ""), (OUT / "dpc_nozones", 128, {"advanced": {"detail_zones": False}}, "_nozones")]
    for body in BODIES:
        for root, n, ov, _ in runs:
            run_dpc(body, n, root, ov)
    path = OUT / "animated_v2_M20000.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])
    done = {(r["body"], r["method"], int(r["budget"])) for r in rows}
    keys = ("chamfer", "rms", "hd95", "completeness", "accuracy", "c2m_p999", "c2m_max")
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        for body in BODIES:
            s = Setup((OUT / "dpc" / f"{body}_N{BUDGETS[0]}").relative_to(OUT_ROOT).as_posix())
            mm = 1800.0 / s.height
            poses = [Pose.t_pose()] + body_poses(s.skeleton, 30)
            targets = [pose_target(s, p, 20000, np.random.default_rng(100 + k)) for k, p in enumerate(poses)]
            for root, n, _, tag in runs:
                d = Setup((root / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
                curves = load_primitive_set(d.rig, d.dir / "model_njf_direct_s100.json").curves
                for method, fn in ((f"dpc_mlp{tag}", lambda k, p: d.world_primitives(curves.evaluate(p), p)),
                                   (f"dpc_rigid{tag}", lambda k, p: d.world_primitives(d.base, p))):
                    if (body, method, n) in done:
                        continue
                    for k, (pose, target) in enumerate(zip(poses, targets)):
                        m = composition_metrics(s, target, fn(k, pose), 20000, np.random.default_rng(7 + k))
                        writer.writerow({"body": body, "method": method, "budget": n, "primitives": d.base.num_ellipsoids,
                                         "pose": k - 1, "buried": target.buried_share, **{x: m[x] * mm for x in keys}})
                    fh.flush()
                    print(f"{body} {method} N={n} done", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extra":
        extra()
    if cmd == "eval2":
        evaluate2(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    elif cmd == "body_mlps":
        fit_body_mlps()
    if cmd == "export":
        export()
    elif cmd == "warmup":
        warmup()
    elif cmd == "static":
        static()
    elif cmd == "dpc":
        dpc()
    elif cmd == "eval":
        evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
