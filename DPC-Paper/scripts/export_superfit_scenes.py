"""SuperFit columns for the two Blender galleries (static_gallery_blender, anim_gallery).

Static: SuperFit's own output, the meshed smooth union of its SuperFrusta, split into one piece
per primitive (a face belongs to the primitive that owns most of its vertices; vertices on a seam
are duplicated).  Animated: its primitives meshed closed (pose_eval/superfit_prims_run.py),
attached to the skeleton and posed as in pose_eval/bench_superfit.py, with the attachment that
gave SuperFit the lower error (scripts/bench_anim_numbers.txt).  Colors: the same twelve hues,
touching pieces get different hues.  Writes renders/static/<mesh>_superfit.npz and
renders/anim/<body>_superfit.npz and adds their labels to the label files.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/export_superfit_scenes.py [static|anim]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "scripts"))
sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from export_static_scenes import PALETTE, ROWS as STATIC_ROWS, z_up  # noqa: E402

REPO = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF")


def dsatur(n, adj):
    P = len(PALETTE)
    color, used = {}, np.zeros(P, int)
    while len(color) < n:
        u = max((v for v in range(n) if v not in color),
                key=lambda v: (len({color[w] for w in adj[v] if w in color}), len(adj[v])))
        clash = np.zeros(P)
        for w in adj[u]:
            if w in color:
                clash[color[w]] += 1.0
                clash[(color[w] + 1) % P] += 0.25
                clash[(color[w] - 1) % P] += 0.25
        k = min(range(P), key=lambda k: (clash[k], used[k]))
        color[u] = k
        used[k] += 1
    return [PALETTE[color[i]] for i in range(n)]


def split_by_owner(v, f, owner):
    """Per-primitive pieces with duplicated seam vertices: (vertices, faces, vertex owner)."""
    fo = owner[f]
    face_owner = np.where(fo[:, 1] == fo[:, 2], fo[:, 1], fo[:, 0])
    n = int(owner.max()) + 1
    adj = [set() for _ in range(n)]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        for x, y in zip(fo[:, a], fo[:, b]):
            if x != y:
                adj[x].add(y)
                adj[y].add(x)
    V, F, O = [], [], []
    off = 0
    for k in range(n):
        fk = f[face_owner == k]
        if not len(fk):
            continue
        idx, inv = np.unique(fk.ravel(), return_inverse=True)
        V.append(v[idx])
        F.append(inv.reshape(-1, 3) + off)
        O.append(np.full(len(idx), k))
        off += len(idx)
    return np.concatenate(V), np.concatenate(F), np.concatenate(O), adj


def static():
    from approx_bench.batch_static import MESHES
    S = PAPER / "renders" / "static"
    rows = {json.loads(line)["mesh"]: json.loads(line)
            for line in (REPO / "out" / "approx_bench_superfit" / "results.jsonl").read_text().splitlines()}
    for budget in (32, 64):
        lab = S / f"labels_{budget}.json"
        labels = json.loads(lab.read_text()) if lab.exists() else {}
        for mesh in STATIC_ROWS:
            if mesh not in rows:
                continue
            with np.load(REPO / "out" / "approx_bench_superfit" / "runs" / f"{mesh}_superfit_s0.npz") as d:
                v, f, owner = d["vertices"].astype(np.float64), d["faces"].astype(np.int64), d["owner"].astype(np.int64)
            V, F, O, adj = split_by_owner(v, f, owner)
            colors = dsatur(int(owner.max()) + 1, adj)
            np.savez_compressed(S / f"{mesh}_superfit.npz", vertices=z_up(V, MESHES[mesh][1]).astype(np.float32),
                                faces=F.astype(np.int32), owner=O.astype(np.int32), colors=np.array(colors))
            r = rows[mesh]
            labels[f"{mesh}_superfit"] = {"chamfer": 100 * r["chamfer_l1"] / r["diagonal"],
                                         "count": int(r["num_primitives"])}
            print(mesh, "SuperFit", int(r["num_primitives"]), f"{labels[f'{mesh}_superfit']['chamfer']:.2f}")
        lab.write_text(json.dumps(labels, indent=1), encoding="utf-8")


def anim(budget=64, parsimony=2.5e-4):
    import bench_smplx as bs
    import bench_superfit as bsf
    from common import OUT_ROOT, Setup, pose_target
    from skeleton import Pose
    A = PAPER / "renders" / "anim"
    meta = json.loads((A / f"labels_{budget}.json").read_text())
    numbers = (PAPER / "scripts" / "bench_anim_numbers.txt").read_text()
    m = re.search(r"superfit\s+" + re.escape(str(parsimony)) + r".*\[(blended|dominant bone)\]", numbers)
    attach = m.group(1) if m else "dominant bone"
    for body, pose_label in meta["rows"]:
        d = Setup((bs.OUT / "dpc" / f"{body}_N{budget}").relative_to(OUT_ROOT).as_posix())
        mm = 1800.0 / d.height
        preset = next(p for p in d.rig.poses if p.name == pose_label)
        detail = {i for i, b in enumerate(d.skeleton.bones) if re.search(bs.DETAIL_BONES, b.name)}
        pose = Pose(name=preset.name, bone_locals={i: x for i, x in preset.bone_locals.items() if i not in detail})
        skin = d.skeleton.compute_skin_matrices(pose)
        with np.load(bsf.OUT / f"{body}_p{parsimony:g}.npz") as z:
            meshes = bsf.split_primitives({k: z[k] for k in z.files})
        if attach == "blended":
            bb, bw = bs.attach_blended(bsf._Centers(meshes), d.rig)
            posed = bsf.pose_meshes_blended(meshes, bb, bw, skin)
        else:
            posed = bsf.pose_meshes(meshes, bsf.assign_mesh_bones(meshes, d.rig), skin)
        target = pose_target(d, pose, 20000, np.random.default_rng(3))
        value = bsf.union_metrics(target, posed, 20000, np.random.default_rng(7), eps=0.5 * d.h)["chamfer"] * mm
        # touching pieces: closest vertices within 1 % of the body height
        import torch
        n = len(meshes)
        adj = [set() for _ in range(n)]
        sub = [torch.tensor(v[:: max(1, len(v) // 400)], dtype=torch.float32) for v, _ in meshes]
        for i in range(n):
            for j in range(i + 1, n):
                if torch.cdist(sub[i], sub[j]).min().item() < 0.01 * d.height:
                    adj[i].add(j)
                    adj[j].add(i)
        colors = dsatur(n, adj)
        V = np.concatenate([v for v, _ in posed])
        offs = np.cumsum([0] + [len(v) for v, _ in posed])
        F = np.concatenate([f + o for (_, f), o in zip(posed, offs)])
        O = np.concatenate([np.full(len(v), k) for k, (v, _) in enumerate(posed)])
        np.savez_compressed(A / f"{body}_superfit.npz", vertices=z_up(V, "y").astype(np.float32),
                            faces=F.astype(np.int32), owner=O.astype(np.int32), colors=np.array(colors))
        meta["labels"][f"{body}_superfit"] = {"chamfer": value, "count": n}
        print(body, pose_label, "SuperFit", n, f"{value:.2f} mm ({attach})")
    (A / f"labels_{budget}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"static": static, "anim": anim}[sys.argv[1] if len(sys.argv) > 1 else "static"]()
