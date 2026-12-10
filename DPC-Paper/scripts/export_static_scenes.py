"""Export the ApproxBench results of the static comparison as scenes for the Blender renderer.

For every mesh and method (budget N, seed 0, the same runs as Fig. static_gallery) one .npz in
renders/static/: tessellated primitives (z up, unit scale of the normalized input mesh), the owner
of every vertex, one pastel color per primitive (touching primitives get different hues), and
the Chamfer distance (mean over seeds, % of the diagonal) for the label.  The input mesh is
exported the same way.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/export_static_scenes.py [N]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import static_figures as sf  # noqa: E402  (sets the repository path)
from approx_bench.batch_static import MESHES  # noqa: E402
from approx_bench.core.mesh import load_input_mesh  # noqa: E402
from approx_bench.core.primitives import PrimitiveSet, tessellate, union_log_g  # noqa: E402

OUT = sf.PAPER / "renders" / "static"
ROWS = ("bunny", "tpose", "lion", "mug")
# the same twelve OKLCH pastels as the teaser (scripts/symmetric_colors.py)
PALETTE = ["#F0A9A2", "#E9B089", "#D7BA7D", "#BCC585", "#A2CAA2", "#8DCDBB",
           "#86CBD3", "#92C6E5", "#A8BEEC", "#C0B5E7", "#D5AFD7", "#EAA7C0"]


def z_up(points, up):
    """Rotate y-up data to z-up (x stays)."""
    p = np.asarray(points, np.float64)
    if up == "y":
        return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)
    return p


def colors_for(prims: PrimitiveSet) -> list[str]:
    """DSatur coloring of the touching graph; equal and neighboring hues are avoided."""
    n = len(prims)
    mesh, owner = tessellate(prims, 2)
    pts = np.asarray(mesh.vertices, np.float32)
    touch = np.zeros((n, n), bool)
    for k in range(n):
        mask = np.zeros(n, bool)
        mask[k] = True
        inside = union_log_g(prims.subset(mask), pts, device="cpu") < np.log(1.03)
        hit = np.unique(owner[inside])
        touch[k, hit] = touch[hit, k] = True
    np.fill_diagonal(touch, False)
    P = len(PALETTE)
    color: dict[int, int] = {}
    used = np.zeros(P, int)
    adj = [set(np.flatnonzero(touch[i])) for i in range(n)]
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


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    OUT.mkdir(parents=True, exist_ok=True)
    agg, _ = sf.merged()
    labels = {}
    for mesh_key in ROWS:
        path, up, _ = MESHES[mesh_key]
        inp = load_input_mesh(str(sf.REPO / path))
        v = z_up(inp.mesh.vertices, up)
        np.savez_compressed(OUT / f"{mesh_key}_input.npz", vertices=v.astype(np.float32),
                            faces=np.asarray(inp.mesh.faces, np.int32))
        for method in sf.METHODS:
            entry = agg.get((mesh_key, budget, method))
            if entry is None:
                print("missing", mesh_key, method)
                continue
            val, folder = entry
            grid = val.get("grid")
            run = folder / "runs" / f"{mesh_key}_{budget}_{method}{'_g256' if grid == 256 else ''}_s0.json"
            prims = PrimitiveSet.from_dict(json.loads(run.read_text(encoding="utf-8"))["result"]["primitives"])
            tm, owner = tessellate(prims, 5)
            np.savez_compressed(OUT / f"{mesh_key}_{method}_{budget}.npz",
                                vertices=z_up(tm.vertices, up).astype(np.float32),
                                faces=np.asarray(tm.faces, np.int32), owner=np.asarray(owner, np.int32),
                                colors=np.array(colors_for(prims)))
            labels[f"{mesh_key}_{method}_{budget}"] = {"chamfer": float(val["chamfer_l1"]), "count": len(prims)}
            print(mesh_key, method, len(prims), f"{val['chamfer_l1']:.2f}", flush=True)
    (OUT / f"labels_{budget}.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
