"""SuperFit runner that also exports every fitted primitive as a closed mesh.

Runs in SuperFit's own environment (approx_bench/third_party/superfit/.venv) like
approx_bench/bridge/superfit_run.py, which it wraps unchanged: the primitive list of the final
program is captured from ``gather_primitives``, and before the result is saved every primitive
is meshed on its own (its SDF on a ``prim_mesh_resolution``^3 grid, SuperFit's ``sdf_to_mesh``)
and stored next to the assembly mesh (``prim_vertices``, ``prim_faces``, ``prim_vcount``,
``prim_fcount``, input frame).  The assembly itself is unchanged.  The closed primitive meshes
let pose_eval/bench_superfit.py move SuperFit's primitives with the skeleton like those of the
other methods.

    <SuperFit venv>/python pose_eval/superfit_prims_run.py <job.npz>
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[1] / "approx_bench" / "bridge"
sys.path.insert(0, str(BRIDGE))

import numpy as np  # noqa: E402

import superfit_run as base  # noqa: E402


def main() -> int:
    job_path = sys.argv[1]
    archive = np.load(job_path, allow_pickle=False)
    params = json.loads(str(archive["job"]))["params"]
    v = archive["vertices"].astype(np.float64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    center, scale = 0.5 * (lo + hi), 2.0 * base.SF_MARGIN / float((hi - lo).max())
    res = int(params.get("prim_mesh_resolution", 160))

    sys.path.insert(0, str(base.SHIMS))
    sys.path.insert(0, str(base.SF_DIR))
    sym_utils = importlib.import_module("superfit.symbolic.utils")
    captured = {}
    gather = sym_utils.gather_primitives

    def gather_and_keep(program):
        prims = gather(program)
        captured["prims"] = prims
        return prims

    sym_utils.gather_primitives = gather_and_keep
    savez = np.savez

    def savez_with_primitives(path, **arrays):
        import torch as th
        from geolipi.torch_compute import Sketcher, recursive_evaluate
        from superfit.utils.mesh_sdf import sdf_to_mesh
        sketcher = Sketcher(resolution=res, n_dims=3)
        pv, pf, vc, fc = [], [], [], []
        with th.no_grad():
            for p in captured.get("prims", []):
                sdf = recursive_evaluate(p.tensor(), sketcher)
                # A primitive without a sign change on the grid (smaller than a voxel or outside the
                # domain) makes FlexiCubes fail with a device-side assert, which poisons the CUDA
                # context; skip it before meshing.
                inside = int((sdf < 0).sum().item())
                if inside == 0 or inside == sdf.numel():
                    verts, faces = np.zeros((0, 3)), np.zeros((0, 3), np.int32)
                else:
                    m = sdf_to_mesh(sdf, sketcher)
                    verts = np.asarray(m.vertices, np.float64) / scale + center
                    faces = np.asarray(m.faces, np.int32)
                pv.append(verts.astype(np.float32))
                pf.append(faces)
                vc.append(len(verts))
                fc.append(len(faces))
                del sdf
        arrays.update(prim_vertices=np.concatenate(pv) if pv else np.zeros((0, 3), np.float32),
                      prim_faces=np.concatenate(pf) if pf else np.zeros((0, 3), np.int32),
                      prim_vcount=np.asarray(vc, np.int64), prim_fcount=np.asarray(fc, np.int64))
        return savez(path, **arrays)

    np.savez = savez_with_primitives
    return base.main()


if __name__ == "__main__":
    sys.exit(main())
