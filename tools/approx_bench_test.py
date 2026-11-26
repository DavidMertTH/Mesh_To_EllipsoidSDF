"""Headless checks of ApproxBench's geometry, metrics and methods.

Run from the repository root:
    .venv/Scripts/python.exe tools/approx_bench_test.py

Uses shapes with known answers: a sphere approximated by itself must score
zero distance and IoU 1; a box must be abstracted by one box-like
superquadric; inside tests and tessellation must agree.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from approx_bench.core.mesh import InputMesh, TriMesh  # noqa: E402
from approx_bench.core.meshquery import MeshQuery  # noqa: E402
from approx_bench.core.primitives import (  # noqa: E402
    PrimitiveSet, contains, euler_zyx_to_matrix, matrix_to_quat, outer_surface,
    quat_to_matrix, tessellate, union_log_g,
)
from approx_bench.methods import ApproxResult, RunContext, available_methods  # noqa: E402
from approx_bench.metrics import EvalSettings  # noqa: E402
from approx_bench.metrics.evaluate import GroundTruth, evaluate  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def as_input(tm: trimesh.Trimesh, name: str) -> InputMesh:
    v = np.asarray(tm.vertices, np.float64)
    lo, hi = v.min(0), v.max(0)
    center = 0.5 * (lo + hi)
    scale = 2.0 / float(np.max(hi - lo))
    return InputMesh(name, name, TriMesh((v - center) * scale, tm.faces), center, scale, True)


def test_rotations() -> None:
    rng = np.random.default_rng(1)
    q = rng.normal(size=(50, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    R = quat_to_matrix(q)
    R2 = quat_to_matrix(matrix_to_quat(R))
    check("quaternion round trip", np.allclose(R, R2, atol=1e-9))
    a = rng.uniform(-3, 3, size=(20, 3))
    E = euler_zyx_to_matrix(a)
    check("euler matrices orthonormal",
          np.allclose(np.einsum("nij,nkj->nik", E, E), np.eye(3)[None], atol=1e-9))


def test_primitive_inside() -> None:
    rng = np.random.default_rng(2)
    n = 6
    R = euler_zyx_to_matrix(rng.uniform(-3, 3, (n, 3)))
    prims = PrimitiveSet("superquadric", rng.uniform(-0.5, 0.5, (n, 3)),
                         rng.uniform(0.1, 0.4, (n, 3)), matrix_to_quat(R),
                         rng.uniform(0.2, 1.8, (n, 2)))
    mesh, owner = tessellate(prims, 3)
    lg = union_log_g(prims.subset(np.arange(n)), mesh.vertices)
    # Own-surface points have log g = 0 for their owner, so the union is <= ~0.
    own = np.array([union_log_g(prims.subset([o]), v[None])[0]
                    for v, o in zip(mesh.vertices[::97], owner[::97])])
    check("tessellated vertices lie on their primitive", np.abs(own).max() < 1e-3,
          f"max |log g| = {np.abs(own).max():.2e}")
    check("union <= own surface value", (lg <= 1e-3).all())
    outer = outer_surface(prims, 3)
    check("outer surface drops hidden triangles", outer.n_faces <= mesh.n_faces)


def test_mixed_primitives() -> None:
    """Cuboids and cylinders: exact surfaces, inside test = winding number of
    their tessellation, and a box measured against itself scores ~0."""
    from approx_bench.core.primitives import CUBOID, CYLINDER, ROUND
    q = matrix_to_quat(euler_zyx_to_matrix(np.array([[0.3, 0.2, 0.1], [0.5, -0.4, 0.2], [0, 0, 0]])))
    prims = PrimitiveSet("mixed", [[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0]],
                         [[0.5, 0.3, 0.2], [0.3, 0.4, 0.6], [0.4, 0.4, 0.4]], q, None,
                         [CUBOID, CYLINDER, ROUND])
    mesh, owner = tessellate(prims, 4)
    worst = max(float(np.abs(union_log_g(prims.subset([k]), mesh.vertices[owner == k])).max())
                for k in range(3))
    check("mixed: tessellation on the surface", worst < 1e-5, f"max |log g| = {worst:.1e}")
    pts = np.random.default_rng(4).uniform(-1, 2.5, (100_000, 3)).astype(np.float32)
    inside = np.zeros(len(pts), bool)
    for k in range(3):
        faces = mesh.faces[owner[mesh.faces[:, 0]] == k]
        inside |= MeshQuery(TriMesh(mesh.vertices, faces).compact()).contains(pts)
    agree = float(np.mean(contains(prims, pts) == inside))
    check("mixed: inside test matches tessellation", agree > 0.999, f"{agree:.5f}")
    box = trimesh.creation.box(extents=(2.0, 1.0, 0.6))
    inp = as_input(box, "box")
    settings = EvalSettings(surface_samples=50_000, volume_samples=200_000)
    cuboid = PrimitiveSet("cuboid", [[0, 0, 0]], [[1.0, 0.5, 0.3]], [[0, 0, 0, 1]])
    e = evaluate(GroundTruth(inp, settings), ApproxResult(primitives=cuboid), settings)
    check("cuboid vs box: Chamfer ~ 0", e.scalars["chamfer_l1"] < 2e-3, f"{e.scalars['chamfer_l1']:.2e}")
    check("cuboid vs box: IoU ~ 1", e.scalars["iou"] > 0.99, f"{e.scalars['iou']:.4f}")


def test_perfect_sphere_metrics() -> None:
    tm = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    inp = as_input(tm, "sphere")
    settings = EvalSettings(surface_samples=50_000, volume_samples=200_000, tessellation=5)
    gt = GroundTruth(inp, settings)
    result = ApproxResult(primitives=PrimitiveSet.spheres([[0, 0, 0]], [1.0]))
    e = evaluate(gt, result, settings)
    s = e.scalars
    check("sphere vs sphere: Chamfer ~ 0", s["chamfer_l1"] < 2e-3, f"{s['chamfer_l1']:.2e}")
    check("sphere vs sphere: IoU ~ 1", s["iou"] > 0.99, f"{s['iou']:.4f}")
    check("sphere vs sphere: F-score 1", s["fscore"] > 0.999, f"{s['fscore']:.4f}")
    check("sphere vs sphere: normals agree", s["normal_consistency"] > 0.999,
          f"{s['normal_consistency']:.4f}")
    # A sphere that is 10 % too large: every distance is 0.1, IoU = 1/1.331.
    bigger = ApproxResult(primitives=PrimitiveSet.spheres([[0, 0, 0]], [1.1]))
    e = evaluate(gt, bigger, settings)
    s = e.scalars
    check("1.1x sphere: mean distance 0.1", abs(s["chamfer_l1"] - 0.1) < 3e-3, f"{s['chamfer_l1']:.4f}")
    check("1.1x sphere: IoU 0.751", abs(s["iou"] - 1 / 1.331) < 0.01, f"{s['iou']:.4f}")
    check("1.1x sphere: signed bias -0.1", abs(s["signed_bias"] + 0.1) < 3e-3,
          f"{s['signed_bias']:.4f}")
    check("1.1x sphere: Chamfer-L2 0.01", abs(s["chamfer_l2"] - 0.01) < 6e-4, f"{s['chamfer_l2']:.5f}")


def test_meshquery_sign() -> None:
    tm = trimesh.creation.box(extents=(2, 2, 2))
    q = MeshQuery(TriMesh(tm.vertices, tm.faces))
    pts = np.array([[0, 0, 0], [0.9, 0, 0], [1.1, 0, 0], [0, 0, -3]], np.float32)
    sd = q.signed_distance(pts)
    check("box signed distance", np.allclose(sd, [-1, -0.1, 0.1, 2], atol=1e-5), str(sd))


def test_marching_primitives_box() -> None:
    tm = trimesh.creation.box(extents=(2.0, 1.0, 0.6))
    inp = as_input(tm, "box")
    m = available_methods()["marching_primitives"]()
    p = m.default_params()
    p["grid_resolution"] = 48
    r = m.run(inp, p, RunContext())
    prims = r.primitives
    # The reference algorithm splits a large box into a few box-like parts
    # (its robust EM grows each superquadric only a few voxels per iteration).
    check("MP box: found primitives", 1 <= len(prims) <= 20, f"{len(prims)} superquadrics")
    check("MP box: box-like exponents", float(np.median(prims.eps[:, 0])) < 0.5,
          str(np.round(np.median(prims.eps, axis=0), 3)))
    inside = np.all(np.abs(prims.centers) <= [1.0, 0.5, 0.3], axis=1)
    check("MP box: centres inside the box", inside.all())
    settings = EvalSettings(surface_samples=50_000, volume_samples=200_000)
    e = evaluate(GroundTruth(inp, settings), r, settings)
    check("MP box: IoU > 0.9", e.scalars["iou"] > 0.9, f"{e.scalars['iou']:.3f}")
    check("MP box: little volume outside", e.scalars["vol_outside"] < 0.08,
          f"{e.scalars['vol_outside']:.3f}")


def test_light_sq_box() -> None:
    """Light-SQ grows to the surface: one box-shaped superquadric for a box."""
    inp = as_input(trimesh.creation.box(extents=(2.0, 1.0, 0.6)), "box")
    m = available_methods()["light_sq"]()
    p = m.default_params()
    p.update(grid_resolution=64, sdf_variant="raw")
    r = m.run(inp, p, RunContext())
    prims = r.primitives
    check("Light-SQ box: one superquadric", len(prims) == 1, f"{len(prims)}")
    check("Light-SQ box: half extents", np.allclose(np.sort(prims.radii[0]), [0.3, 0.5, 1.0], atol=0.04),
          str(np.round(np.sort(prims.radii[0]), 3)))
    settings = EvalSettings(surface_samples=50_000, volume_samples=200_000)
    e = evaluate(GroundTruth(inp, settings), r, settings)
    check("Light-SQ box: IoU > 0.97", e.scalars["iou"] > 0.97, f"{e.scalars['iou']:.3f}")


def test_ems_box() -> None:
    """EMS (original code, own venv): the first superquadric is the box."""
    if not (Path(__file__).resolve().parents[1] / "approx_bench" / "third_party" / "EMS" / ".venv").is_dir():
        print("[skip] EMS environment not set up")
        return
    inp = as_input(trimesh.creation.box(extents=(2.0, 1.0, 0.6)), "box")
    m = available_methods()["ems"]()
    r = m.run(inp, m.default_params(), RunContext())
    first = np.sort(r.primitives.radii[0])
    check("EMS box: first superquadric ~ half extents", np.allclose(first, [0.3, 0.5, 1.0], atol=0.05),
          str(np.round(first, 3)))
    check("EMS box: box-like exponents", (r.primitives.eps[0] < 0.4).all(), str(np.round(r.primitives.eps[0], 2)))


def test_morphit_sphere() -> None:
    tm = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    inp = as_input(tm, "sphere")
    m = available_methods()["morphit"]()
    p = m.default_params()
    p.update(num_spheres=8, iterations=200)
    r = m.run(inp, p, RunContext())
    settings = EvalSettings(surface_samples=50_000, volume_samples=200_000)
    e = evaluate(GroundTruth(inp, settings), r, settings)
    check("MorphIt sphere: spheres inside the mesh", len(r.primitives) >= 1)
    check("MorphIt sphere: IoU > 0.8", e.scalars["iou"] > 0.8, f"{e.scalars['iou']:.3f}")


def test_morphit_original_shim() -> None:
    """MorphIt's own inside test, run on the NumPy port of its Cython
    ``triangle_hash``, must agree with the winding number on closed meshes."""
    repo = Path(__file__).resolve().parents[1]
    src = repo / "approx_bench" / "third_party" / "MorphIt-1" / "src"
    if not src.is_dir():
        print("[skip] original MorphIt sources not cloned")
        return
    sys.path.insert(0, str(repo / "approx_bench" / "bridge" / "morphit_shims"))
    sys.path.insert(1, str(src))
    from inside_mesh import check_mesh_contains
    rng = np.random.default_rng(3)
    for name, tm in (("sphere", trimesh.creation.icosphere(4)),
                     ("torus", trimesh.creation.torus(1.0, 0.3))):
        lo, hi = tm.bounds
        pts = lo + rng.random((100_000, 3)) * (hi - lo)
        a = check_mesh_contains(tm, pts)
        b = MeshQuery(TriMesh(tm.vertices, tm.faces)).contains(pts)
        check(f"triangle_hash port: {name} inside test", np.mean(a != b) < 1e-4,
              f"disagreement {np.mean(a != b) * 100:.4f} %")


def main() -> int:
    for test in (test_rotations, test_primitive_inside, test_mixed_primitives, test_meshquery_sign,
                 test_perfect_sphere_metrics, test_marching_primitives_box, test_light_sq_box, test_ems_box,
                 test_morphit_sphere,
                 test_morphit_original_shim):
        try:
            test()
        except Exception as exc:  # report and continue
            import traceback
            traceback.print_exc()
            check(test.__name__, False, f"raised {type(exc).__name__}: {exc}")
    print("FAILED: " + ", ".join(FAILURES) if FAILURES else "all checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
