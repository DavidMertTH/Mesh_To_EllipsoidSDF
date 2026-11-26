"""Run EMS (Liu et al., CVPR 2022) hierarchically on one point cloud.

usage: <EMS venv>/python ems_run.py <job.npz>

The superquadric recovery itself is the authors' Python code
(``third_party/EMS/Python/src/EMS/EMS_recovery.py``), imported unchanged.  The
multi-superquadric driver is a port of their MATLAB ``Hierarchical_EMS.m``
(the Python repo only has an unofficial test script with other settings):

    for each layer h < MaxLayer, for each point segment of layer h:
        fit one superquadric with EMS
        points with inlier probability < 0.1 are outliers
        if fewer than 80 % of the points are inliers (sum of probabilities):
            split the outliers into Euclidean clusters (pcsegdist with
            MinDistance, clusters smaller than MinPoints are dropped) and fit
            each cluster in layer h + 1

As in the authors' example script, the cloud is centred on its mean and scaled
so its largest coordinate is 10 (MinDistance / MinPoints refer to that scale).

Runtime substitutions (no repository file is edited): ``mayavi`` and
``plyfile`` (only imported by the visualization helpers) are stubbed, and
``np.int`` (removed in NumPy 1.24, used once as ``np.int(0)``) is aliased to
``int``.  pcsegdist is reproduced with a k-d tree and connected components.
Initial points outside the solver bounds are clipped into them before
``scipy.optimize.least_squares`` (which raises), as MATLAB's ``lsqnonlin`` in
the reference implementation does.

job.npz: ``points`` (N, 3) float32 surface samples in ApproxBench's frame and
``job`` = JSON ``{"params": {...}}``.  Messages are JSON lines prefixed ``@@AB``.
"""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMS_SRC = HERE.parent / "third_party" / "EMS" / "Python" / "src"
PREFIX = "@@AB "


def emit(message: dict) -> None:
    sys.stdout.write(PREFIX + json.dumps(message) + "\n")
    sys.stdout.flush()


def install_shims() -> None:
    import numpy as np
    if not hasattr(np, "int"):
        np.int = int                                   # used as np.int(0) in EMS_recovery
    for name in ("mayavi", "mayavi.mlab", "plyfile"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["mayavi"].mlab = sys.modules["mayavi.mlab"]
    sys.path.insert(0, str(EMS_SRC))


def pcsegdist(points, min_distance: float, min_points: int):
    """MATLAB ``pcsegdist``: Euclidean clustering; label 0 = cluster too small."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(points)
    if n == 0:
        return np.zeros(0, int), 0
    pairs = cKDTree(points).query_pairs(r=min_distance, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    sizes = np.bincount(comp)
    big = np.nonzero(sizes >= min_points)[0]
    labels = np.zeros(n, int)
    for k, c in enumerate(big[np.argsort(-sizes[big])], start=1):
        labels[comp == c] = k
    return labels, len(big)


def run(job_path: str) -> int:
    import numpy as np
    install_shims()
    import EMS.EMS_recovery as ems_module
    from EMS.EMS_recovery import EMS_recovery
    from scipy.optimize import least_squares

    def least_squares_from_inside(fun, x0, bounds, **kwargs):
        # MATLAB's lsqnonlin (the reference implementation) moves an initial point
        # that lies outside the bounds inside; scipy raises instead.  The adaptive
        # upper bound can shrink below the current estimate between EM steps.
        lb, ub = (np.asarray(b, dtype=float) for b in bounds)
        x0 = np.minimum(np.maximum(np.asarray(x0, dtype=float), lb), ub)
        return least_squares(fun, x0, bounds=(lb, ub), **kwargs)

    ems_module.least_squares = least_squares_from_inside

    archive = np.load(job_path, allow_pickle=False)
    p = json.loads(str(archive["job"]))["params"]
    points = np.asarray(archive["points"], dtype=float)

    # Normalization of the authors' example script.
    mean = points.mean(axis=0)
    scale = float(np.max(points - mean)) / 10.0
    cloud = (points - mean) / scale

    t0 = time.perf_counter()
    layers = int(p["max_layer"])
    segments = [cloud]
    fitted = []
    for h in range(layers):
        next_segments = []
        for c, seg in enumerate(segments):
            if len(seg) < 11:                          # Hierarchical_EMS requires >= 11 points
                continue
            emit({"type": "stage", "stage": f"Layer {h + 1}/{layers}: segment {c + 1}/{len(segments)}, "
                                            f"{len(fitted)} superquadrics",
                  "fraction": h / layers})
            sq, prob = EMS_recovery(
                seg, float(p["outlier_ratio"]), int(p["max_iter_em"]), float(p["tolerance_em"]),
                float(p["relative_tolerance_em"]), int(p["max_opti_iter"]), float(p["sigma"]),
                int(p["max_switch"]), bool(p["adaptive_upper_bound"]), False)
            fitted.append(sq)
            outlier = seg[prob < 0.1]
            if np.sum(prob) < 0.8 * len(seg):
                labels, count = pcsegdist(outlier, float(p["min_distance"]), int(p["min_points"]))
                for k in range(1, count + 1):
                    next_segments.append(outlier[labels == k])
        segments = next_segments
        if not segments:
            break

    out = []
    for sq in fitted:
        out.append({
            "eps": [float(v) for v in sq.shape],
            "radii": [float(v) * scale for v in sq.scale],
            "center": [float(v) for v in np.asarray(sq.translation) * scale + mean],
            "rotation_xyzw": [float(v) for v in sq.quat],
        })
    emit({"type": "result", "superquadrics": out, "time": time.perf_counter() - t0,
          "info": {"layers_used": h + 1, "points": int(len(points))}})
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 64
    from _watch import watch_parent
    watch_parent()
    try:
        return run(sys.argv[1])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
