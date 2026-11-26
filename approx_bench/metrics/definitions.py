"""Metric definitions and the evaluation result format.

All lengths are computed in the normalized frame of the input mesh (longest
axis = 2) and stored there.  :func:`convert` turns a stored value into the
unit chosen in the evaluation view.  ``dim`` is the length dimension of a
metric: 1 for distances, 2 for squared distances, 0 for ratios and counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Units the evaluation view offers.
UNITS = [
    ("diag_pct", "% of bounding-box diagonal"),
    ("normalized", "normalized (longest axis = 2)"),
    ("original", "original mesh units"),
]


@dataclass(frozen=True)
class MetricDef:
    key: str
    label: str
    dim: int = 1                 # length dimension (0 = unitless)
    better: str = "low"          # "low", "high", "zero" (closest to 0), "one" (closest to 1)
    percent: bool = False        # unitless ratio shown as %
    unit: str = ""               # fixed unit for dim == 0 (e.g. "s")
    integer: bool = False
    group: str = "Surface"
    description: str = ""


METRICS: list[MetricDef] = [
    MetricDef("chamfer_l1", "Mean distance (Chamfer-L1)", 1,
              description="Mean of both one-sided mean surface distances."),
    MetricDef("dist_approx_to_gt", "Mean distance approx -> original", 1,
              description="Accuracy: mean distance of approximation-surface samples to the input."),
    MetricDef("dist_gt_to_approx", "Mean distance original -> approx", 1,
              description="Completeness: mean distance of input-surface samples to the approximation."),
    MetricDef("chamfer_l2", "Mean squared distance (Chamfer-L2)", 2,
              description="Mean of both one-sided mean squared surface distances."),
    MetricDef("rms", "RMS distance", 1, description="Square root of Chamfer-L2."),
    MetricDef("hausdorff", "Hausdorff distance (max)", 1,
              description="Largest surface distance in either direction."),
    MetricDef("hausdorff95", "Hausdorff 95 %", 1,
              description="95th percentile surface distance (max of both directions)."),
    MetricDef("signed_bias", "Mean signed distance", 1, better="zero",
              description="Input-surface samples: + outside the approximation (too small), "
                          "- inside it (too large)."),
    MetricDef("normal_consistency", "Normal consistency", 0, better="high", percent=True,
              description="Mean |cos| between the normals at corresponding closest points."),
    MetricDef("fscore", "F-score @ tau", 0, better="high", percent=True,
              description="Harmonic mean of precision and recall at distance tau."),
    MetricDef("iou", "Volume IoU", 0, better="high", percent=True, group="Volume",
              description="Intersection over union of the enclosed volumes (Monte Carlo)."),
    MetricDef("vol_covered", "Volume covered", 0, better="high", percent=True, group="Volume",
              description="Share of the input volume inside the approximation."),
    MetricDef("vol_outside", "Volume outside", 0, better="low", percent=True, group="Volume",
              description="Share of the approximation volume outside the input."),
    MetricDef("volume_ratio", "Volume ratio approx / original", 0, better="one", group="Volume",
              description="Enclosed volume of the approximation divided by the input's."),
    MetricDef("num_primitives", "Primitives", 0, integer=True, group="Complexity"),
    MetricDef("num_params", "Parameters (floats)", 0, integer=True, group="Complexity",
              description="Degrees of freedom of the representation (sphere 4, ellipsoid 9, "
                          "superquadric 11; mesh: 3 per vertex + 3 per face)."),
    MetricDef("fit_time", "Fit time", 0, unit="s", group="Complexity",
              description="Wall time of the method, including its own preprocessing."),
]
METRIC_BY_KEY = {m.key: m for m in METRICS}


@dataclass
class EvalSettings:
    surface_samples: int = 200_000
    volume_samples: int = 500_000
    fscore_tau_pct: float = 1.0          # tau in % of the bounding-box diagonal
    tessellation: int = 4                 # icosphere subdivision for primitive surfaces
    seed: int = 0


@dataclass
class EvalResult:
    """Metrics of one approximation against the input mesh.

    ``scalars`` maps metric keys to values in the normalized frame.
    ``gt_to_approx`` / ``approx_to_gt`` are the per-sample unsigned surface
    distances (for histograms / CDFs).  ``vertex_error`` is the signed distance
    of every input-mesh vertex to the approximation surface (+ outside, -
    inside) for the error heat maps.
    """

    scalars: dict[str, float]
    gt_to_approx: np.ndarray
    approx_to_gt: np.ndarray
    vertex_error: np.ndarray
    tau: float
    eval_time: float = 0.0
    extra: dict = field(default_factory=dict)


def convert(value: float, metric: MetricDef, unit: str, diagonal: float, scale: float) -> float:
    """Normalized-frame value -> display unit.

    ``diagonal`` is the input's bounding-box diagonal in the normalized frame and
    ``scale`` maps original lengths to normalized ones.
    """
    if value is None or not np.isfinite(value):
        return float("nan")
    if metric.dim == 0:
        return float(value) * (100.0 if metric.percent else 1.0)
    return float(value) * length_factor(unit, diagonal, scale) ** metric.dim


def length_factor(unit: str, diagonal: float, scale: float) -> float:
    if unit == "diag_pct":
        return 100.0 / diagonal
    if unit == "original":
        return 1.0 / scale
    return 1.0


def unit_suffix(metric: MetricDef, unit: str) -> str:
    if metric.dim == 0:
        return "%" if metric.percent else metric.unit
    base = {"diag_pct": "% diag", "normalized": "", "original": "units"}[unit]
    if metric.dim == 2:
        return f"({base})²" if base else "²"
    return base


def is_better(metric: MetricDef, a: float, b: float) -> bool:
    """True if value ``a`` is better than ``b`` for this metric."""
    if metric.better == "high":
        return a > b
    if metric.better == "zero":
        return abs(a) < abs(b)
    if metric.better == "one":
        return abs(a - 1.0) < abs(b - 1.0)
    return a < b
