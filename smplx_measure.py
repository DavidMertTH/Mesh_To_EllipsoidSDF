"""Body measurements <-> SMPL-X shape coefficients (betas).

SMPL-X shapes a body with PCA coefficients that have no meaning of their own
(``beta_0`` is roughly size, the rest mix everything).  This module translates
between them and measurements a person can read off a tape measure, so a body
can be set like in a game's character editor ("legs 3 cm longer, same
height") or from someone's real measurements:

* :meth:`BodyMeasurer.measure` gives the measurements of a body;
* :meth:`BodyMeasurer.solve` finds the betas whose body has given
  measurements, holding others where asked (damped Gauss-Newton on the
  measurement residuals, with a weak pull toward the mean body).

All measurements are taken on the shaped rest body (T-pose, before the
normalization of :mod:`smplx_body`), in centimetres and kilograms:

=============  ===========================================================
height         top of the head to the soles
weight         enclosed volume x 985 kg/m^3 (an estimate, not a weighing)
inseam         crotch (lowest point between the legs) to the soles
arm            shoulder joint -> elbow joint -> wrist joint, mean of L/R
shoulders      shoulder joint to shoulder joint
chest          convex circumference (tape around the body) at bust level
waist          ... at the natural waist (the narrowest torso level)
hips           ... at the widest level between the crotch and the pelvis
=============  ===========================================================

The chest, waist and hip levels are fixed vertices chosen once per gender on
the mean body, so they follow the body as its shape changes.  The arms are
left out of the cross sections (vertices skinned mostly to arm bones).

The shape space has 10 betas, so measurements are not fully independent:
holding all others while changing one reaches only part of what a
free-form editor could; :meth:`BodyMeasurer.solve` reports what it reached.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import smplx_body

DENSITY = 985.0                 # kg/m^3, mean human body density (with lungs)


@dataclass(frozen=True)
class Measure:
    key: str
    label: str
    unit: str
    tooltip: str


MEASURES = (
    Measure("height", "Height", "cm", "Top of the head to the soles (standing, T-pose)"),
    Measure("weight", "Weight", "kg", f"Estimated: body volume x {DENSITY:g} kg/m³"),
    Measure("inseam", "Leg length", "cm", "Inseam: crotch (lowest point between the legs) to the soles"),
    Measure("arm", "Arm length", "cm", "Shoulder joint -> elbow -> wrist joint (mean of both arms)"),
    Measure("shoulders", "Shoulder width", "cm", "Distance between the two shoulder joints"),
    Measure("chest", "Chest", "cm", "Circumference at bust level, measured like a tape (arms excluded)"),
    Measure("waist", "Waist", "cm", "Circumference at the natural waist (narrowest torso level)"),
    Measure("hips", "Hips", "cm", "Circumference at the widest level between crotch and pelvis"),
)
KEYS = tuple(m.key for m in MEASURES)
INDEX = {k: i for i, k in enumerate(KEYS)}

_ARM_JOINTS = [i for i, n in enumerate(smplx_body.JOINT_NAMES)
               if any(p in n for p in ("shoulder", "elbow", "wrist", "index", "middle",
                                        "pinky", "ring", "thumb"))]


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Indices of the 2-D convex hull's corners, counter-clockwise (monotone chain)."""
    p = np.asarray(points, np.float64)
    order = np.lexsort((p[:, 1], p[:, 0]))

    def chain(idx):
        h: list[int] = []
        for q in idx:
            while len(h) >= 2:
                a, b = p[h[-2]], p[h[-1]]
                if (b[0] - a[0]) * (p[q, 1] - a[1]) - (b[1] - a[1]) * (p[q, 0] - a[0]) > 0:
                    break
                h.pop()
            h.append(int(q))
        return h

    return np.array(chain(order)[:-1] + chain(order[::-1])[:-1], np.int64)


def hull_perimeter(points: np.ndarray) -> float:
    """Perimeter of the 2-D convex hull: a tape measure's length."""
    p = np.asarray(points, np.float64)
    if len(p) < 3:
        return 0.0
    h = p[convex_hull(p)]
    return float(np.linalg.norm(np.roll(h, -1, axis=0) - h, axis=1).sum())


class BodyMeasurer:
    """Measurements of one SMPL-X gender model as a function of its betas."""

    def __init__(self, gender: str = "neutral", model_dir: Path | str = smplx_body.DEFAULT_MODEL_DIR):
        model, _ = smplx_body._load_model(str(model_dir), gender)
        self.gender = gender
        k = smplx_body.NUM_BETAS
        self._template = model.v_template.detach().numpy().astype(np.float64)              # (V, 3)
        self._dirs = model.shapedirs.detach().numpy().astype(np.float64)[:, :, :k]          # (V, 3, K)
        self._dirs_flat = self._dirs.reshape(-1, k)
        regressor = model.J_regressor.detach().numpy().astype(np.float64)[:55]               # (55, V)
        self._faces = model.faces.astype(np.int64)
        # Joints are linear in the betas: J(b) = J0 + Jd b.
        self._j0 = regressor @ self._template
        self._jd = np.einsum("jv,vck->jck", regressor, self._dirs)                         # (55, 3, K)
        names = smplx_body.JOINT_NAMES
        self._j = {n: names.index(n) for n in names}

        # Watertight mesh for the volume (eyeballs dropped, mouth closed).
        self._kept, self._clean_faces, self._loops = smplx_body._clean_topology(
            np.ascontiguousarray(self._faces).tobytes())

        rest = self._template
        midline = np.flatnonzero(np.abs(rest[:, 0]) < 1e-4)
        self._midline = midline
        # Torso edges for the cross sections: no end skinned mostly to the arm.
        weights = model.lbs_weights.detach().numpy().astype(np.float64)
        arm = weights[:, _ARM_JOINTS].sum(axis=1) > 0.5
        torso = self._faces[~arm[self._faces].any(axis=1)]
        edges = np.sort(np.concatenate([torso[:, [0, 1]], torso[:, [1, 2]], torso[:, [2, 0]]]), axis=1)
        self._torso_edges = np.unique(edges, axis=0)
        # Shape directions of the watertight mesh's vertices (mouth centres included).
        self._clean_dirs = np.concatenate(
            [self._dirs[self._kept]] + [self._dirs[loop].mean(axis=0, keepdims=True) for loop in self._loops])

        joints = self._j0
        y = lambda n: float(joints[self._j[n], 1])   # noqa: E731
        front = midline[rest[midline, 2] > joints[self._j["pelvis"], 2]]

        def front_anchor(height):
            return int(front[np.argmin(np.abs(rest[front, 1] - height))])

        def girth(height):
            return self._circumference(rest, height)[0]

        # Chest: the most forward torso point between spine2 and the collar (bust point).
        cand = np.flatnonzero(~arm & (rest[:, 1] > y("spine2")) & (rest[:, 1] < y("left_collar"))
                              & (np.abs(rest[:, 0]) < 0.25))
        self._chest_anchor = int(cand[np.argmax(rest[cand, 2])])
        # Waist: narrowest level between spine1 and spine2; hips: widest between crotch and pelvis.
        levels = np.linspace(y("spine1"), y("spine2"), 41)
        self._waist_anchor = front_anchor(levels[np.argmin([girth(h) for h in levels])])
        crotch = float(rest[midline, 1].min())
        levels = np.linspace(crotch + 0.02, y("pelvis"), 41)
        self._hip_anchor = front_anchor(levels[np.argmax([girth(h) for h in levels])])

        self.mean, jac = self.evaluate(np.zeros(k))
        # Spread of each measurement for betas ~ N(0, I), to linear order.
        self.spread = np.linalg.norm(jac, axis=1)

    # ── measuring ────────────────────────────────────────────────────────

    def vertices(self, betas) -> np.ndarray:
        return self._template + (self._dirs_flat @ self._betas(betas)).reshape(-1, 3)

    def joints(self, betas) -> np.ndarray:
        return self._j0 + self._jd @ self._betas(betas)

    @staticmethod
    def _betas(betas) -> np.ndarray:
        b = np.zeros(smplx_body.NUM_BETAS)
        if betas is not None:
            values = np.asarray(betas, np.float64)[:smplx_body.NUM_BETAS]
            b[:len(values)] = values
        return b

    def _circumference(self, v: np.ndarray, height: float, height_dir: np.ndarray | None = None):
        """Convex circumference of the torso cross section at ``y = height`` (metres).

        Returns ``(value, d value / d beta)``; the gradient (``None`` without
        ``height_dir`` = d height / d beta) holds the hull's corners on their
        edges: each corner is ``a + t (b - a)`` with ``t`` from the plane.
        """
        e = self._torso_edges
        ya, yb = v[e[:, 0], 1], v[e[:, 1], 1]
        cross = (ya - height) * (yb - height) < 0
        e, ya, yb = e[cross], ya[cross], yb[cross]
        if len(e) < 3:
            return 0.0, np.zeros(smplx_body.NUM_BETAS)
        t = (height - ya) / (yb - ya)
        va, vb = v[e[:, 0]], v[e[:, 1]]
        points = (va + t[:, None] * (vb - va))[:, [0, 2]]
        hull = convex_hull(points)
        p = points[hull]
        side = np.roll(p, -1, axis=0) - p
        length = np.linalg.norm(side, axis=1)
        value = float(length.sum())
        if height_dir is None:
            return value, None
        e, t, va, vb, ya, yb = e[hull], t[hull], va[hull], vb[hull], ya[hull], yb[hull]
        da, db = self._dirs[e[:, 0]], self._dirs[e[:, 1]]                     # (H, 3, K)
        dt = ((height_dir[None] - da[:, 1]) * (yb - ya)[:, None]
              - (height - ya)[:, None] * (db[:, 1] - da[:, 1])) / ((yb - ya) ** 2)[:, None]
        dp = (da + t[:, None, None] * (db - da) + (vb - va)[:, :, None] * dt[:, None, :])[:, [0, 2]]
        unit = side / np.maximum(length, 1e-12)[:, None]
        grad = np.einsum("hc,hck->k", unit, np.roll(dp, -1, axis=0) - dp)
        return value, grad

    def _volume(self, v: np.ndarray):
        """Enclosed volume (m^3) of the watertight mesh and its gradient over the betas."""
        vc = smplx_body._clean_vertices(v, self._kept, self._loops)
        f = self._clean_faces
        a, b, c = vc[f[:, 0]], vc[f[:, 1]], vc[f[:, 2]]
        signed = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0
        corner = np.concatenate([np.cross(b, c), np.cross(c, a), np.cross(a, b)])
        where = f.T.reshape(-1)
        g = np.stack([np.bincount(where, corner[:, i], len(vc)) for i in range(3)], axis=1)
        grad = np.einsum("vc,vck->k", g, self._clean_dirs) / 6.0
        return abs(signed), np.sign(signed) * grad

    def evaluate(self, betas):
        """All measurements (order of :data:`MEASURES`, cm and kg) and their
        exact derivatives over the betas, ``(len(MEASURES), NUM_BETAS)``."""
        v = self.vertices(betas)
        j = self.joints(betas)
        d, jd, idx = self._dirs, self._jd, self._j
        top, bottom = int(np.argmax(v[:, 1])), int(np.argmin(v[:, 1]))
        crotch = int(self._midline[np.argmin(v[self._midline, 1])])

        def segment(p, q):
            delta = j[idx[p]] - j[idx[q]]
            n = float(np.linalg.norm(delta))
            return n, (delta / n) @ (jd[idx[p]] - jd[idx[q]])

        arm = [segment(f"{s}_shoulder", f"{s}_elbow") for s in ("left", "right")]
        arm += [segment(f"{s}_elbow", f"{s}_wrist") for s in ("left", "right")]
        volume, volume_grad = self._volume(v)

        def girth(anchor):
            return self._circumference(v, float(v[anchor, 1]), d[anchor, 1])

        values = {
            "height": (v[top, 1] - v[bottom, 1], d[top, 1] - d[bottom, 1]),
            "weight": (volume * DENSITY / 100.0, volume_grad * DENSITY / 100.0),   # x 100 below
            "inseam": (v[crotch, 1] - v[bottom, 1], d[crotch, 1] - d[bottom, 1]),
            "arm": (0.5 * sum(a[0] for a in arm), 0.5 * sum(a[1] for a in arm)),
            "shoulders": segment("left_shoulder", "right_shoulder"),
            "chest": girth(self._chest_anchor),
            "waist": girth(self._waist_anchor),
            "hips": girth(self._hip_anchor),
        }
        return (np.array([float(values[k][0]) for k in KEYS]) * 100.0,
                np.stack([values[k][1] for k in KEYS]) * 100.0)

    def measure(self, betas) -> np.ndarray:
        """All measurements (order of :data:`MEASURES`), in cm and kg."""
        return self.evaluate(betas)[0]

    def measure_dict(self, betas) -> dict[str, float]:
        return dict(zip(KEYS, self.measure(betas).tolist()))

    def jacobian(self, betas) -> np.ndarray:
        """d measurement / d beta, ``(len(MEASURES), NUM_BETAS)``."""
        return self.evaluate(betas)[1]

    # ── solving ──────────────────────────────────────────────────────────

    def solve(self, targets: dict[str, float], weights: dict[str, float] | None = None,
              betas0=None, limit: float = 5.0, prior: float = 1e-3, iterations: int = 10):
        """Betas whose body has the ``targets`` measurements (cm / kg).

        ``weights``: per measurement (default 1; 0 = free).  Residuals count
        in cm and kg, so a weight of 1 trades 1 cm against ``prior`` x beta^2.
        Starts at ``betas0`` (default: the mean body) and keeps the betas
        within ``±limit``.  Returns ``(betas, measurements)``.
        """
        weights = weights or {}
        rows = [INDEX[k] for k in targets if weights.get(k, 1.0) > 0]
        b = np.clip(self._betas(betas0), -limit, limit)
        if not rows:
            return b, self.measure(b)
        t = np.array([targets[KEYS[i]] for i in rows], np.float64)
        w = np.sqrt(np.array([weights.get(KEYS[i], 1.0) for i in rows], np.float64))

        def cost(values, beta):
            r = w * (values[rows] - t)
            return float(r @ r + prior * beta @ beta)

        values, jac_all = self.evaluate(b)
        current = cost(values, b)
        damping = 1e-4
        for _ in range(iterations):
            jac = jac_all[rows] * w[:, None]
            r = w * (values[rows] - t)
            lhs = jac.T @ jac + prior * np.eye(len(b))
            rhs = -(jac.T @ r + prior * b)
            while True:
                step = np.linalg.solve(lhs + damping * np.diag(np.diag(lhs) + 1e-9), rhs)
                trial = np.clip(b + step, -limit, limit)
                trial_values, trial_jac = self.evaluate(trial)
                trial_cost = cost(trial_values, trial)
                if trial_cost <= current or damping > 1e6:
                    break
                damping *= 10.0
            if trial_cost > current:
                break
            moved = float(np.abs(trial - b).max())
            gain = current - trial_cost
            b, values, jac_all, current = trial, trial_values, trial_jac, trial_cost
            damping = max(damping / 10.0, 1e-7)
            if moved < 1e-4 or gain < 1e-6 * max(current, 1e-3):
                break
        return b, values


@lru_cache(maxsize=6)
def measurer(gender: str = "neutral", model_dir: str = str(smplx_body.DEFAULT_MODEL_DIR)) -> BodyMeasurer:
    return BodyMeasurer(gender, model_dir)


def measure(gender: str = "neutral", betas=None,
            model_dir: Path | str = smplx_body.DEFAULT_MODEL_DIR) -> dict[str, float]:
    """Measurements of one body, ``{key: value}`` in cm and kg."""
    return measurer(gender, str(model_dir)).measure_dict(betas)


def betas_for(gender: str, targets: dict[str, float], betas0=None,
              weights: dict[str, float] | None = None,
              model_dir: Path | str = smplx_body.DEFAULT_MODEL_DIR, **kw):
    """Betas for the given measurements; returns ``(betas, {key: reached value})``."""
    m = measurer(gender, str(model_dir))
    betas, values = m.solve(targets, weights, betas0, **kw)
    return betas, dict(zip(KEYS, values.tolist()))
