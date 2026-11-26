"""Marching-Primitives: superquadric abstraction of a signed distance field.

Port of Liu, Wu, Ruan, Chirikjian, "Marching-Primitives: Shape Abstraction
from Signed Distance Function" (CVPR 2023), following the MATLAB reference
implementation ``MPS.m`` (github.com/ChirikjianLab/Marching-Primitives):

1. The truncated SDF (``tau = 1.2 * voxel``) is sampled on an ``N^3`` grid in
   which the object fills 80 % of the cube, as in the authors' preparation
   script.
2. Rounds: the voxels with ``sdf <= ratio^k * min(sdf)`` (``ratio = 3/5``, up to
   nine levels) are split into 26-connected regions.  One superquadric is fitted
   per region; a fit is rejected when more than 30 % of its interior is outside
   the object.  Fitted (or rejected) voxels are removed by setting them to NaN.
   The march stops when the level rises above ``-0.3 tau`` or after 50 rounds.
3. A region fit alternates an E-step (inlier probability of every voxel in a
   band of ``3 tau`` around the current surface; voxels outside the object are
   always inliers) with a weighted least-squares M-step on the truncated radial
   distance of the superquadric.  When the cost stagnates, the "switching" step
   tries axis-permuted and 45-degree dual candidates to escape local minima.
   If the result leaves its padded bounding box, the box grows and the fit
   restarts.

Differences to the reference: ``lsqnonlin`` (trust-region-reflective, two
iterations per call) is replaced by a bounded Levenberg-Marquardt with exact
forward-mode Jacobians, and the lower bound of the exponents is ``eps_min``
instead of 0 for numerical stability.  Regions of one round are fitted against
the same SDF snapshot (as with MATLAB's ``parfor``).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..core.device import torch_device
from ..core.meshquery import MeshQuery
from ..core.primitives import PrimitiveSet, euler_zyx_to_matrix, matrix_to_quat
from .base import ApproxMethod, ApproxResult, Param, register

DT = torch.float64


# ── superquadric radial distance (torch, differentiable) ─────────────────────

def _euler_zyx(a: torch.Tensor) -> torch.Tensor:
    cz, sz = torch.cos(a[0]), torch.sin(a[0])
    cy, sy = torch.cos(a[1]), torch.sin(a[1])
    cx, sx = torch.cos(a[2]), torch.sin(a[2])
    return torch.stack([
        torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx]),
        torch.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx]),
        torch.stack([-sy, cy * sx, cy * cx]),
    ])


def _rotm2eul(R: np.ndarray) -> np.ndarray:
    """Inverse of ``eul2rotm`` (ZYX)."""
    sy = -R[2, 0]
    if abs(sy) < 1.0 - 1e-9:
        y = math.asin(sy)
        z = math.atan2(R[1, 0], R[0, 0])
        x = math.atan2(R[2, 1], R[2, 2])
    else:                                   # gimbal lock
        y = math.copysign(math.pi / 2, sy)
        z = math.atan2(-R[0, 1], R[1, 1])
        x = 0.0
    return np.array([z, y, x])


def sq_radial_sdf(x: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """``d = |X| (1 - f(X)^(-e1/2))`` with ``X = R^T (p - t)`` (paper Eq. 2)."""
    e1, e2 = x[0], x[1]
    a = x[2:5]
    R = _euler_zyx(x[5:8])
    X = (pts - x[8:11]) @ R
    floor = a * 1e-7
    absolute = torch.maximum(X.abs(), floor)
    ln = torch.log(absolute) - torch.log(a)
    la = torch.logaddexp((2.0 / e2) * ln[:, 0], (2.0 / e2) * ln[:, 1]) * (e2 / e1)
    log_g = 0.5 * e1 * torch.logaddexp(la, (2.0 / e1) * ln[:, 2])
    r0 = torch.linalg.norm(absolute, dim=1)
    return r0 - torch.exp(torch.log(r0) - log_g)


# ── connected components (26-neighbourhood) on the GPU ───────────────────────

def _label_components(mask: torch.Tensor, connectivity: int = 26) -> torch.Tensor:
    """Max-label propagation; returns labels (0 = background).

    ``connectivity`` 26 (faces, edges, corners) or 6 (faces only)."""
    n = mask.numel()
    lab = torch.where(mask, torch.arange(1, n + 1, device=mask.device, dtype=DT).reshape(mask.shape),
                      torch.zeros((), dtype=DT, device=mask.device))
    lab = lab[None, None]
    m = mask[None, None]

    def grow(t):
        if connectivity == 26:
            return F.max_pool3d(t, 3, stride=1, padding=1)
        return torch.maximum(torch.maximum(
            F.max_pool3d(t, (3, 1, 1), stride=1, padding=(1, 0, 0)),
            F.max_pool3d(t, (1, 3, 1), stride=1, padding=(0, 1, 0))),
            F.max_pool3d(t, (1, 1, 3), stride=1, padding=(0, 0, 1)))

    it = 0
    while True:
        prev = lab
        for _ in range(8):
            lab = torch.where(m, grow(lab), lab)
        it += 8
        if torch.equal(prev, lab) or it > 50 * max(mask.shape):
            break
    return lab[0, 0].long()


def components(mask: torch.Tensor, connectivity: int = 26) -> list[torch.Tensor]:
    """Flat voxel indices of every connected component, largest first."""
    if not bool(mask.any()):
        return []
    labels = _label_components(mask, connectivity).view(-1)
    fg = torch.nonzero(labels > 0).squeeze(1)
    lab = labels[fg]
    order = torch.argsort(lab)
    fg, lab = fg[order], lab[order]
    _, counts = torch.unique_consecutive(lab, return_counts=True)
    parts = list(torch.split(fg, counts.tolist()))
    parts.sort(key=len, reverse=True)
    return parts


def bounded_lm(residual, x0: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor, iterations: int):
    """Bounded Levenberg-Marquardt (projected steps, exact forward-mode
    Jacobian).  Returns ``(x, sum of squared residuals)``."""
    x = torch.minimum(torch.maximum(x0, lb), ub)
    with torch.no_grad():
        r = residual(x)
    cost = float((r * r).sum())
    lam = 1e-3
    eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
    for _ in range(int(iterations)):
        J = torch.nan_to_num(torch.func.jacfwd(residual)(x))
        H = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(12):
            A = H + lam * torch.diag(torch.diag(H)) + 1e-12 * eye
            try:
                delta = torch.linalg.solve(A, -g)
            except RuntimeError:
                lam *= 10.0
                continue
            x_new = torch.minimum(torch.maximum(x + delta, lb), ub)
            with torch.no_grad():
                r_new = residual(x_new)
            c_new = float((r_new * r_new).sum())
            if math.isfinite(c_new) and c_new < cost:
                x, r, cost = x_new, r_new, c_new
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
    return x.detach(), cost


@register
class MarchingPrimitives(ApproxMethod):
    id = "marching_primitives"
    name = "Marching-Primitives"
    description = "Superquadrics marched out of the truncated SDF (no training)."
    reference = "Liu et al., Marching-Primitives, CVPR 2023 (arXiv:2303.13190)"
    color = (76, 175, 110)

    @classmethod
    def params(cls) -> list[Param]:
        return [
            Param("grid_resolution", "Grid resolution", "int", 100, 24, 256,
                  tooltip="SDF voxels per axis (paper/code default: 100)."),
            Param("truncation", "Truncation [voxels]", "float", 1.2, 0.5, 10.0, decimals=2),
            Param("max_division", "Max. rounds", "int", 50, 1, 500),
            Param("min_area", "Min. region size", "int", 0, 0, 100000,
                  tooltip="Voxels; 0 = ceil(N/20) as in the reference code."),
            Param("object_fill", "Object share of grid", "float", 0.8, 0.3, 0.98, decimals=2,
                  advanced=True),
            Param("scale_init_ratio", "Initial scale ratio", "float", 0.1, 0.01, 1.0, advanced=True),
            Param("w", "Inlier prior w (1-p0)", "float", 0.99, 0.5, 0.99999, decimals=5, advanced=True),
            Param("max_iter", "EM iterations", "int", 15, 1, 200, advanced=True),
            Param("max_opti_iter", "LM iterations per M-step", "int", 2, 1, 50, advanced=True),
            Param("active_multiplier", "Active band [tau]", "float", 3.0, 1.0, 10.0, advanced=True),
            Param("max_switch", "Max. switches", "int", 2, 0, 10, advanced=True),
            Param("level_ratio", "Level ratio", "float", 0.6, 0.1, 0.95, advanced=True),
            Param("outside_ratio", "Max. outside share", "float", 0.3, 0.0, 1.0, advanced=True),
            Param("terminate", "Stop level [tau]", "float", 0.3, 0.0, 1.0, advanced=True),
            Param("eps_min", "Min. exponent", "float", 0.05, 0.01, 1.0, advanced=True),
            Param("tolerance", "Absolute cost tolerance", "float", 1e-6, 0.0, 1.0, decimals=9,
                  advanced=True,
                  tooltip="Reference value 1e-6. Inside large compact regions the EM weights are "
                          "tiny, so this stops the fit after two iterations while the "
                          "superquadric is still small; 0 disables the early stop."),
            Param("relative_tolerance", "Relative cost tolerance", "float", 1e-4, 0.0, 1.0,
                  decimals=7, advanced=True),
            Param("switch_tolerance", "Switch tolerance", "float", 0.1, 0.0, 1.0, advanced=True),
            Param("iter_min", "Min. iterations", "int", 2, 0, 100, advanced=True),
        ]

    # ── run ──────────────────────────────────────────────────────────────────
    def run(self, inp, params, ctx):
        t0 = time.perf_counter()
        self.dev = torch_device()
        self.p = params
        N = int(params["grid_resolution"])
        lo, hi = inp.mesh.bounds()
        center = 0.5 * (lo + hi)
        half = 0.5 * float(np.max(hi - lo)) / float(params["object_fill"])
        self.lo = torch.as_tensor(center - half, dtype=DT, device=self.dev)
        self.interval = 2.0 * half / (N - 1)
        self.N = N
        self.tau = float(params["truncation"]) * self.interval
        self.pad = int(math.ceil(12.0 * self.tau / self.interval))
        self.min_area = int(params["min_area"]) or int(math.ceil(N / 20))
        self.nan_range = 0.5 * self.interval

        ctx.progress(0.0, "Computing SDF grid")
        axis = center[None, :] - half + np.arange(N)[:, None] * self.interval
        g = np.stack(np.meshgrid(axis[:, 0], axis[:, 1], axis[:, 2], indexing="ij"), -1)
        sdf_np = MeshQuery(inp.mesh).signed_distance(g.reshape(-1, 3)).reshape(N, N, N)
        sdf = torch.as_tensor(sdf_np, dtype=DT, device=self.dev).clamp(-self.tau, self.tau)
        total_inside = int((sdf < 0).sum())
        ctx.check()

        rows: list[np.ndarray] = []
        ratios = [float(params["level_ratio"]) ** k for k in range(9)]
        pointer, num_region, division = 0, 0, 1
        while division < int(params["max_division"]):
            ctx.check()
            if pointer != 0 and num_region != 0:
                pointer = 0
            valid = ~torch.isnan(sdf)
            if not bool(valid.any()):
                break
            threshold = ratios[pointer] * float(sdf[valid].min())
            if threshold > -self.tau * float(params["terminate"]):
                break
            regions = self._regions(sdf, threshold)
            num_region = len(regions)
            if num_region == 0:
                if pointer < len(ratios) - 1:
                    pointer += 1
                    continue
                break
            snapshot = sdf.clone()
            flat = sdf.view(-1)
            for i, region in enumerate(regions):
                ctx.check()
                x, accept, occ_idx, region_idx = self._fit_region(snapshot.view(-1), region)
                if accept:
                    rows.append(x)
                    flat[occ_idx] = float("nan")
                else:
                    flat[region_idx] = float("nan")
                done = 1.0 - int((sdf < 0).sum()) / max(total_inside, 1)
                ctx.progress(done, f"Round {division}: region {i + 1}/{num_region}, "
                                   f"{len(rows)} superquadrics")
            if rows:
                ctx.preview(self._result(rows, t0))
            division += 1

        if not rows:
            raise RuntimeError("Marching-Primitives found no valid superquadric")
        result = self._result(rows, t0)
        result.info.update(grid_resolution=N, truncation=self.tau, rounds=division - 1)
        return result

    # ── regions ──────────────────────────────────────────────────────────────
    def _regions(self, sdf: torch.Tensor, threshold: float) -> list[torch.Tensor]:
        mask = (sdf <= threshold) & ~torch.isnan(sdf)
        return [part for part in components(mask, 26) if len(part) >= self.min_area]

    def _ijk(self, flat_idx: torch.Tensor) -> torch.Tensor:
        N = self.N
        return torch.stack([flat_idx // (N * N), (flat_idx // N) % N, flat_idx % N], dim=1)

    def _world(self, ijk: torch.Tensor) -> torch.Tensor:
        return self.lo + ijk.to(DT) * self.interval

    def _box_indices(self, bmin, bmax) -> torch.Tensor:
        N = self.N
        r = [torch.arange(int(bmin[k]), int(bmax[k]) + 1, device=self.dev) for k in range(3)]
        i, j, k = torch.meshgrid(*r, indexing="ij")
        return (i * N * N + j * N + k).reshape(-1)

    # ── one region ───────────────────────────────────────────────────────────
    def _fit_region(self, sdf_flat: torch.Tensor, region: torch.Tensor):
        p = self.p
        ijk = self._ijk(region)
        bmin = torch.clamp(ijk.min(0).values - self.pad, min=0)
        bmax = torch.clamp(ijk.max(0).values + self.pad, max=self.N - 1)
        cen = ijk.to(DT).mean(0)
        nearest = torch.argmin(((ijk.to(DT) - cen) ** 2).sum(1))
        if not bool((ijk == torch.round(cen).long()).all(1).any()):
            cen = ijk[nearest].to(DT)
        centroid = self.lo + cen * self.interval
        side = (bmax - bmin).to(DT) * self.interval
        x_init = torch.cat([torch.ones(2, dtype=DT, device=self.dev),
                            float(p["scale_init_ratio"]) * side,
                            torch.zeros(3, dtype=DT, device=self.dev), centroid])
        x = x_init
        for _ in range(20):
            roi = self._box_indices(bmin, bmax)
            pts = self._world(self._ijk(roi))
            sdf_roi = sdf_flat[roi]
            t_lb = self._world(bmin[None])[0]
            t_ub = self._world(bmax[None])[0]
            x, valid = self._fit_superquadric(sdf_roi, pts, x_init, t_lb, t_ub)
            if valid.all():
                break
            low_bad, high_bad = ~valid[:3], ~valid[3:]
            if bool((low_bad & (bmin == 0)).any() or (high_bad & (bmax == self.N - 1)).any()):
                break
            bmin = torch.where(low_bad, torch.clamp(bmin - self.pad, min=0), bmin)
            bmax = torch.where(high_bad, torch.clamp(bmax + self.pad, max=self.N - 1), bmax)

        with torch.no_grad():
            d_occ = sq_radial_sdf(x, pts)
        occ = d_occ < self.nan_range
        s_in = sdf_roi[d_occ <= 0]
        num1 = int(((s_in <= 0) | torch.isnan(s_in)).sum())
        num2 = int((s_in > 0).sum())
        num3 = int((s_in <= 0).sum())
        outside_share = num2 / max(num1 + num2, 1)
        accept = not (outside_share > float(p["outside_ratio"]) or num1 < self.min_area or num3 <= 1)
        occ_idx = roi[occ & (sdf_roi <= 0)]
        return x.detach().cpu().numpy(), accept, occ_idx, region

    def _bounds(self, x, corners, t_lb, t_ub):
        eps_min = float(self.p["eps_min"])
        R = _euler_zyx(x[5:8])
        limit = ((corners - x[8:11]) @ R).abs().mean(0)
        limit = torch.maximum(limit, torch.full_like(limit, self.tau * 1.001))
        two_pi = 2.0 * math.pi
        lb = torch.cat([torch.tensor([eps_min, eps_min], dtype=DT, device=self.dev),
                        torch.full((3,), self.tau, dtype=DT, device=self.dev),
                        torch.full((3,), -two_pi, dtype=DT, device=self.dev), t_lb])
        ub = torch.cat([torch.tensor([2.0, 2.0], dtype=DT, device=self.dev), limit,
                        torch.full((3,), two_pi, dtype=DT, device=self.dev), t_ub])
        return lb, ub

    def _fit_superquadric(self, sdf_roi, pts, x_init, t_lb, t_ub):
        p = self.p
        tau = self.tau
        corners = torch.stack([torch.stack([t_lb[0] if a == 0 else t_ub[0],
                                            t_lb[1] if b == 0 else t_ub[1],
                                            t_lb[2] if c == 0 else t_ub[2]])
                               for a in (0, 1) for b in (0, 1) for c in (0, 1)])
        sigma2 = math.exp(tau) ** 2           # as in the reference code
        cost = 0.0
        switched = 0
        x = x_init.clone()
        notnan = ~torch.isnan(sdf_roi)
        for it in range(1, int(p["max_iter"]) + 1):
            lb, ub = self._bounds(x, corners, t_lb, t_ub)
            x = torch.minimum(torch.maximum(x, lb), ub)
            with torch.no_grad():
                d = sq_radial_sdf(x, pts)
            active = (d.abs() < float(p["active_multiplier"]) * tau) & notnan
            if int(active.sum()) < 12:
                break
            sdf_a, pts_a = sdf_roi[active], pts[active]
            weight = self._inlier_weight(sdf_a, d[active].clamp(-tau, tau), sigma2)
            x_n, cost_sum = self._lm(x, pts_a, sdf_a, weight, lb, ub)
            sigma2_n = cost_sum / float(weight.sum())
            cost_n = cost_sum / len(sdf_a)
            rel = abs(cost - cost_n) / max(cost_n, 1e-30)
            if (cost_n < float(p["tolerance"]) and it > 1) or (
                    rel < float(p["relative_tolerance"]) and switched >= int(p["max_switch"])
                    and it > int(p["iter_min"])):
                x = x_n
                break
            if rel < float(p["switch_tolerance"]) and it != 1 and switched < int(p["max_switch"]):
                x_s, cost_s, ok = self._switch(x, pts_a, sdf_a, weight, corners, t_lb, t_ub,
                                               min(cost_n, cost))
                if ok:
                    x, cost, sigma2 = x_s, cost_s, cost_s * len(sdf_a) / float(weight.sum())
                else:
                    x, cost, sigma2 = x_n, cost_n, sigma2_n
                switched += 1
            else:
                x, cost, sigma2 = x_n, cost_n, sigma2_n
            if not bool(self._valid(x, t_lb, t_ub).all()):
                break
        return x, self._valid(x, t_lb, t_ub)

    def _valid(self, x, t_lb, t_ub) -> torch.Tensor:
        R = _euler_zyx(x[5:8])
        t = x[8:11]
        pts = torch.cat([t - R[:, k] * x[2 + k] for k in range(3)] +
                        [t + R[:, k] * x[2 + k] for k in range(3)]).reshape(6, 3)
        return torch.cat([pts.min(0).values >= t_lb - self.tau,
                          pts.max(0).values <= t_ub + self.tau])

    def _inlier_weight(self, sdf_a, d_clamped, sigma2):
        w = float(self.p["w"])
        sigma2 = max(float(sigma2), 1e-30)
        c_w = w / ((1.0 - w) * (2.0 * math.pi * sigma2) ** -0.5 * self.tau)
        e = torch.exp(-((d_clamped - sdf_a) ** 2) / (2.0 * sigma2))
        weight = e / (e + c_w)
        return torch.where(sdf_a < 0, weight, torch.ones_like(weight))

    def _cost(self, x, pts, sdf, weight) -> float:
        with torch.no_grad():
            r = sq_radial_sdf(x, pts).clamp(-self.tau, self.tau) - sdf
            return float((weight * r * r).sum())

    def _lm(self, x0, pts, sdf, weight, lb, ub):
        """Bounded Levenberg-Marquardt on sqrt(w) * (clamp(d) - sdf)."""
        tau = self.tau
        sw = torch.sqrt(weight)

        def residual(x):
            return (sq_radial_sdf(x, pts).clamp(-tau, tau) - sdf) * sw

        return bounded_lm(residual, x0, lb, ub, int(self.p["max_opti_iter"]))

    def _switch(self, x, pts, sdf, weight, corners, t_lb, t_ub, best):
        """Axis-mismatch and duality candidates of the reference ``MPS.m``."""
        xn = x.detach().cpu().numpy()
        e1, e2, a1, a2, a3 = xn[:5]
        t = xn[8:11]
        axis0 = euler_zyx_to_matrix(xn[5:8])[0]
        axis1 = np.roll(axis0, 2, axis=1)          # circshift(axis_0, [0, 2])
        axis2 = np.roll(axis0, 1, axis=1)          # circshift(axis_0, [0, 1])
        cands = [
            np.r_[e2, e1, a2, a3, a1, _rotm2eul(axis1), t],
            np.r_[e2, e1, a3, a1, a2, _rotm2eul(axis2), t],
        ]
        c45, s45 = math.cos(math.pi / 4), math.sin(math.pi / 4)
        rotz = np.array([[c45, -s45, 0.0], [s45, c45, 0.0], [0.0, 0.0, 1.0]])

        def blend(e, m):
            if e <= 1:
                return ((1 - math.sqrt(2)) * e + math.sqrt(2)) * m
            return ((math.sqrt(2) / 2 - 1) * e + 2 - math.sqrt(2) / 2) * m

        ratio = np.array([a2 / a1, a3 / a2, a1 / a3])
        if 0.8 < ratio[0] < 1.2:
            s = blend(e2, min(a1, a2))
            cands.append(np.r_[e1, 2 - e2, s, s, a3, _rotm2eul(axis0 @ rotz), t])
        if 0.8 < ratio[1] < 1.2:
            s = blend(e1, min(a2, a3))
            cands.append(np.r_[e2, 2 - e1, s, s, a1, _rotm2eul(axis1 @ rotz), t])
        if 0.8 < ratio[2] < 1.2:
            s = blend(e1, min(a3, a1))
            cands.append(np.r_[e2, 2 - e1, s, s, a2, _rotm2eul(axis2 @ rotz), t])

        scored = []
        for cand in cands:
            xc = torch.as_tensor(cand, dtype=DT, device=self.dev)
            cost = self._cost(xc, pts, sdf, weight)
            if math.isfinite(cost):
                scored.append((cost, xc))
        scored.sort(key=lambda s: s[0])
        n = len(sdf)
        for _, xc in scored:
            lb, ub = self._bounds(xc, corners, t_lb, t_ub)
            x_s, cost_s = self._lm(xc, pts, sdf, weight, lb, ub)
            if cost_s / n < best:
                return x_s, cost_s / n, True
        return x, best, False

    # ── result ───────────────────────────────────────────────────────────────
    @staticmethod
    def _result(rows, t0) -> ApproxResult:
        x = np.asarray(rows, dtype=np.float64).reshape(-1, 11)
        R = euler_zyx_to_matrix(x[:, 5:8])
        prims = PrimitiveSet("superquadric", x[:, 8:11], x[:, 2:5], matrix_to_quat(R), x[:, 0:2])
        return ApproxResult(primitives=prims, fit_time=time.perf_counter() - t0)
