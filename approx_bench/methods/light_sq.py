"""Light-SQ: structure-aware superquadric abstraction (released pipeline).

Port of the released code of Wang et al., "Light-SQ: Structure-aware Shape
Abstraction with Superquadrics for Generated Meshes" (SIGGRAPH Asia 2025,
github.com/Tencent/Light-SQ, MIT): ``main_wo_coacd.py`` with
``SDFManager_wbrush``, ``BayesEPSOptimizer`` and ``SuperQuadrics``.

Pipeline (as released, without the CoACD stage):

1. SDF on an ``N^3`` grid of voxel centres in [-1, 1]^3, object scaled to
   [-0.9, 0.9]; truncation 1.2 voxels.  The default "eps" variant is the SDF of
   the surface dilated by one voxel and rescaled back to the object's size (the
   reference remeshes that level set with marching cubes; here the dilated SDF
   is evaluated directly, which closes the same gaps without remeshing).
2. Repeat until the largest region is smaller than ``min_area``: split the
   voxels with SDF < 0 into 6-connected regions (largest first).  For each:
   start a superquadric at the region's deepest voxel with the inscribed radius
   as size; classify it as main / connector / offcut from the voxels around it
   (original vs. already carved SDF and which main superquadric carved them);
   drop it if thinner than 0.5 / 1.0 / 1.5 voxels for its class.
3. Fit it with the robust EM of Marching-Primitives, but convergence and the
   axis/duality switching are only checked once the active band touches the
   outside (so a superquadric keeps growing until it reaches the surface);
   sigma^2 never drops below tau^2; up to 100 EM iterations, 5 solver steps.
4. Accept when it stays in its box, covers >= ``min_area`` inside voxels, at
   most 50 % of its volume is outside and no axis is shorter than a voxel.
   Accepted superquadrics *carve* the SDF (their interior becomes outside, and
   nearby interior distances are capped by the distance to the superquadric);
   rejected regions are removed.

Not released by the authors and therefore not included: the structure-aware
CoACD decomposition (block / regrow stages) and multiscale fitting.  The
bound-constrained TRF solver (``pytorch_minimize``) is replaced by the bounded
Levenberg-Marquardt shared with the Marching-Primitives port, and the lower
bound of the exponents is ``eps_min`` instead of 0.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from ..core.device import torch_device
from ..core.meshquery import MeshQuery
from ..core.primitives import PrimitiveSet, euler_zyx_to_matrix, matrix_to_quat
from .base import ApproxMethod, ApproxResult, Param, register
from .marching_primitives import (
    DT, _euler_zyx, _rotm2eul, bounded_lm, components, sq_radial_sdf,
)

OBJECT_SCALE = 0.9          # object spans [-0.9, 0.9] in the [-1, 1] grid


@register
class LightSQ(ApproxMethod):
    id = "light_sq"
    name = "Light-SQ"
    description = ("Structure-aware superquadrics: Marching-Primitives fitting that grows to the "
                   "surface, SDF carving and class-based pruning (released pipeline).")
    reference = "Wang et al., Light-SQ, SIGGRAPH Asia 2025 (github.com/Tencent/Light-SQ)"
    color = (52, 160, 196)

    @classmethod
    def params(cls) -> list[Param]:
        return [
            Param("grid_resolution", "Grid resolution", "int", 100, 24, 256),
            Param("sdf_variant", "SDF", "choice", "eps",
                  choices=[("eps", "eps (dilated, as released)"), ("raw", "raw")]),
            Param("min_area", "Min. region size", "int", 10, 1, 100000),
            Param("max_rounds", "Max. rounds", "int", 1000, 1, 100000,
                  tooltip="Safety limit; the reference loops until no region is large enough."),
            Param("padding", "ROI padding [voxels]", "int", 5, 0, 100, advanced=True),
            Param("max_iter", "EM iterations", "int", 100, 1, 1000, advanced=True),
            Param("max_opti_iter", "Solver steps per M-step", "int", 5, 1, 50, advanced=True),
            Param("w", "Outlier prior w", "float", 0.95, 0.5, 0.9999, decimals=4, advanced=True),
            Param("active_multiplier", "Active band [tau]", "float", 3.0, 1.0, 10.0, advanced=True),
            Param("max_out_rate", "Max. outside share", "float", 0.5, 0.0, 1.0, advanced=True),
            Param("max_switch", "Max. switches", "int", 2, 0, 10, advanced=True),
            Param("tolerance", "Absolute cost tolerance", "float", 1e-6, 0.0, 1.0, decimals=9,
                  advanced=True),
            Param("relative_tolerance", "Relative cost tolerance", "float", 1e-4, 0.0, 1.0,
                  decimals=7, advanced=True),
            Param("switch_tolerance", "Switch tolerance", "float", 0.1, 0.0, 1.0, advanced=True),
            Param("iter_min", "Min. iterations", "int", 2, 0, 100, advanced=True),
            Param("thin_main", "Thin limit main [voxels]", "float", 0.5, 0.0, 10.0, advanced=True),
            Param("thin_connector", "Thin limit connector [voxels]", "float", 1.0, 0.0, 10.0,
                  advanced=True),
            Param("thin_offcut", "Thin limit offcut [voxels]", "float", 1.5, 0.0, 10.0, advanced=True),
            Param("eps_min", "Min. exponent", "float", 0.05, 0.01, 1.0, advanced=True),
        ]

    # ── run ──────────────────────────────────────────────────────────────────
    def run(self, inp, params, ctx):
        t0 = time.perf_counter()
        self.p = params
        self.dev = dev = torch_device()
        N = self.N = int(params["grid_resolution"])
        dv = self.interval = 2.0 / N
        self.tau = 1.2 * dv

        # Grid in the reference frame (object in [-0.9, 0.9]); ours spans [-1, 1].
        ctx.progress(0.0, "Computing SDF grid")
        lo, hi = inp.mesh.bounds()
        center = 0.5 * (lo + hi)
        axis = np.linspace(-1 + dv / 2, 1 - dv / 2, N)
        g = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        query = MeshQuery(inp.mesh)
        to_ours = lambda pts: pts / OBJECT_SCALE + center  # noqa: E731
        if params["sdf_variant"] == "eps":
            extent = (hi - lo).max() * OBJECT_SCALE
            s = extent / (extent + 2 * dv)          # dilated shape rescaled to the same size
            sdf = s * (query.signed_distance(to_ours(g / s)) * OBJECT_SCALE - dv)
        else:
            sdf = query.signed_distance(to_ours(g)) * OBJECT_SCALE
        self.coords = torch.as_tensor(g, dtype=DT, device=dev)
        self.sdf_real = torch.as_tensor(sdf, dtype=DT, device=dev)
        self.sdf_trunc = self.sdf_real.clamp(-self.tau, self.tau)
        self.is_ori = torch.ones(N ** 3, dtype=torch.bool, device=dev)
        self.updated_by = torch.full((N ** 3,), -1, dtype=torch.long, device=dev)
        total_inside = int((self.sdf_real < 0).sum())
        ctx.check()

        rows, cats = [], []
        rounds = 0
        min_area = int(params["min_area"])
        thin = {1: float(params["thin_main"]), 2: float(params["thin_connector"]),
                3: float(params["thin_offcut"])}
        while rounds < int(params["max_rounds"]):
            rounds += 1
            regions = components((self.sdf_trunc < 0).view(N, N, N), connectivity=6)
            if not regions or len(regions[0]) < min_area:
                break
            for region in regions:
                ctx.check()
                # Earlier regions of this round may have removed some voxels.
                region = region[~torch.isnan(self.sdf_real[region])]
                if len(region) < min_area:
                    self._remove(region)
                    continue
                x0, box, cat, covered = self._init_region(region)
                if float(x0[2:5].min()) < thin[cat] * dv:
                    self._remove(covered)
                    continue
                x, stats = self._optimize(x0, box)
                if self._success(x, stats):
                    self._carve(x, stats["occ"], main_id=len(rows) if cat == 1 else -1)
                    rows.append(x.cpu().numpy())
                    cats.append(cat)
                    ctx.preview(self._result(rows, cats, center, t0))
                else:
                    self._remove(region)
                remaining = int(((self.sdf_real < 0) & ~torch.isnan(self.sdf_real)).sum())
                ctx.progress(1.0 - remaining / max(total_inside, 1),
                             f"Round {rounds}: {len(rows)} superquadrics")
        if not rows:
            raise RuntimeError("Light-SQ found no valid superquadric")
        result = self._result(rows, cats, center, t0)
        result.info.update(rounds=rounds, main=cats.count(1), connector=cats.count(2),
                           offcut=cats.count(3))
        return result

    # ── grid helpers ─────────────────────────────────────────────────────────
    def _ijk(self, idx):
        N = self.N
        return torch.stack([idx // (N * N), (idx // N) % N, idx % N], dim=1)

    def _flat(self, ijk):
        return ijk[:, 0] * self.N * self.N + ijk[:, 1] * self.N + ijk[:, 2]

    def _remove(self, idx):
        self.sdf_real[idx] = float("nan")
        self.sdf_trunc[idx] = float("nan")
        self.is_ori[idx] = False

    # ── one region ───────────────────────────────────────────────────────────
    def _init_region(self, region):
        """``SDFManager_wbrush.init_sq_for_region``."""
        N, pad, dv = self.N, int(self.p["padding"]), self.interval
        ijk = self._ijk(region)
        bmin = torch.clamp(ijk.min(0).values - pad, min=0)
        bmax = torch.clamp(ijk.max(0).values + 1 + pad, max=N - 1)   # regionprops bbox is exclusive
        r = [torch.arange(int(bmin[k]), int(bmax[k]) + 1, device=self.dev) for k in range(3)]
        gi, gj, gk = torch.meshgrid(*r, indexing="ij")
        roi = (gi * N * N + gj * N + gk).reshape(-1)
        lb_t = self.coords[self._flat(bmin[None])[0]]
        ub_t = self.coords[self._flat(bmax[None])[0]]
        deepest = region[torch.argmin(self.sdf_real[region])]
        c = self.coords[deepest]
        a = torch.minimum(torch.minimum(ub_t - c, c - lb_t),
                          self.sdf_real[deepest].abs().expand(3))
        # main / connector / offcut
        half = a + 3 * dv
        rc = self.coords[region]
        covered = region[((rc >= c - half) & (rc <= c + half)).all(dim=1)]
        if len(covered) and float(self.is_ori[covered].float().mean()) >= 0.8:
            cat = 1
        else:
            ids = self.updated_by[covered]
            cat = 2 if torch.unique(ids[ids != -1]).numel() >= 2 else 3
        x0 = torch.cat([torch.ones(2, dtype=DT, device=self.dev), a,
                        torch.zeros(3, dtype=DT, device=self.dev), c])
        box = dict(roi=roi, pts=self.coords[roi], lb_t=lb_t, ub_t=ub_t,
                   corners=torch.stack([torch.stack([lb_t[0] if i == 0 else ub_t[0],
                                                     lb_t[1] if j == 0 else ub_t[1],
                                                     lb_t[2] if k == 0 else ub_t[2]])
                                        for i in (0, 1) for j in (0, 1) for k in (0, 1)]))
        return x0, box, cat, covered

    def _inside_box(self, x, box) -> bool:
        R = _euler_zyx(x[5:8])
        t = x[8:11]
        ends = torch.stack([t + s * R[:, k] * x[2 + k] for k in range(3) for s in (-1, 1)])
        return bool((ends.min(0).values >= box["lb_t"] - self.tau).all()
                    and (ends.max(0).values <= box["ub_t"] + self.tau).all())

    def _scale_ub(self, x, box):
        R = _euler_zyx(x[5:8])
        return ((box["corners"] - x[8:11]) @ R).abs().mean(0)

    def _bounds(self, x, box):
        two_pi = 2 * math.pi
        eps_min = float(self.p["eps_min"])
        lb = torch.cat([torch.tensor([eps_min, eps_min], dtype=DT, device=self.dev),
                        torch.full((3,), self.interval / 2, dtype=DT, device=self.dev),
                        torch.full((3,), -two_pi, dtype=DT, device=self.dev), box["lb_t"]])
        ub = torch.cat([torch.tensor([2.0, 2.0], dtype=DT, device=self.dev), self._scale_ub(x, box),
                        torch.full((3,), two_pi, dtype=DT, device=self.dev), box["ub_t"]])
        return lb, ub

    def _weights(self, sdf_a, rad_a, sigma2):
        """``BayesEPSOptimizer.compute_va_weight`` (inlier mode '1')."""
        w = float(self.p["w"])
        const = (w / (1 - w)) * math.sqrt(2 * math.pi * sigma2)
        delta = rad_a.clamp(-self.tau, self.tau) - sdf_a
        p = torch.exp(-delta ** 2 / (2 * sigma2))
        return torch.where(sdf_a < 0, p / (const + p), torch.ones_like(p))

    def _optimize(self, x0, box):
        """``BayesEPSOptimizer.optimize_sq_by_cuda``."""
        p, tau = self.p, self.tau
        roi, pts = box["roi"], box["pts"]
        sdf_roi = self.sdf_trunc[roi]
        notnan = ~torch.isnan(sdf_roi)
        sigma2 = math.exp(tau) ** 2
        cost, switched = 0.0, 0
        x = x0.clone()
        for it in range(int(p["max_iter"])):
            if not self._inside_box(x, box):
                break
            with torch.no_grad():
                rad = sq_radial_sdf(x, pts)
            band = float(p["active_multiplier"]) * tau
            active = (rad < band) & (rad > -band) & notnan
            n_active = int(active.sum())
            if n_active < 12:
                break
            sdf_a, pts_a = sdf_roi[active], pts[active]
            weight = self._weights(sdf_a, rad[active], sigma2)
            lb, ub = self._bounds(x, box)
            if not bool((ub > lb).all()):
                break
            x_init = torch.minimum(torch.maximum(x, lb), ub)
            sw = torch.sqrt(weight)

            def residual(v, pts_a=pts_a, sdf_a=sdf_a, sw=sw):
                return (sq_radial_sdf(v, pts_a).clamp(-tau, tau) - sdf_a) * sw

            x_new, cost_sum = bounded_lm(residual, x_init, lb, ub, int(p["max_opti_iter"]))
            wsum = float(weight.sum())
            sigma2_new = tau ** 2 if wsum < 1e-10 else max(cost_sum / wsum, tau ** 2)
            cost_new = cost_sum / n_active
            rel = abs(cost_new - cost) / max(cost_new, 1e-30)
            boundary = bool((sdf_a > 0).any())
            if boundary:
                if (cost_new < float(p["tolerance"]) and it > 1) or (
                        rel < float(p["relative_tolerance"]) and cost_new >= cost
                        and switched >= int(p["max_switch"]) and it > int(p["iter_min"])):
                    x = x_new
                    break
            if (boundary and rel < float(p["switch_tolerance"]) and it > 0
                    and switched < int(p["max_switch"])):
                found = None
                scored = []
                for cand in self._switch_candidates(x_init):
                    with torch.no_grad():
                        c = float((residual(cand) ** 2).sum())
                    if math.isfinite(c):
                        scored.append((c, cand))
                scored.sort(key=lambda s: s[0])
                for _, cand in scored:
                    lb_c, ub_c = self._bounds(cand, box)
                    if not bool((ub_c > lb).all()):
                        continue
                    x_s, c_sum = bounded_lm(residual, torch.minimum(torch.maximum(cand, lb), ub_c),
                                            lb, ub_c, int(p["max_opti_iter"]))
                    if c_sum / n_active < min(cost_new, cost):
                        found = (x_s, c_sum)
                        break
                switched += 1
                if found is not None:
                    x, cost = found[0], found[1] / n_active
                    sigma2 = tau ** 2 if wsum < 1e-10 else max(found[1] / wsum, tau ** 2)
                else:
                    x, cost, sigma2 = x_new, cost_new, sigma2_new
            else:
                x, cost, sigma2 = x_new, cost_new, sigma2_new

        with torch.no_grad():
            occ = roi[sq_radial_sdf(x, pts) < 0]
        s = self.sdf_trunc[occ]
        stats = dict(occ=occ, valid=self._inside_box(x, box),
                     inside_all=int(((s <= 0) | torch.isnan(s)).sum()),
                     outside=int((s > 0).sum()), newly=int((s <= 0).sum()))
        return x, stats

    def _switch_candidates(self, x):
        """``SuperQuadrics.pop_switch_candidates``: axis mismatch + duality."""
        v = x.cpu().numpy()
        e1, e2, ax, ay, az = v[:5]
        t = v[8:11]
        R = euler_zyx_to_matrix(v[5:8])[0]
        out = [np.r_[e2, e1, ay, az, ax, _rotm2eul(R[:, [1, 2, 0]]), t],
               np.r_[e2, e1, az, ax, ay, _rotm2eul(R[:, [2, 0, 1]]), t]]
        rz = np.array([[math.cos(math.pi / 4), -math.sin(math.pi / 4), 0.0],
                       [math.sin(math.pi / 4), math.cos(math.pi / 4), 0.0], [0.0, 0.0, 1.0]])
        sq2 = math.sqrt(2)

        def blend(e):
            return (1 - sq2) * e + sq2 if e <= 1 else (sq2 / 2 - 1) * e + 2 - sq2 / 2

        if 0.8 < ay / ax < 1.2:
            a = (ax + ay) / 2
            out.append(np.r_[e1, 2 - e2, blend(e2) * a, blend(e2) * a, az, _rotm2eul(R @ rz), t])
        if 0.8 < az / ay < 1.2:
            a = (ay + az) / 2
            out.append(np.r_[e2, 2 - e1, blend(e1) * a, blend(e1) * a, ax,
                             _rotm2eul(R[:, [1, 2, 0]] @ rz), t])
        if 0.8 < ax / az < 1.2:
            a = (ax + az) / 2
            out.append(np.r_[e2, 2 - e1, blend(e1) * a, blend(e1) * a, ay,
                             _rotm2eul(R[:, [2, 0, 1]] @ rz), t])
        return [torch.as_tensor(c, dtype=DT, device=self.dev) for c in out]

    def _success(self, x, stats) -> bool:
        """``BayesEPSOptimizer.check_success``."""
        if not stats["valid"]:
            return False
        if stats["inside_all"] < int(self.p["min_area"]) or stats["newly"] <= 1:
            return False
        total = stats["inside_all"] + stats["outside"]
        rate = stats["outside"] / total if total else float("nan")
        if not rate <= float(self.p["max_out_rate"]):
            return False
        return bool((x[2:5] >= self.interval).all())

    def _carve(self, x, occ, main_id: int) -> None:
        """``SDFManager_wbrush.update_sdf_with_successful_sq``."""
        with torch.no_grad():
            covered = occ[self.sdf_trunc[occ] <= 0]
            self.sdf_real[covered] = -sq_radial_sdf(x, self.coords[covered])
            still = torch.nonzero(self.sdf_real < 0).squeeze(1)
            old = self.sdf_real[still]
            cand = -sq_radial_sdf(x, self.coords[still])
            self.sdf_real[still] = torch.maximum(old, cand)
            changed = still[cand > old]
            self.is_ori[covered] = False
            self.is_ori[changed] = False
            if main_id >= 0:
                self.updated_by[covered] = main_id
                self.updated_by[changed] = main_id
            self.sdf_trunc = self.sdf_real.clamp(-self.tau, self.tau)

    # ── result ───────────────────────────────────────────────────────────────
    @staticmethod
    def _result(rows, cats, center, t0) -> ApproxResult:
        x = np.asarray(rows, dtype=np.float64).reshape(-1, 11)
        R = euler_zyx_to_matrix(x[:, 5:8])
        prims = PrimitiveSet("superquadric", x[:, 8:11] / OBJECT_SCALE + center,
                             x[:, 2:5] / OBJECT_SCALE, matrix_to_quat(R), x[:, 0:2])
        return ApproxResult(primitives=prims, fit_time=time.perf_counter() - t0)
