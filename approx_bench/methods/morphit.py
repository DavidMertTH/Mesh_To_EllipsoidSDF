"""MorphIt: spherical approximation by gradient-based optimization.

Re-implementation of Nechyporenko, Zhang, Campbell, Roncone, "MorphIt: Flexible
Spherical Approximation of Robot Morphology for Representation-driven
Adaptation" (arXiv:2507.14061).  Where paper and the official code
(github.com/HIRO-group/MorphIt-1) differ, the code is followed, because it is
what produces the published results:

* radii are ``softplus(raw)``; centres start on a voxel grid inside the mesh,
  radii log-normally around ``(3V / 4N pi)^(1/3)`` with the total volume kept;
* loss = the paper's six terms (coverage, overlap, boundary, surface,
  containment, SQEM) plus the code's Hausdorff and mesh-containment terms, with
  the code's preset weights (the paper's weights are selectable too);
* Adam (centres 0.002, raw radii 0.005), gradient clipping 1.0 / 0.5, centres
  outside the tangent plane of their nearest surface sample moved back
  along its normal after every step;
* density control every 160 iterations: spheres with the lowest marginal value
  (and degenerate ones) are replaced by spheres in the worst-covered interior
  regions; the replaced share starts at 40 % and cools by 0.85 per pass;
* spheres whose centre ends outside the mesh are removed at the end.

All distances are computed in a working frame in which the bounding-box
diagonal equals ``working_scale`` (MorphIt's learning rates and weights are
absolute values tuned for robot links of roughly that size).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..core.device import torch_device
from ..core.mesh import TriMesh
from ..core.meshquery import MeshQuery
from ..core.primitives import PrimitiveSet
from ..core.sampling import sample_box, sample_surface
from .base import ApproxMethod, ApproxResult, Param, register

WEIGHT_KEYS = ("coverage", "overlap", "boundary", "surface", "containment", "sqem",
               "hausdorff", "mesh_containment")

# Code (config.py LOSS_WEIGHT_CONFIGS) and paper (Table 1) presets.
PRESETS = {
    "B": dict(coverage=1500, containment=10, boundary=1, surface=50, overlap=0.3, sqem=3000,
              hausdorff=0, mesh_containment=10),
    "V": dict(coverage=5000, containment=1, boundary=1, surface=0.1, overlap=0.1, sqem=10,
              hausdorff=0, mesh_containment=100),
    "S": dict(coverage=0.01, containment=1, boundary=1000, surface=10, overlap=0.01, sqem=1000,
              hausdorff=10, mesh_containment=500),
    "B-paper": dict(coverage=100, containment=5, boundary=5, surface=5, overlap=1, sqem=800,
                    hausdorff=0, mesh_containment=0),
    "V-paper": dict(coverage=4000, containment=50, boundary=10, surface=0.1, overlap=0.1, sqem=100,
                    hausdorff=0, mesh_containment=0),
    "S-paper": dict(coverage=0.01, containment=1, boundary=5000, surface=100, overlap=0.01,
                    sqem=1000, hausdorff=0, mesh_containment=0),
}
PRESET_LABELS = [
    ("B", "MorphIt-B (balanced)"), ("V", "MorphIt-V (volume)"), ("S", "MorphIt-S (surface)"),
    ("B-paper", "MorphIt-B, paper weights"), ("V-paper", "MorphIt-V, paper weights"),
    ("S-paper", "MorphIt-S, paper weights"),
]


def _inverse_softplus(r: torch.Tensor) -> torch.Tensor:
    return r + torch.log(-torch.expm1(-r))


@register
class MorphIt(ApproxMethod):
    id = "morphit"
    name = "MorphIt"
    description = "Sphere set optimized with MorphIt's losses and density control."
    reference = "Nechyporenko et al., MorphIt, arXiv:2507.14061 (2025)"
    color = (230, 126, 64)

    @classmethod
    def params(cls) -> list[Param]:
        w = PRESETS["B"]
        p = [
            Param("preset", "Preset", "choice", "B", choices=PRESET_LABELS,
                  tooltip="Loss weights. B/V/S use the official code's values."),
            Param("num_spheres", "Spheres", "int", 25, 1, 2000,
                  tooltip="Number of spheres (the code's default is 25)."),
            Param("iterations", "Iterations", "int", 300, 10, 100000),
            Param("density_control", "Density control", "bool", True),
            Param("n_inside", "Interior samples", "int", 5000, 500, 200000, advanced=True),
            Param("n_surface", "Surface samples", "int", 5000, 500, 200000, advanced=True),
            Param("lr_centers", "LR centres", "float", 0.002, 1e-6, 1.0, decimals=5, advanced=True),
            Param("lr_radii", "LR radii", "float", 0.005, 1e-6, 1.0, decimals=5, advanced=True),
            Param("dc_interval", "Density-control interval", "int", 160, 10, 100000, advanced=True),
            Param("dc_temperature", "Initial replace share", "float", 0.4, 0.0, 0.95, advanced=True),
            Param("dc_cooling", "Cooling factor", "float", 0.85, 0.1, 1.0, advanced=True),
            Param("working_scale", "Working diagonal", "float", 1.0, 0.01, 100.0, advanced=True,
                  tooltip="Bounding-box diagonal of the frame MorphIt runs in (weights and "
                          "learning rates are absolute)."),
            Param("seed", "Seed", "int", 0, 0, 2**31 - 1, advanced=True),
        ]
        for k in WEIGHT_KEYS:
            p.append(Param(f"w_{k}", f"Weight {k}", "float", float(w[k]), 0.0, 1e7,
                           decimals=4, advanced=True))
        return p

    def param_updates(self, key: str, values: dict) -> dict:
        if key == "preset" and values.get("preset") in PRESETS:
            return {f"w_{k}": float(v) for k, v in PRESETS[values["preset"]].items()}
        return {}

    # ── run ──────────────────────────────────────────────────────────────────
    def run(self, inp, params, ctx):
        t0 = time.perf_counter()
        dev = torch_device()
        seed = int(params["seed"])
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        w = {k: float(params[f"w_{k}"]) for k in WEIGHT_KEYS}

        # Working frame: same centre as the normalized mesh, diagonal = working_scale.
        k_scale = float(params["working_scale"]) / max(inp.diagonal, 1e-12)
        mesh = TriMesh(inp.mesh.vertices * k_scale, inp.mesh.faces)
        scale = mesh.diagonal()
        query = MeshQuery(mesh)
        ctx.progress(0.0, "Sampling")

        surf, fidx = sample_surface(mesh, int(params["n_surface"]), rng)
        normals = mesh.face_normals()[fidx]
        inside, volume = self._interior_samples(mesh, query, int(params["n_inside"]), rng)
        if len(inside) < 10:
            raise RuntimeError("Could not sample the interior (is the mesh closed?)")
        ctx.check()

        n = int(params["num_spheres"])
        centers0, radii0 = self._initialize(mesh, query, inside, volume, n, rng)
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
        P_in, Q, Nq = T(inside), T(surf), T(normals)
        c = T(centers0).requires_grad_(True)
        raw = _inverse_softplus(T(radii0)).requires_grad_(True)
        lr_c, lr_r = float(params["lr_centers"]), float(params["lr_radii"])
        opt = torch.optim.Adam([{"params": [c], "lr": lr_c}, {"params": [raw], "lr": lr_r}])

        iterations = int(params["iterations"])
        interval = int(params["dc_interval"])
        temperature = float(params["dc_temperature"])
        last_dc = 0
        parts = {}
        for it in range(iterations):
            ctx.check()
            loss, parts = self._loss(c, F.softplus(raw), P_in, Q, Nq, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([c], 1.0)
            torch.nn.utils.clip_grad_norm_([raw], 0.5)
            opt.step()
            self._project_inside(c, Q, Nq, scale)

            # Trigger as in the code's DensityController with patience 1: the
            # plateau test always passes, so it fires every `interval` steps.
            if params["density_control"] and it - last_dc >= interval and c.shape[0] > 1:
                c, raw = self._density_control(c, raw, P_in, Q, Nq, w, query, scale,
                                               temperature, lr_c, n)
                temperature = max(0.04, temperature * float(params["dc_cooling"]))
                opt = torch.optim.Adam([{"params": [c], "lr": lr_c}, {"params": [raw], "lr": lr_r}])
                last_dc = it
                ctx.log(f"MorphIt: density control at iteration {it}")

            if it % 5 == 0 or it == iterations - 1:
                ctx.progress((it + 1) / iterations, f"Iteration {it + 1}/{iterations}  "
                                                    f"loss {float(loss.detach()):.4g}")
                ctx.preview(self._result(c, raw, k_scale, t0, parts))

        # Final prune: spheres whose centre is outside the mesh.
        with torch.no_grad():
            inside_mask = torch.as_tensor(query.contains(c.detach().cpu().numpy()), device=dev)
            if inside_mask.any():
                c = c[inside_mask].detach()
                raw = raw[inside_mask].detach()
        result = self._result(c, raw, k_scale, t0, parts)
        result.info["final_loss"] = float(loss.detach())
        return result

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _interior_samples(mesh, query, n, rng):
        lo, hi = mesh.bounds()
        kept, drawn, hits = [], 0, 0
        for _ in range(60):
            pts = sample_box(lo, hi, max(4 * n, 20000), rng)
            ins = query.contains(pts)
            drawn += len(pts)
            hits += int(ins.sum())
            kept.append(pts[ins])
            if sum(len(k) for k in kept) >= n:
                break
        inside = np.concatenate(kept)[:n]
        volume = float(np.prod(hi - lo)) * hits / max(drawn, 1)
        return inside, volume

    @staticmethod
    def _initialize(mesh, query, inside, volume, n, rng):
        lo, hi = mesh.bounds()
        lo, hi = lo.astype(np.float64), hi.astype(np.float64)
        extent = hi - lo
        scale = float(np.linalg.norm(extent))
        # Voxel-grid seeding (morphit.py _voxel_sample_centers): cell size
        # (V/N)^(1/3), shrunk by 0.75 until N cell centres lie inside.
        s = min(max((volume / max(n, 1)) ** (1.0 / 3.0), scale * 1e-3), scale)
        cand = np.zeros((0, 3), np.float32)
        for _ in range(10):
            counts = np.maximum(1, np.ceil(extent / s - 1e-9).astype(int))
            axes = [lo[i] + (np.arange(counts[i]) + 0.5) * s for i in range(3)]
            g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
            cand = g[query.contains(g)]
            if len(cand) >= n:
                break
            s *= 0.75
        if len(cand) < n:
            cand = inside
        centers = cand[rng.choice(len(cand), size=n, replace=len(cand) < n)]
        r_bar = (3.0 * volume / (4.0 * n * math.pi)) ** (1.0 / 3.0)
        radii = rng.lognormal(0.0, 0.1, n) * r_bar
        radii *= ((n * r_bar ** 3) / np.sum(radii ** 3)) ** (1.0 / 3.0)
        return centers.astype(np.float32), radii.astype(np.float32)

    @staticmethod
    def _loss(c, r, P_in, Q, Nq, w):
        n = c.shape[0]
        d_in = torch.cdist(P_in, c) - r[None]
        min_in = d_in.min(dim=1).values
        d_s = torch.cdist(Q, c) - r[None]
        min_s, idx_s = d_s.min(dim=1)
        cc = torch.cdist(c, c)
        mask = ~torch.eye(n, dtype=torch.bool, device=c.device)
        parts = {
            "coverage": F.relu(min_in).mean(),
            # Every (sample, sphere) pair that engulfs a surface sample counts.
            "boundary": F.relu(-d_s).mean(),
            "surface": min_s.abs().mean(),
            "overlap": (F.relu(r[:, None] + r[None, :] - cc) * mask).sum() / (n * n),
            "containment": ((F.relu(r[None, :] - (cc + r[:, None])) ** 2) * mask).sum() / (n * n),
            "sqem": ((((Q - c[idx_s]) * Nq).sum(dim=1) - r[idx_s]) ** 2).mean(),
        }
        if w["hausdorff"] > 0:
            k = max(1, int(0.15 * len(min_s)))
            parts["hausdorff"] = (torch.topk(F.relu(min_s), k).values ** 2).mean()
        if w["mesh_containment"] > 0:
            with torch.no_grad():
                nearest = torch.cdist(c, Q).argmin(dim=1)
            sd = ((c - Q[nearest]) * Nq[nearest]).sum(dim=1)
            parts["mesh_containment"] = (F.relu(sd) ** 2).mean()
        loss = sum(w[k] * v for k, v in parts.items())
        return loss, {k: float(v.detach()) for k, v in parts.items()}

    @staticmethod
    def _project_inside(c, Q, Nq, scale):
        """Code's per-step projection (training.py): a centre on the outer
        side of its nearest surface sample's tangent plane is moved along
        that normal to 1e-4 * scale inside the plane."""
        with torch.no_grad():
            nearest = torch.cdist(c, Q).argmin(dim=1)
            n_near = Nq[nearest]
            sd = ((c - Q[nearest]) * n_near).sum(dim=1)
            outside = sd > 0
            if outside.any():
                delta = (sd + 1e-4 * scale)[:, None] * n_near
                c.data = torch.where(outside[:, None], c - delta, c)

    def _density_control(self, c, raw, P_in, Q, Nq, w, query, scale, temperature, lr_c, target):
        dev = c.device
        with torch.no_grad():
            r = F.softplus(raw)
            n = c.shape[0]
            outside = ~torch.as_tensor(query.contains(c.cpu().numpy()), device=dev)
            bad = outside | (r < 1e-3 * scale)
            k = max(max(1, int(target * temperature)), int(bad.sum()))
            k = min(k, target - 1, n - 1)
            if k <= 0:
                return c, raw
            # Marginal value: how much worse the second-closest sphere would be.
            value = torch.zeros(n, device=dev)
            for pts, weight in ((P_in, w["coverage"]),
                                (Q, w["surface"] + w["boundary"] + w["sqem"])):
                d = torch.cdist(pts, c) - r[None]
                top = torch.topk(d, 2, dim=1, largest=False)
                gap = top.values[:, 1] - top.values[:, 0]
                value.index_add_(0, top.indices[:, 0], weight * gap)
            value[bad] = -float("inf")
            keep = torch.argsort(value, descending=True)[: n - k]
            c_keep, r_keep = c[keep].clone(), r[keep].clone()
            med = float(r_keep.median())
            gaps = (torch.cdist(P_in, c_keep) - r_keep[None]).min(dim=1).values
            new_c, new_r = [], []
            for _ in range(k):
                i = int(torch.argmax(gaps))
                rad = min(max(float(gaps[i]), med), 1.5 * med, 0.3 * scale)
                p = P_in[i]
                new_c.append(p.clone())
                new_r.append(rad)
                gaps = torch.minimum(gaps, torch.linalg.norm(P_in - p, dim=1) - rad)
            c_new = torch.stack(new_c)
            raw_new = _inverse_softplus(torch.tensor(new_r, device=dev, dtype=torch.float32))
            raw_keep = raw[keep].clone()
        # Warm-up: ten Adam steps on the new spheres only (lr 5x / 2.5x the
        # centre learning rate, as in density_control.py).
        c_new.requires_grad_(True)
        raw_new.requires_grad_(True)
        warm = torch.optim.Adam([{"params": [c_new], "lr": 5 * lr_c},
                                 {"params": [raw_new], "lr": 2.5 * lr_c}])
        for _ in range(10):
            loss, _ = self._loss(torch.cat([c_keep, c_new]),
                                 torch.cat([F.softplus(raw_keep), F.softplus(raw_new)]),
                                 P_in, Q, Nq, w)
            warm.zero_grad(set_to_none=True)
            loss.backward()
            warm.step()
        c_all = torch.cat([c_keep, c_new.detach()]).requires_grad_(True)
        raw_all = torch.cat([raw_keep, raw_new.detach()]).requires_grad_(True)
        return c_all, raw_all

    @staticmethod
    def _result(c, raw, k_scale, t0, parts) -> ApproxResult:
        with torch.no_grad():
            centers = c.detach().cpu().numpy() / k_scale
            radii = F.softplus(raw.detach()).cpu().numpy() / k_scale
        return ApproxResult(primitives=PrimitiveSet.spheres(centers, radii),
                            fit_time=time.perf_counter() - t0,
                            info={f"loss_{k}": v for k, v in parts.items()})
