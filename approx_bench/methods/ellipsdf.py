"""EllipSDF, the reference method, fitted in a separate process.

The fit runs ``bridge/ellipsdf_fit.py`` with the same Python interpreter.  A
subprocess is needed because Warp's autodiff tape is process-global, and it
keeps a crash of the fit from taking the comparison app down.  The bridge
reads the user's EllipSDF settings (``panel_settings.json``,
``app_settings.json``) so the result matches a fit started in the EllipSDF
window; the most important values can be overridden per column here.
"""

from __future__ import annotations

import base64
import json
import time

import numpy as np

from ..core.primitives import PrimitiveSet
from ..paths import PACKAGE_DIR, REPO_DIR
from ._bridge import run_bridge
from .base import ApproxMethod, ApproxResult, Param, register

BRIDGE = PACKAGE_DIR / "bridge" / "ellipsdf_fit.py"
SHAPES = [("ellipsoid", "Ellipsoid"), ("superquadric", "Superquadric"), ("sphere", "Sphere")]


def _panel() -> dict:
    try:
        data = json.loads((REPO_DIR / "panel_settings.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _app_settings() -> dict:
    try:
        data = json.loads((REPO_DIR / "app_settings.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def unpack(message: dict) -> PrimitiveSet:
    n, k = int(message["n"]), int(message["k"])
    flat = np.frombuffer(base64.b64decode(message["data"]), dtype=np.float32)
    data = flat.reshape(n, 10 + k) if n else np.zeros((0, 10 + k), np.float32)
    kind = "superquadric" if k >= 2 else "ellipsoid"
    eps = data[:, 10:12] if k >= 2 else None
    return PrimitiveSet(kind, data[:, 0:3], data[:, 3:6], data[:, 6:10], eps)


@register
class EllipSDF(ApproxMethod):
    id = "ellipsdf"
    name = "EllipSDF"
    description = "Reference: EllipSDF primitive fit (headless, with your app settings)."
    reference = "EllipSDF (this repository)"
    color = (120, 110, 255)

    @classmethod
    def params(cls) -> list[Param]:
        panel = _panel()
        shared = panel.get("shared", {})
        shape = panel.get("shape", "ellipsoid")
        if shape not in [s[0] for s in SHAPES]:
            shape = "ellipsoid"
        cfg = panel.get("shapes", {}).get(shape, {})
        return [
            Param("primitive_shape", "Primitive", "choice", shape, choices=SHAPES),
            Param("num_primitives", "Initial primitives", "int", int(shared.get("num_ellipsoids", 60)),
                  1, 5000),
            Param("max_primitives", "Max. primitives", "int", int(shared.get("max_ellipsoids", 180)),
                  1, 5000, tooltip="Upper limit for SuperFit densification."),
            Param("num_steps", "Steps", "int", int(shared.get("max_steps", 5000)), 10, 200000),
            Param("sdf_grid_n", "SDF grid n", "int", int(shared.get("sdf_grid_n", 256)), 32, 1024),
            Param("superfit", "SuperFit", "bool", bool(cfg.get("superfit", True))),
            Param("local_fit", "Local fit", "bool", bool(cfg.get("local_fit", False))),
            Param("symmetry", "Symmetry (mirror X)", "bool", False,
                  tooltip="Only for mirror-symmetric objects. Off here by default; the app "
                          f"setting is {'on' if shared.get('symmetry') else 'off'}."),
            Param("detail_zones", "Detail zones", "bool",
                  bool(_app_settings().get("detail_zones", True)),
                  tooltip="Thin features (fingers, toes) are fitted in parallel zone processes "
                          "on their own grids and merged with seam refit, as in the EllipSDF "
                          "window. Zones are only created where the mesh needs them."),
            Param("lr_init", "LR start", "float", float(shared.get("lr_init", 0.01)), 1e-5, 1.0,
                  decimals=5, advanced=True),
            Param("sdf_margin", "SDF margin", "float", float(shared.get("margin", 50)) / 100.0,
                  0.0, 2.0, decimals=2, advanced=True),
            Param("use_app_settings", "Use EllipSDF app settings", "bool", True, advanced=True,
                  tooltip="Read panel_settings.json / app_settings.json; off = code defaults."),
            Param("seed", "Seed", "int", 0, 0, 2**31 - 1, advanced=True),
        ]

    def param_updates(self, key: str, values: dict) -> dict:
        if key == "primitive_shape":
            cfg = _panel().get("shapes", {}).get(values.get("primitive_shape"), {})
            if cfg:
                return {"superfit": bool(cfg.get("superfit", True)),
                        "local_fit": bool(cfg.get("local_fit", False))}
        return {}

    def run(self, inp, params, ctx):
        t0 = time.perf_counter()
        state = {"total": int(params["num_steps"])}

        def on_message(msg):
            kind = msg.get("type")
            if kind == "stage":
                state["total"] = int(msg.get("total", state["total"]))
                ctx.progress(0.0, msg["stage"])
            elif kind == "progress":
                ctx.progress(msg["step"] / max(state["total"], 1),
                             f"Step {msg['step']}/{state['total']}  loss {msg['loss']:.4g}")
            elif kind == "frame":
                ctx.preview(ApproxResult(primitives=unpack(msg), fit_time=time.perf_counter() - t0))
            elif kind == "settings":
                ctx.log("[EllipSDF] settings: " + json.dumps(msg["kwargs"], sort_keys=True))

        result = run_bridge(BRIDGE, {"vertices": inp.mesh.vertices, "faces": inp.mesh.faces},
                            {"params": params}, ctx, on_message, "EllipSDF")
        prims = unpack(result)
        if params["primitive_shape"] == "sphere":
            prims = PrimitiveSet("sphere", prims.centers, prims.radii, prims.rotations)
        info = {"sdf_time": result.get("sdf_time"), "optimizer_time": result.get("fit_time")}
        zones = result.get("zones") or {}
        if zones:
            info.update({f"zones_{k}": v for k, v in zones.items()})
            ctx.log(f"[EllipSDF] detail zones: {zones}")
        return ApproxResult(primitives=prims, fit_time=time.perf_counter() - t0, info=info)
