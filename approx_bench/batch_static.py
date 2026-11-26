"""Headless static benchmark: every method at the same primitive budget.

usage::

    .venv\\Scripts\\python.exe -m approx_bench.batch_static --out out/approx_static_benchmark
        [--meshes bunny tpose ...] [--budgets 8 16 32 64] [--methods ellipsdf_sq ...]

For every (mesh, budget, method) the method is run with the budget N and the
result is measured with ApproxBench's own metrics (``metrics.evaluate``).
Each finished run appends one JSON line to ``results.jsonl`` (resumable: runs
already in the file are skipped) and stores its primitives in ``runs/``.

How N is enforced:

* EllipSDF: initial = maximum = N (SuperFit cannot grow past N), detail zones
  off (few primitives fit better without them).
* MorphIt: ``num_spheres`` = N.
* Marching-Primitives and Light-SQ have no count setting; their count follows
  from the SDF.  They stop after the N-th accepted superquadric, i.e. their
  greedy sequence is cut at N.  A method that ends below N keeps its own count
  (recorded in ``num_primitives``).  Each runs at its default grid 100 (where
  it often ends far below N) and at grid 256 (more primitives, but worse on
  some meshes: small regions come first, Light-SQ fails on the open bunny);
  the plots take the better grid per mesh and budget.  Both are deterministic
  and run with seed 0 only.
* PrimitiveAnything: ``max_primitives`` = N (it truncates its sequence; the
  model may stop earlier).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .core.mesh import load_input_mesh
from .methods.base import RunContext, available_methods
from .metrics.definitions import EvalSettings
from .metrics.evaluate import GroundTruth, evaluate

REPO = Path(__file__).resolve().parents[1]
MORPHIT_OBJ = "approx_bench/third_party/MorphIt-1/mesh_models/objects/"

# key: (path relative to the repo, up axis for PrimitiveAnything, category)
MESHES = {
    "bunny": ("meshes/bunny.obj", "z", "organic"),
    "tpose": ("meshes/T-Pose.fbx", "y", "character"),
    "giraffe": ("meshes/Giraffe.OBJ", "y", "animal"),
    "horse": ("meshes/16267_American_Paint_Horse_Nuetral_new.obj", "z", "animal"),
    "fish": ("meshes/12265_Fish_v1_L2.obj", "z", "animal"),
    "bird": ("meshes/12248_Bird_v1_L2.obj", "z", "animal"),
    "lion": (MORPHIT_OBJ + "lion.obj", "z", "animal"),
    "teapot": (MORPHIT_OBJ + "teapot.obj", "z", "object"),
    "mug": (MORPHIT_OBJ + "mug.obj", "z", "object"),
    "boot": (MORPHIT_OBJ + "boot.obj", "z", "object"),
    "school_bus": (MORPHIT_OBJ + "school_bus.obj", "z", "object"),
    "toaster": (MORPHIT_OBJ + "toaster.obj", "z", "object"),
}


# Methods without randomness: run with seed 0 only.
DETERMINISTIC = {"marching_primitives", "light_sq", "marching_primitives_g256", "light_sq_g256"}


# ── budget limit for the greedy SDF-marching methods ────────────────────────

def _budget_marching_primitives():
    from .methods.marching_primitives import MarchingPrimitives

    class Budgeted(MarchingPrimitives):
        budget = 0

        def run(self, inp, params, ctx):
            self._accepted = 0
            return super().run(inp, params, ctx)

        def _regions(self, sdf, threshold):
            if self._accepted >= self.budget:
                return []
            return super()._regions(sdf, threshold)

        def _fit_region(self, sdf_flat, region):
            if self._accepted >= self.budget:          # rest of this round: skip
                return None, False, None, region
            out = super()._fit_region(sdf_flat, region)
            if out[1]:
                self._accepted += 1
            return out

    return Budgeted


def _budget_light_sq():
    from .methods import light_sq as mod

    class Budgeted(mod.LightSQ):
        budget = 0

        def run(self, inp, params, ctx):
            self._accepted = 0
            original = mod.components
            mod.components = lambda *a, **k: [] if self._accepted >= self.budget else original(*a, **k)
            try:
                return super().run(inp, params, ctx)
            finally:
                mod.components = original

        def _init_region(self, region):
            x0, box, cat, covered = super()._init_region(region)
            if self._accepted >= self.budget:          # rest of this round: drop
                x0 = x0.clone()
                x0[2:5] = 0.0
            return x0, box, cat, covered

        def _carve(self, *args, **kwargs):
            self._accepted += 1
            return super()._carve(*args, **kwargs)

    return Budgeted


# ── method configurations ────────────────────────────────────────────────────

def method_configs(steps: int, grid: int):
    def ellipsdf(shape):
        return lambda n, mesh, seed: ("ellipsdf", None, {
            "primitive_shape": shape, "num_primitives": n, "max_primitives": n,
            "num_steps": steps, "sdf_grid_n": grid, "detail_zones": False, "symmetry": False,
            "use_app_settings": True, "seed": seed})

    return {
        "ellipsdf_sq": ("EllipSDF (SQ)", ellipsdf("superquadric")),
        "ellipsdf_ell": ("EllipSDF (Ellipsoid)", ellipsdf("ellipsoid")),
        "ellipsdf_sph": ("EllipSDF (Sphere)", ellipsdf("sphere")),
        "morphit": ("MorphIt (Spheres)", lambda n, mesh, seed: (
            "morphit", None, {"num_spheres": n, "seed": seed})),
        "marching_primitives": ("Marching-Primitives (SQ, grid 100)", lambda n, mesh, seed: (
            "marching_primitives", _budget_marching_primitives(), {"grid_resolution": 100})),
        "marching_primitives_g256": ("Marching-Primitives (SQ, grid 256)", lambda n, mesh, seed: (
            "marching_primitives", _budget_marching_primitives(), {"grid_resolution": 256})),
        "light_sq": ("Light-SQ (SQ, grid 100)", lambda n, mesh, seed: (
            "light_sq", _budget_light_sq(), {"grid_resolution": 100, "sdf_variant": "raw"})),
        "light_sq_g256": ("Light-SQ (SQ, grid 256)", lambda n, mesh, seed: (
            "light_sq", _budget_light_sq(), {"grid_resolution": 256, "sdf_variant": "raw"})),
        "primitive_anything": ("PrimitiveAnything", lambda n, mesh, seed: (
            "primitive_anything", None, {"max_primitives": min(n, 144), "seed": seed,
                                         "input_up": MESHES[mesh][1]})),
    }


# ── driver ───────────────────────────────────────────────────────────────────

def _done_keys(path: Path) -> set:
    keys = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                r = json.loads(line)
                keys.add((r["mesh"], r["budget"], r["method"], r.get("seed", 0)))
            except Exception:
                pass
    return keys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out/approx_static_benchmark")
    ap.add_argument("--meshes", nargs="*", default=list(MESHES))
    ap.add_argument("--budgets", nargs="*", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grid", type=int, default=256)
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    errors_path = out / "errors.log"
    done = _done_keys(results_path)
    registry = available_methods()
    configs = method_configs(args.steps, args.grid)
    method_keys = args.methods or list(configs)
    settings = EvalSettings()

    for mesh_key in args.meshes:
        rel, _up, category = MESHES[mesh_key]
        todo = [(b, m, s) for b in args.budgets for m in method_keys for s in args.seeds
                if (mesh_key, b, m, s) not in done and not (m in DETERMINISTIC and s != 0)]
        if not todo:
            continue
        inp = load_input_mesh(str(REPO / rel))
        t = time.perf_counter()
        gt = GroundTruth(inp, settings)
        print(f"[{mesh_key}] {inp.mesh.n_faces} faces, ground truth {time.perf_counter() - t:.1f}s",
              flush=True)
        for budget, mkey, seed in todo:
            label, make = configs[mkey]
            mid, cls, overrides = make(budget, mesh_key, seed)
            cls = cls or registry[mid]
            if hasattr(cls, "budget"):
                cls.budget = budget
            params = cls.default_params()
            params.update(overrides)
            tag = f"{mesh_key}/{budget}/{mkey}/s{seed}"
            print(f"  {tag}: running", flush=True)
            try:
                t0 = time.perf_counter()
                result = cls().run(inp, dict(params), RunContext())
                wall = time.perf_counter() - t0
                ev = evaluate(gt, result, settings)
            except Exception:
                tb = traceback.format_exc()
                print(f"  {tag}: FAILED\n{tb}", flush=True)
                with errors_path.open("a", encoding="utf-8") as f:
                    f.write(f"=== {tag}\n{tb}\n")
                continue
            diag = float(gt.diagonal)
            row = {"mesh": mesh_key, "category": category, "budget": budget, "method": mkey,
                   "label": label, "seed": seed, "diagonal": diag, "wall_time": wall,
                   "eval_time": ev.eval_time, **ev.scalars,
                   "precision": ev.extra.get("precision"), "recall": ev.extra.get("recall"),
                   "info": {k: v for k, v in result.info.items()
                            if isinstance(v, (int, float, str, bool, type(None)))}}
            (out / "runs" / f"{mesh_key}_{budget}_{mkey}_s{seed}.json").write_text(
                json.dumps({"params": params, "result": result.to_dict()}), encoding="utf-8")
            np.save(out / "runs" / f"{mesh_key}_{budget}_{mkey}_s{seed}_vertex_error.npy",
                    ev.vertex_error.astype(np.float16))
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {tag}: n={int(row['num_primitives'])} chamfer={100 * row['chamfer_l1'] / diag:.3f}%diag "
                  f"iou={row['iou']:.3f} fit {row['fit_time']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
