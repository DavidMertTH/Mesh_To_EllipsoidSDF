"""Headless EllipSDF fit, run as a subprocess by ``methods/ellipsdf.py``.

usage: python ellipsdf_fit.py <job.npz>

The job holds the normalized mesh (``vertices``, ``faces``) and a JSON string
``job`` with the column's settings.  The fit follows the full-object path of
the EllipSDF window (``MainWindow.start_optimization``): mesh SDF grid with
feature thickness, sparse SDF samples, optional size-region budget, and an
``OptimizationWorker`` whose keyword arguments are assembled like the GUI's:

1. shape options from ``panel_settings.json`` (the shape panel of the app),
2. the advanced settings from ``app_settings.json`` (Settings dialog),
3. the values set in the ApproxBench column.

With **Detail zones** on, thin features are fitted in parallel zone
processes and merged (``ellipsdf_zones.py``).  Not included: rig/bone
awareness, SDF blow-up and the API's Unity-specific paths.  Progress, preview frames and the result are written to
stdout as JSON lines prefixed with ``@@AB``; anything else is log output.
"""

from __future__ import annotations

import base64
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _path in (str(REPO), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from _watch import watch_parent  # noqa: E402

zone_stage = None                   # detail_zone_stage, imported in run()

PREFIX = "@@AB "
FRAME_INTERVAL = 0.5


_OUT = threading.Lock()


def emit(message: dict) -> None:
    with _OUT:
        sys.stdout.write(PREFIX + json.dumps(message) + "\n")
        sys.stdout.flush()


def log(text: str) -> None:
    with _OUT:
        sys.stdout.write(str(text) + "\n")
        sys.stdout.flush()


def pack(centers, radii, rotations, shape) -> dict:
    c = np.asarray(centers, np.float32).reshape(-1, 3)
    n = len(c)
    blocks = [c, np.asarray(radii, np.float32).reshape(n, 3),
              np.asarray(rotations, np.float32).reshape(n, 4)]
    k = 0
    if shape is not None:
        s = np.asarray(shape, np.float32).reshape(n, -1)
        k = int(s.shape[1])
        blocks.append(s)
    data = np.concatenate(blocks, axis=1) if n else np.zeros((0, 10 + k), np.float32)
    return {"n": n, "k": k,
            "data": base64.b64encode(np.ascontiguousarray(data, np.float32).tobytes()).decode()}


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def build_kwargs(params: dict, use_app_settings: bool) -> tuple[dict, dict]:
    """Return ``(worker_kwargs, advanced_settings)`` like the EllipSDF window."""
    import app_settings
    from optimization import OptimizationWorker

    advanced = app_settings.defaults()
    if use_app_settings:
        advanced.update(_read_json(REPO / "app_settings.json"))
    panel = _read_json(REPO / "panel_settings.json") if use_app_settings else {}
    shared = panel.get("shared", {})
    shape = params["primitive_shape"]
    cfg = panel.get("shapes", {}).get(shape, {})

    densify = cfg.get("densify_window", [0, 75])
    local_window = cfg.get("local_fit_window", [25, 100])
    kwargs = dict(
        method="adam",
        num_steps=int(params["num_steps"]),
        report_every=20,
        maintenance_every=0,
        sdf_mode=int(cfg.get("sdf_method", 4)) if shape == "ellipsoid" else 0,
        superfit=bool(cfg.get("superfit", True)),
        superfit_every=int(cfg.get("superfit_every", 150)),
        densify_start_frac=float(densify[0]) / 100.0,
        densify_until_frac=float(densify[1]) / 100.0,
        local_fit=bool(cfg.get("local_fit", False)),
        local_fit_every=int(cfg.get("local_fit_every", 150)),
        local_fit_start_frac=float(local_window[0]) / 100.0,
        local_fit_end_frac=float(local_window[1]) / 100.0,
        soft_union=bool(cfg.get("soft_union", False)),
        merge_enabled=bool(cfg.get("merge", True)),
        spawn_underrep=bool(cfg.get("spawn", True)),
        split_enabled=bool(cfg.get("split", True)),
        prune_enabled=bool(cfg.get("prune", True)),
        lr_init=float(shared.get("lr_init", 0.01)),
        lr_final=float(shared.get("lr_final", 0.0002)),
        lr_decay_k=float(shared.get("lr_decay", 7.0)),
        primitive_shape=shape,
    )
    if shape in ("superquadric", "bent_superquadric"):
        kwargs.update(
            sq_eps1=float(cfg.get("eps1", 1.0)),
            sq_eps2=float(cfg.get("eps2", 1.0)),
            sq_eps_mode=str(cfg.get("eps_mode", "per_primitive")),
            sq_unlock_frac=float(cfg.get("eps_warmup", 5)) / 100.0,
            sq_bend_unlock_frac=float(cfg.get("bend_warmup", 40)) / 100.0,
        )

    # Advanced settings override the panel values (as in the window).
    allowed = set(inspect.signature(OptimizationWorker.__init__).parameters) - {"self"}
    kwargs.update({k: v for k, v in advanced.items() if k in allowed})

    # Column values win.
    kwargs.update(
        num_ellipsoids=int(params["num_primitives"]),
        max_ellipsoids=max(int(params["max_primitives"]), int(params["num_primitives"])),
        num_steps=int(params["num_steps"]),
        lr_init=float(params["lr_init"]),
        superfit=bool(params["superfit"]),
        local_fit=bool(params["local_fit"]),
        symmetry_enabled=bool(params["symmetry"]),
    )
    return kwargs, advanced


def run(job_path: str) -> int:
    archive = np.load(job_path, allow_pickle=False)
    job = json.loads(str(archive["job"]))
    params = job["params"]
    vertices = np.ascontiguousarray(archive["vertices"], dtype=np.float32)
    faces = np.ascontiguousarray(archive["faces"], dtype=np.int32)
    np.random.seed(int(params.get("seed", 0)))

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore
    _app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])  # noqa: F841

    emit({"type": "stage", "stage": "Loading EllipSDF"})
    from optimization import OptimizationWorker
    from sdf_blowup import sparse_band_offsets
    from sdf_compute import SdfComputer
    global zone_stage
    import detail_zone_stage as zone_stage

    kwargs, advanced = build_kwargs(params, bool(params.get("use_app_settings", True)))

    emit({"type": "stage", "stage": "SDF grid"})
    t0 = time.perf_counter()
    computer = SdfComputer()
    computer.set_mesh(vertices, faces)
    margin = float(params["sdf_margin"])
    n = int(params["sdf_grid_n"])
    result = computer.compute_voxel_grid(
        n=n, margin=margin, compute_thickness=True,
        thickness_max_resolution=int(advanced.get("thickness_max_resolution", 128)),
        symmetry=bool(params["symmetry"]))
    samples = None
    if advanced.get("use_sparse_sdf", True):
        emit({"type": "stage", "stage": "Sparse SDF samples"})
        try:
            samples = computer.compute_sparse_samples(
                n=int(result.n), margin=margin, thickness_result=result,
                offsets_vox=sparse_band_offsets(0.0),
                thickness_sampling_power=float(advanced.get("thickness_sampling_power", 1.0)))
        except Exception as exc:
            log(f"[ApproxBench] sparse samples failed, dense fit: {exc}")
    if advanced.get("size_region_budget_enabled", False):
        try:
            from region_budget import build_mesh_region_budget
            budget = build_mesh_region_budget(
                vertices, faces, int(kwargs["max_ellipsoids"]),
                target_capacity=int(advanced.get("size_region_target_capacity", 6)),
                minimum_capacity=int(advanced.get("size_region_min_capacity", 2)),
                area_power=float(advanced.get("size_region_area_power", 0.65)))
            if budget is not None:
                kwargs["spatial_budget_centers_np"] = budget.centers
                kwargs["spatial_budget_caps_np"] = budget.capacities
        except Exception as exc:
            log(f"[ApproxBench] region budget disabled: {exc}")
    # Detail zones (as MainWindow._plan_detail_zones / start_optimization).
    target_grid = np.asarray(result.grid, dtype=np.float32)
    zones = None
    if bool(params.get("detail_zones", False)):
        emit({"type": "stage", "stage": "Detail zones: planning"})
        try:
            zones = plan_detail_zones(params, kwargs, advanced, vertices, faces, computer, result)
        except Exception as exc:          # never block the normal fit
            log(f"[DetailZones] planning failed, fitting without zones: {exc}")
            zones = None
        if zones is not None:
            plan = zones.plan
            kwargs["num_ellipsoids"], kwargs["max_ellipsoids"] = plan.global_num, plan.global_max
            target_grid, samples = zone_stage.carve_global_target(
                plan, target_grid, result.origin, float(result.dx), samples, joints=None)
            kwargs["zone_cores"] = zone_stage.main_zone_cores(plan)
            log(f"[DetailZones] {len(plan.zones)} zone(s), {len(plan.jobs)} fitted in parallel; "
                f"main fit {plan.global_num}/{plan.global_max} primitives")
    sdf_time = time.perf_counter() - t0

    kwargs.update(
        sdf_target_np=target_grid,
        sdf_samples=samples,
        origin=result.origin,
        dx=result.dx,
        n=result.n,
        thickness_np=getattr(result, "thickness", None),
        sdf_blowup_fraction=0.0,
        sdf_computer=computer,
    )
    emit({"type": "settings", "kwargs": {k: v for k, v in kwargs.items()
                                         if isinstance(v, (int, float, str, bool))}})

    total = int(kwargs["num_steps"])
    state = {"last": None, "sent": 0.0, "status": 0.0}

    def on_step(step, loss, centers, radii, rotations, shape):
        state["last"] = (np.asarray(centers, np.float32).copy(), np.asarray(radii, np.float32).copy(),
                         np.asarray(rotations, np.float32).copy(),
                         None if shape is None else np.asarray(shape, np.float32).copy())
        now = time.perf_counter()
        if now - state["sent"] >= FRAME_INTERVAL:
            state["sent"] = now
            shown = state["last"] if zones is None else zones.preview(state["last"])
            emit({"type": "frame", "step": int(step), "total": total, "loss": float(loss),
                  **pack(*shown)})

    def on_status(step, loss):
        now = time.perf_counter()
        if now - state["status"] >= 0.2:
            state["status"] = now
            emit({"type": "progress", "step": int(step), "total": total, "loss": float(loss)})

    def on_failed(message):
        emit({"type": "error", "message": str(message)})

    worker = OptimizationWorker(**kwargs)
    worker.step_visual.connect(on_step, QtCore.Qt.DirectConnection)
    worker.step_status.connect(on_status, QtCore.Qt.DirectConnection)
    worker.failed.connect(on_failed, QtCore.Qt.DirectConnection)
    watch_parent(None if zones is None else zones.kill)
    try:
        if zones is not None:
            zones.start()
        emit({"type": "stage", "stage": "Fit", "total": total})
        t1 = time.perf_counter()
        worker.run()                       # synchronous: this process is the worker thread
        fit_time = time.perf_counter() - t1
        error = getattr(worker, "error_message", None)
        if error:
            emit({"type": "error", "message": str(error)})
            return 2
        if state["last"] is None:
            emit({"type": "error", "message": "EllipSDF produced no primitives"})
            return 3
        final = state["last"]
        info = {}
        if zones is not None:
            final, info = finish_detail_zones(zones, final, params, computer, total)
        emit({"type": "result", "sdf_time": sdf_time, "fit_time": fit_time,
              "total_time": time.perf_counter() - t0, "zones": info, **pack(*final)})
        return 0
    finally:
        if zones is not None:
            zones.kill()


def plan_detail_zones(params, kwargs, advanced, vertices, faces, computer, result):
    """``detail_zone_stage.plan_full_fit`` with a stand-in for the window."""
    from ellipsdf_zones import PlanningHost, ZoneRunner, gather_kwargs_for_zones
    from optimization import OptimizationWorker
    allowed = set(inspect.signature(OptimizationWorker.__init__).parameters) - {"self"}
    settings = dict(advanced, detail_zones=True)
    host = PlanningHost(vertices, faces, computer, result, settings,
                        gather_kwargs_for_zones(kwargs), int(params["sdf_grid_n"]),
                        bool(params["symmetry"]), allowed)
    _num, _max, plan = zone_stage.plan_full_fit(
        host, int(kwargs["num_ellipsoids"]), int(kwargs["max_ellipsoids"]))
    if plan is None:
        log("[DetailZones] no zone needed for this mesh")
        return None
    return ZoneRunner(plan, float(params["sdf_margin"]), settings, log)


def finish_detail_zones(zones, global_params, params, computer, total):
    """Wait for the zone processes, refit failed zones here, merge, stitch."""
    import torch
    t0 = time.perf_counter()
    last_frame = 0.0
    while not zones.all_finished():
        now = time.perf_counter()
        if now - last_frame >= FRAME_INTERVAL:
            last_frame = now
            done = zones.progress()
            emit({"type": "stage", "stage": f"Waiting for detail zones ({100 * done:.0f} %)"})
            emit({"type": "frame", "step": total, "total": total, "loss": 0.0,
                  **pack(*zones.preview(global_params))})
        time.sleep(0.05)
    failed = zones.fit_missing_in_process()
    if failed:
        log(f"[DetailZones] zones {failed} have no zone fit")
    query = lambda pts: computer.query_points(np.ascontiguousarray(pts, np.float32))  # noqa: E731
    device = "cuda" if torch.cuda.is_available() else "cpu"
    merged, info = zones.merge(global_params, params["primitive_shape"], query, device,
                               stage_cb=lambda text: emit({"type": "stage", "stage": text}))
    info["zone_wait_seconds"] = time.perf_counter() - t0
    info["failed_zones"] = failed
    log(f"[DetailZones] merged: {info}")
    return merged, info


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 64
    try:
        return run(sys.argv[1])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
