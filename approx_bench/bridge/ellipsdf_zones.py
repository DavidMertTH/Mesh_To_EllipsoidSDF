"""Detail zones for the headless EllipSDF fit.

EllipSDF's window runs detail zones through ``detail_zone_stage.DetailZoneRun``,
which is tied to the window (viewport, status bar, QProcess signals).  This
module runs the same pipeline without a window and reuses EllipSDF's own
functions for every step:

1. ``detail_zone_stage.plan_full_fit`` detects the zones and splits the budget
   (it reads a few window attributes, provided by :class:`PlanningHost`);
2. ``detail_zone_stage.carve_global_target`` / ``main_zone_cores`` prepare the
   main fit (done by the caller);
3. :class:`ZoneRunner` starts ``detail_zone_worker.py`` once per zone with the
   same job payload as ``ZoneProcess``, while the main fit runs in this process;
   a zone whose process failed is refitted here afterwards (as
   ``InProcessZoneFit``);
4. :meth:`ZoneRunner.merge` merges like ``DetailZoneRun._finish`` and refits
   the seams with ``detail_zone_stitch`` like ``DetailZoneRun._start_stitch``.

Not included: bone-motion data and the morph-pose zone record (no rig here).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

import detail_zone_stage as stage
import detail_zone_stitch as dzs
import detail_zones as dz
from sdf_blowup import required_relative_sdf_margin, sparse_band_offsets


class _Viewer:
    def __init__(self, vertices, faces):
        self._geometry = (vertices, faces)

    def mesh_geometry(self):
        return self._geometry


class _MeshSettings:
    @staticmethod
    def blowup_fraction() -> float:
        return 0.0


class _SdfPanel:
    def __init__(self, n: int):
        self.requested_n = int(n)


class PlanningHost:
    """The ``MainWindow`` attributes ``plan_full_fit`` reads."""

    def __init__(self, vertices, faces, computer, sdf_result, settings: dict,
                 fit_kwargs: dict, grid_n: int, symmetry: bool, allowed: set):
        self._settings = settings
        self._detail_zone_record = None
        self._api_job_id = None
        self._api_batch_pipeline = False
        self._last_mesh_result = sdf_result
        self._viewer = _Viewer(vertices, faces)
        self._sdf = computer
        self._mesh_settings = _MeshSettings()
        self._mesh_sdf_panel = _SdfPanel(grid_n)
        self._last_bone_motion_data = None
        self._symmetry = bool(symmetry)
        self._fit_kwargs = dict(fit_kwargs)
        self._allowed = set(allowed)

    def _effective_symmetry_enabled(self) -> bool:
        return self._symmetry

    def _gather_fit_kwargs(self) -> dict:
        return dict(self._fit_kwargs)

    def _optimizer_settings(self, settings) -> dict:
        return {k: v for k, v in (settings or {}).items() if k in self._allowed}


def gather_kwargs_for_zones(worker_kwargs: dict) -> dict:
    """The bridge's worker kwargs in the shape of ``_gather_fit_kwargs``."""
    out = {k: v for k, v in worker_kwargs.items()
           if k not in ("spawn_underrep", "symmetry_enabled", "spatial_budget_centers_np",
                        "spatial_budget_caps_np")}
    out["spawn_enabled"] = bool(worker_kwargs.get("spawn_underrep", True))
    return out


class _Zone:
    def __init__(self, job: dict):
        self.job = job
        self.process: subprocess.Popen | None = None
        self.directory = tempfile.mkdtemp(prefix="approx_bench_zone_")
        self.latest = None
        self.result = None
        self.error: str | None = None
        self.step = 0
        self.total = 0
        self.finished = False


class ZoneRunner:
    def __init__(self, plan, margin: float, settings: dict, log):
        self.plan = plan
        self.margin = float(margin)
        self.settings = settings
        self.log = log
        self.zones = [_Zone(job) for job in plan.jobs]
        self._lock = threading.Lock()

    # ── processes ────────────────────────────────────────────────────────────
    def start(self) -> None:
        allow = self.plan.settings.get("detail_zone_processes")
        if allow is not None and not bool(allow):
            return                         # all zones are fitted after the main fit
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        for zone in self.zones:
            path = self._write_job(zone)
            zone.process = subprocess.Popen(
                [sys.executable, "-u", str(stage.WORKER_SCRIPT), path],
                cwd=str(stage.WORKER_SCRIPT.parent), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
            threading.Thread(target=self._read, args=(zone,), daemon=True).start()

    def _write_job(self, zone: _Zone) -> str:
        job, settings = zone.job, self.settings
        kwargs = dict(self.plan.worker_kwargs)
        kwargs.update(num_ellipsoids=int(job["num"]), max_ellipsoids=int(job["max"]))
        payload = dict(
            n=int(job["n"]), margin=float(required_relative_sdf_margin(self.margin, 0.0, int(job["n"]))),
            device=None,
            thickness_max_resolution=int(settings.get("thickness_max_resolution", 128)),
            use_sparse_sdf=bool(settings.get("use_sparse_sdf", True)),
            thickness_sampling_power=float(settings.get("thickness_sampling_power", 1.0)),
            seed=os.environ.get("DETAIL_ZONE_SEED"), kwargs=kwargs,
            median_diameter=float(job["zone"].median_diameter * job["scale"]),
            closed_target="full_vertices" in job)
        arrays = dict(vertices=job["vertices"], faces=job["faces"])
        for key in ("full_vertices", "full_faces", "crop_lo", "crop_hi"):
            if key in job:
                arrays[key] = job[key]
        path = os.path.join(zone.directory, "job.npz")
        np.savez(path, job=np.array(json.dumps(payload)), **arrays)
        return path

    def _read(self, zone: _Zone) -> None:
        index = zone.job["zone"].index
        for line in zone.process.stdout:
            line = line.strip()
            if not line.startswith(dz.MESSAGE_PREFIX):
                if "Error" in line or "Traceback" in line:
                    self.log(f"[DetailZone {index}] {line}")
                continue
            try:
                message = json.loads(line[len(dz.MESSAGE_PREFIX):])
            except ValueError:
                continue
            kind = message.get("type")
            with self._lock:
                if kind == "stage" and message.get("stage") == "fit":
                    zone.total = int(message.get("total", 0))
                elif kind == "frame":
                    zone.latest = dz.unpack_params(message)
                    zone.step = int(message.get("step", 0))
                    zone.total = int(message.get("total", zone.total))
                elif kind == "result":
                    zone.result = dz.unpack_params(message)
                    zone.latest = zone.result
                elif kind == "error":
                    zone.error = str(message.get("message"))
            if kind == "check":
                retry = " after refit with the full zone budget" if message.get("retry") else ""
                self.log(f"[DetailZones] zone {index}: "
                         f"{100.0 * float(message.get('uncovered', 0.0)):.1f} % of the surface "
                         f"uncovered with {message.get('primitives')} primitives{retry}")
        code = zone.process.wait()
        with self._lock:
            if zone.result is None and zone.error is None:
                zone.error = f"zone process exited with code {code}"
            zone.finished = True

    def all_finished(self) -> bool:
        return all(z.finished or z.process is None for z in self.zones)

    def progress(self) -> float:
        with self._lock:
            steps = [z.step / max(1, z.total) for z in self.zones if z.total]
        return float(np.mean(steps)) if steps else 0.0

    def kill(self) -> None:
        for zone in self.zones:
            if zone.process is not None and zone.process.poll() is None:
                zone.process.kill()
        self.cleanup()

    def cleanup(self) -> None:
        for zone in self.zones:
            shutil.rmtree(zone.directory, ignore_errors=True)

    # ── results ──────────────────────────────────────────────────────────────
    def entries(self, final: bool, labels: list | None = None) -> list:
        """World params of every fitted zone, mirror partners reflected."""
        out = []
        with self._lock:
            sources = [(z.job, z.result if final else z.latest) for z in self.zones]
        for job, params in sources:
            if params is None:
                continue
            world = dz.from_normalized(params, job["center"], job["scale"])
            out.append(world)
            if labels is not None:
                labels.append(int(job["zone"].index))
            for partner in job["partners"]:
                out.append(dz.mirror_params(world, partner.mirror_axis, partner.mirror_plane))
                if labels is not None:
                    labels.append(int(partner.index))
        return out

    def preview(self, global_params):
        keep = ~dz.inside_any_core(global_params[0], self.plan.zones)
        return dz.merge_zone_results(global_params, keep, self.entries(final=False))

    def fit_missing_in_process(self) -> list:
        """Refit zones whose process failed (or that had none) in this process."""
        from optimization import OptimizationWorker
        from sdf_compute import SdfComputer
        failed = []
        for zone in self.zones:
            if zone.result is not None:
                continue
            index = zone.job["zone"].index
            if zone.process is not None:
                self.log(f"[DetailZones] zone {index} process failed ({zone.error}); "
                         "refitting it in the main process")
            try:
                zone.result = self._fit_here(zone.job, OptimizationWorker, SdfComputer)
            except Exception as exc:
                self.log(f"[DetailZones] zone {index} could not be fitted: {exc}")
                failed.append(index)
        return failed

    def _fit_here(self, job, OptimizationWorker, SdfComputer):
        settings = self.settings
        computer = SdfComputer()
        computer.set_mesh(job["vertices"], job["faces"])
        margin = required_relative_sdf_margin(self.margin, 0.0, int(job["n"]))
        result = computer.compute_voxel_grid(
            n=int(job["n"]), margin=margin, compute_thickness=True,
            thickness_max_resolution=int(settings.get("thickness_max_resolution", 128)))
        samples = None
        if bool(settings.get("use_sparse_sdf", True)):
            samples = computer.compute_sparse_samples(
                n=int(result.n), margin=margin, thickness_result=result,
                offsets_vox=sparse_band_offsets(0.0),
                thickness_sampling_power=float(settings.get("thickness_sampling_power", 1.0)))
        grid = np.asarray(result.grid, dtype=np.float32)
        if "full_vertices" in job:
            full = SdfComputer()
            full.set_mesh(job["full_vertices"], job["full_faces"])
            grid, samples = dz.close_zone_target(
                grid, result.origin, float(result.dx), samples,
                lambda pts: full.query_points(np.ascontiguousarray(pts, np.float32)),
                job["crop_lo"], job["crop_hi"])
        kwargs = dict(self.plan.worker_kwargs)
        kwargs.update(num_ellipsoids=int(job["num"]), max_ellipsoids=int(job["max"]),
                      sdf_target_np=grid, sdf_samples=samples, origin=result.origin,
                      dx=result.dx, n=result.n, thickness_np=getattr(result, "thickness", None),
                      sdf_blowup_fraction=0.0, sdf_computer=computer)
        worker = OptimizationWorker(**kwargs)
        last = {}

        def on_step(step, loss, c, r, q, shape):
            last["p"] = (np.asarray(c, np.float32).copy(), np.asarray(r, np.float32).copy(),
                         np.asarray(q, np.float32).copy(),
                         None if shape is None else np.asarray(shape, np.float32).copy())

        from PySide6 import QtCore
        worker.step_visual.connect(on_step, QtCore.Qt.DirectConnection)
        worker.run()
        error = getattr(worker, "error_message", None)
        if error or "p" not in last:
            raise RuntimeError(str(error or "no primitives"))
        return last["p"]

    def merge(self, global_params, shape_kind: str, query, device: str, stage_cb=None):
        """Merge like ``DetailZoneRun._finish``, then refit the seams."""
        labels: list = []
        entries = self.entries(final=True, labels=labels)
        keep = ~dz.inside_any_core(global_params[0], self.plan.zones)
        merged = dz.merge_zone_results(global_params, keep, entries)
        info = {"zones": len(self.plan.zones), "zone_entries": len(entries),
                "main_primitives_kept": int(keep.sum()), "seams_refitted": 0}
        steps = stage.seam_settings(self.plan.settings)["stitch_steps"]
        if steps <= 0 or not entries or shape_kind not in dzs.SUPPORTED_SHAPES:
            return merged, info
        try:
            problems = dzs.prepare(merged, self.plan.zones, self.plan.vertices, self.plan.faces,
                                   float(self.plan.dx), query)
        except Exception as exc:
            self.log(f"[DetailZones] seam refit skipped: {exc}")
            return merged, info
        if not problems:
            return merged, info
        if stage_cb is not None:
            stage_cb(f"Seam refit ({len(problems)} seams)")
        t0 = time.perf_counter()
        try:
            stitched = dzs.solve(merged, problems, float(self.plan.dx), steps=steps, device=device,
                                 should_stop=lambda: False,
                                 elongation_max_ratio=stage.elongation_cap(self.settings))
        except Exception as exc:
            self.log(f"[DetailZones] seam refit failed, keeping the merged fit: {exc}")
            return merged, info
        info["seams_refitted"] = len(problems)
        info["seam_seconds"] = time.perf_counter() - t0
        return stitched, info
