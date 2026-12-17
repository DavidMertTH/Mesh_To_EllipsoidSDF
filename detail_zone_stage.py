"""Main-window orchestration of detail zones (see ``detail_zones``).

A full-object fit with detail zones runs like this:

1. ``plan_full_fit`` (before the fit) measures exact feature diameters,
   detects zones thinner than the global grid can resolve, pairs
   mirror-symmetric zones and splits the primitive budget between the main fit
   and the zones (area / diameter^1.25 each).  The fit panel's zone preview
   (``detail_zone_preview``) shows the same detection and split before the
   fit; zones the user unticks there are dropped (``excluded_zone_points``)
   and their region stays with the main fit.
2. ``carve_global_target`` removes every zone core from the main fit's target
   (CSG "mesh minus core box").  The main fit therefore spends no primitives
   inside a zone and keeps its primitives out of it.
3. ``DetailZoneRun`` starts one process per zone (``detail_zone_worker.py``)
   at the same time as the main fit.  Each fits the zone's normalized crop on
   its own grid, sized to the zone's feature diameter, with the user's fit
   settings.  Separate processes are needed because Warp's autodiff tape is
   process-global; the GPU is shared.  Previews of all zones are merged into
   the live viewport.
4. When the main fit and all zones are done, the zone primitives (mirrored
   where paired) are added to the main fit's primitives.  A zone whose process
   failed is refitted in this process before merging, so no region is ever
   left without primitives.
5. Seam refit (``detail_zone_stitch``): the primitives touching each seam are
   refitted against the exact full-mesh SDF for a few hundred steps in a
   worker thread, everything else frozen.  Then the usual follow-ups (bone
   assignment, morph fitting) continue.
6. ``window._detail_zone_record`` keeps which primitive belongs to which zone,
   so the morph-pose fits split every pose the same way (``detail_zone_pose``).

Seams: each zone's crop overlaps the main fit by ``detail_zone_pad_vox``
voxels, and each zone fits the full mesh clipped by its crop box
(``detail_zone_closed_target``) rather than the open cropped mesh.  All
seam measures (also the seam band and the seam refits) follow the master
switch ``detail_zone_seams``; read them through ``seam_settings``.

Stopping cancels the zones and keeps the main fit's result.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore

import detail_zone_pose as dzp
import bone_motion
import detail_zone_stitch as dzs

TIMING = __import__('os').environ.get('DPC_ZONE_TIMING') == '1'
import detail_zones as dz
from ellipsoid import EllipsoidSet
from optimization import OptimizationWorker
from sdf_blowup import required_relative_sdf_margin, sparse_band_offsets
from sdf_compute import SdfComputer
from sdf_samples import SdfSampleSet

WORKER_SCRIPT = Path(__file__).resolve().with_name("detail_zone_worker.py")
SEAM_BAND_VOX = 3.0          # free band inside each core face (main-fit voxels)

SETTING_KEYS = (
    "detail_zones", "detail_zone_threshold_vox", "detail_zone_budget",
    "detail_zone_voxels_per_feature", "detail_zone_max_grid", "detail_zone_processes",
    "detail_zone_growth", "detail_zone_seam_vox", "detail_zone_pad_vox",
    "detail_zone_closed_target", "detail_zone_stitch_steps", "detail_zone_morph_poses",
    "detail_zone_relative", "detail_zone_morph_stitch_steps", "detail_zone_reuse_unchanged",
    "detail_zone_seams", "detail_zone_max_core_ratio",
)
DEFAULT_PAD_VOX = 4.0
DEFAULT_RELATIVE = 0.24
DEFAULT_STITCH_STEPS = 300
# A zone gets at least this many primitives or none (``allocate_detail_zones(min_useful)``).
DEFAULT_MIN_PRIMITIVES = 20
# A zone whose core cuts through a body more than this many times thicker than
# its features stays with the main fit (``dz.core_thickness_ratios``).
DEFAULT_MAX_CORE_RATIO = 4.0


def _setting(settings: dict, key: str, default):
    value = settings.get(key)
    return default if value is None else value


DEFAULT_MORPH_STITCH_STEPS = 100


def zone_bone_motion(window, plan, job):
    """The running base fit's rig motion in this zone's frame, and the size of
    one main-grid voxel there; ``(None, 0)`` when the fit is not bone-aware."""
    data = getattr(window, "_last_bone_motion_data", None)
    if data is None:
        return None, 0.0
    try:
        zone_data = data.transformed(job["center"], job["scale"])
    except Exception as exc:          # the zone still fits, just without it
        print(f"[DetailZones] zone fit without bone awareness: {exc}")
        return None, 0.0
    return zone_data, float(plan.dx) * float(job["scale"])


def elongation_cap(settings: dict) -> float:
    """Needle limit the seam refit must respect (0 = none): the optimizer's
    ``elongation_max_ratio`` while its ``elongation_weight`` is on."""
    settings = settings or {}
    if float(settings.get("elongation_weight") or 0.0) <= 0.0:
        return 0.0
    return float(settings.get("elongation_max_ratio") or 0.0)


def seam_settings(settings: dict) -> dict:
    """Effective seam handling, all of it off when ``detail_zone_seams`` is off.

    The seam measures are: the zone overlap beyond the minimal crop pad, the
    free band where main-fit samples next to a core are dropped, the closed
    zone target, and the seam refit after the base fit and in morph poses
    (which also decides the frozen seam primitives of a pose's zone fits).
    """
    settings = settings or {}
    on = bool(_setting(settings, "detail_zone_seams", True))
    if not on:
        return dict(enabled=False, pad_vox=0.0, band_vox=0.0, closed_target=False,
                    stitch_steps=0, morph_stitch_steps=0)
    return dict(
        enabled=True,
        pad_vox=float(_setting(settings, "detail_zone_pad_vox", DEFAULT_PAD_VOX)),
        # 0 switches the free seam band off (``or`` used to turn it back into 3)
        band_vox=max(0.0, float(_setting(settings, "detail_zone_seam_vox", SEAM_BAND_VOX))),
        closed_target=bool(_setting(settings, "detail_zone_closed_target", True)),
        stitch_steps=max(0, int(_setting(settings, "detail_zone_stitch_steps",
                                         DEFAULT_STITCH_STEPS) or 0)),
        morph_stitch_steps=max(0, int(_setting(settings, "detail_zone_morph_stitch_steps",
                                               DEFAULT_MORPH_STITCH_STEPS) or 0)))


# ── planning ─────────────────────────────────────────────────────────────────

def _json_value(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def zone_worker_kwargs(window) -> dict:
    """OptimizationWorker kwargs for a zone fit, from the live fit settings.

    Same mapping as the per-bone fits: the gathered GUI kwargs plus the
    advanced settings, without symmetry (each zone is fitted on its own and
    mirrored explicitly) and without the SDF arrays (added by the zone worker).
    """
    fit_kwargs = dict(window._gather_fit_kwargs())
    advanced = dict(fit_kwargs.pop("advanced", None) or {})
    fit_kwargs.pop("symmetry", None)
    spawn = fit_kwargs.pop("spawn_enabled", True)
    kwargs = dict(fit_kwargs)
    kwargs.update(spawn_underrep=bool(spawn), symmetry_enabled=False)
    if advanced:
        kwargs.update(window._optimizer_settings(advanced))
    kwargs = window._optimizer_settings(kwargs)
    return {k: _json_value(v) for k, v in kwargs.items()
            if isinstance(_json_value(v), (int, float, bool, str, type(None), list, dict))}


class ZoneDetection:
    """Detail zones of the loaded mesh before the budget split (``detect_window_zones``)."""

    def __init__(self, vertices, faces, diameters, dx: float, zones: list, seconds: float):
        self.vertices = vertices
        self.faces = faces
        self.diameters = diameters
        self.dx = float(dx)
        self.zones = zones
        self.seconds = float(seconds)


def _cached_diameters(window, vertices: np.ndarray, faces: np.ndarray, query) -> np.ndarray:
    """``exact_vertex_diameters`` once per mesh (the preview and the fit share it)."""
    key = (vertices.shape, faces.shape, float(np.asarray(vertices[::97], np.float64).sum()),
           float(np.asarray(faces[::89], np.float64).sum()))
    cached = getattr(window, "_detail_zone_diameters", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    diameters = dz.exact_vertex_diameters(vertices, faces, query)
    window._detail_zone_diameters = (key, diameters)
    return diameters


def detect_window_zones(window) -> tuple:
    """Detect the zones of the loaded mesh with the current settings.

    Returns ``(ZoneDetection, "")`` or ``(None, reason)``.  Zones switched
    off by the user (``excluded_zone_points``) are still listed here; the
    fit drops them in ``plan_full_fit``.
    """
    settings = getattr(window, "_settings", {}) or {}
    result = window._last_mesh_result
    geometry = window._viewer.mesh_geometry()
    sdf = window._sdf
    if result is None or geometry is None or sdf is None or not sdf.is_ready:
        return None, "the mesh SDF is not computed yet"
    if abs(float(window._mesh_settings.blowup_fraction())) > 0.0:
        return None, "SDF blowup is active"
    vertices = np.asarray(geometry[0], np.float32)
    faces = np.asarray(geometry[1], np.int64)
    sdf_vertices = getattr(sdf, "_verts", None)
    if (sdf_vertices is None or len(sdf_vertices) != len(vertices)
            or not np.allclose(np.asarray(sdf_vertices[:64]), vertices[:64], atol=1e-5)):
        return None, "the displayed mesh differs from the SDF mesh"
    query = lambda points: sdf.query_points(np.ascontiguousarray(points, np.float32))  # noqa: E731
    t0 = time.perf_counter()
    dx = float(result.dx)
    diameters = _cached_diameters(window, vertices, faces, query)
    zones = dz.detect_detail_zones(
        vertices, faces, diameters, dx,
        threshold_vox=float(settings.get("detail_zone_threshold_vox", 1.5)),
        relative=float(_setting(settings, "detail_zone_relative", DEFAULT_RELATIVE)),
        pad_vox=seam_settings(settings)["pad_vox"])
    if zones:
        dz.narrow_thick_seams(zones, query, dx)
        dz.core_thickness_ratios(zones, query)
        if window._effective_symmetry_enabled():
            dz.find_mirror_pairs(zones, vertices, faces, query, dx)
    return ZoneDetection(vertices, faces, diameters, dx, zones, time.perf_counter() - t0), ""


def mesh_key(vertices) -> tuple:
    """Identity of a mesh for the zone switches (they belong to one model)."""
    v = np.asarray(vertices, np.float64)
    return (len(v), round(float(v[::97].sum()), 5))


def excluded_zone_points(window, vertices=None) -> list:
    """Core-box centres of the zones the user switched off (zone preview).

    The switches belong to the mesh they were made on
    (``_detail_zone_excluded_mesh``); on another mesh none is off.
    """
    points = list(getattr(window, "_detail_zone_excluded", None) or [])
    owner = getattr(window, "_detail_zone_excluded_mesh", None)
    if points and vertices is not None and owner is not None and owner != mesh_key(vertices):
        return []
    return points


def set_excluded_zone_points(window, points, vertices) -> None:
    window._detail_zone_excluded = [np.asarray(p, np.float32).reshape(3) for p in points]
    window._detail_zone_excluded_mesh = mesh_key(vertices) if vertices is not None else None


def max_core_ratio(window) -> float:
    settings = getattr(window, "_settings", {}) or {}
    return float(_setting(settings, "detail_zone_max_core_ratio", DEFAULT_MAX_CORE_RATIO))


def drop_thick_zones(window, zones: list) -> list:
    """Zones without those whose core cuts through a thicker body (mirror pairs as a whole)."""
    thick = dz.thick_core_points(zones, max_core_ratio(window))
    if not thick:
        return zones
    kept = dz.drop_zones(zones, thick)
    print(f"[DetailZones] {len(zones) - len(kept)} zone(s) left to the main fit: the core cuts "
          f"through a body more than {max_core_ratio(window):g}x thicker than the zone's features")
    return kept


def allocate_window_zones(window, found: ZoneDetection, zones: list, num: int, max_count: int):
    """``allocate_detail_zones`` with the window's settings."""
    settings = getattr(window, "_settings", {}) or {}
    return dz.allocate_detail_zones(
        zones, found.vertices, found.faces, found.diameters, found.dx, num, max_count,
        weight=float(settings.get("detail_zone_budget", 1.0)),
        growth=float(settings.get("detail_zone_growth") if settings.get("detail_zone_growth") is not None else 0.1),
        min_useful=int(_setting(settings, "detail_zone_min_primitives", DEFAULT_MIN_PRIMITIVES)),
        settings={key: settings.get(key) for key in SETTING_KEYS})


def plan_full_fit(window, num: int, max_count: int) -> tuple[int, int, object]:
    """Detect zones for the loaded mesh and split the budget.

    Returns ``(main_num, main_max, plan)``; ``plan`` is None when detail zones
    are disabled, unsupported for this fit, or not needed.
    """
    settings = getattr(window, "_settings", {}) or {}
    window._detail_zone_record = None      # the next base fit decides anew
    if not bool(settings.get("detail_zones", True)):
        return num, max_count, None
    if window._api_job_id is not None or getattr(window, "_api_batch_pipeline", False):
        return num, max_count, None
    try:
        found, reason = detect_window_zones(window)
        if found is None:
            if reason and reason != "the mesh SDF is not computed yet":
                print(f"[DetailZones] skipped: {reason}")
            return num, max_count, None
        zones = dz.drop_zones(found.zones, excluded_zone_points(window, found.vertices))
        if len(zones) < len(found.zones):
            print(f"[DetailZones] {len(found.zones) - len(zones)} zone(s) switched off in the preview")
        zones = drop_thick_zones(window, zones)
        if not zones:
            return num, max_count, None
        plan = allocate_window_zones(window, found, zones, num, max_count)
        plan.vertices = found.vertices
        plan.faces = found.faces
        plan.jobs = _zone_jobs(window, plan)
        # Zones without a fit stay with the main fit, and so does their share.
        plan.global_max = plan.total_max - int(sum(z.reserve for z in plan.zones))
        plan.worker_kwargs = zone_worker_kwargs(window)
    except Exception as exc:          # never block a normal fit
        print(f"[DetailZones] planning failed, fitting without zones: {exc}")
        return num, max_count, None
    if not plan.jobs:
        return num, max_count, None
    print(f"[DetailZones] {len(zones)} zone(s), {len(plan.jobs)} to fit "
          f"({found.seconds:.2f} s): budgets {[z.reserve for z in zones]}, "
          f"main fit {plan.global_num}/{plan.global_max}")
    return plan.global_num, plan.global_max, plan


def _zone_jobs(window, plan) -> list:
    settings = plan.settings
    jobs = []
    for zone in plan.sources:
        sub_v, sub_f = dz.zone_submesh(plan.vertices, plan.faces, zone)
        if len(sub_f) < 8:
            continue
        center, scale = dz.normalization(sub_v)
        norm_v = ((sub_v - center) * np.float32(scale)).astype(np.float32)
        n = dz.zone_grid_resolution(
            norm_v, zone.median_diameter * scale,
            voxels_per_feature=float(settings.get("detail_zone_voxels_per_feature") or 8.0),
            n_min=int(window._mesh_sdf_panel.requested_n),
            n_max=int(settings.get("detail_zone_max_grid") or 320))
        partners = [z for z in plan.zones if z.mirror_of == zone.index]
        # The reserve is this zone's hard share of the total budget (each
        # mirror partner holds the same share for its reflected copies).  The
        # whole share spawns at the start: SQs added later by growth would get
        # fewer steps than the main fit's SQs, which start with the fit.
        budget = max(1, int(zone.reserve))
        job = dict(zone=zone, partners=partners, center=center, scale=scale, n=n,
                   num=budget, max=budget,
                   vertices=norm_v, faces=sub_f.astype(np.int32))
        job["crop_faces"] = dz.face_indices_in_box(plan.vertices, plan.faces, zone.lo, zone.hi)
        if seam_settings(settings)["closed_target"] and zone.limb_seam:
            # The mesh around the zone + crop box in the zone frame: the zone
            # fits that mesh clipped by its crop instead of the open cropped
            # submesh.  Not next to a thick body: the closed crop would make
            # the zone fill a block of that body (see narrow_thick_seams).
            source = dz.closed_source_faces(plan.vertices, plan.faces, zone, plan.dx)
            src_v, src_f = dz.submesh(plan.vertices, plan.faces, source)
            job.update(
                source_faces=source,
                full_vertices=((src_v - center) * np.float32(scale)).astype(np.float32),
                full_faces=src_f.astype(np.int32),
                crop_lo=((zone.lo - center) * np.float32(scale)).astype(np.float32),
                crop_hi=((zone.hi - center) * np.float32(scale)).astype(np.float32))
        jobs.append(job)
    # Zones whose crop is empty fall back to the main fit: do not carve them.
    fitted = {job["zone"].index for job in jobs}
    for job in jobs:
        fitted.update(p.index for p in job["partners"])
    plan.zones = [z for z in plan.zones if z.index in fitted]
    return jobs


def main_zone_cores(plan) -> list:
    """Zone cores for the main fit's intrusion penalty: [(frame, lo, hi, allowance)].

    The base main fit runs in the zones' own (fit) space, so the frame is the
    identity; ``carve_global_target`` sets the per-face allowance.
    """
    allowance = getattr(plan, "face_allowance", None) or {}
    band = SEAM_BAND_VOX * float(getattr(plan, "dx", 0.0) or 0.0)
    return [(np.eye(4), np.asarray(z.core_lo, np.float32), np.asarray(z.core_hi, np.float32),
             np.asarray(allowance.get(int(z.index), np.full(6, band)), np.float32))
            for z in plan.zones]


def carve_global_target(plan, grid: np.ndarray, origin, dx: float, samples, joints=None):
    """Main-fit target with every zone core removed (copies; caches untouched).

    ``joints``: mobile rig joints in the fit frame.  The free seam band never
    reaches past one (a wrist at the hand core), so main-fit primitives end at
    the joint instead of crossing it into the zone.
    """
    zones = plan.zones
    carved_grid = dz.carve_grid(grid, origin, float(dx), zones)
    # Seam band: samples just inside a core face are dropped, so the main fit's
    # primitives can run past the seam and overlap the zone's primitives.
    band = seam_settings(plan.settings)["band_vox"] * float(dx)
    # How deep main-fit primitives may reach behind each core face (the zone
    # intrusion penalty and the pose fits use the same allowance).
    plan.face_allowance = {int(z.index): dz.joint_face_limits(z, joints, band) for z in zones}
    if samples is None:
        return carved_grid, None
    if joints is not None and band > 0.0:
        jointed = sum(int(np.sum(dz.joint_face_limits(z, joints, band) < band)) for z in zones)
        if jointed:
            print(f"[DetailZones] seam band stops at the joint on {jointed} core face(s)")
    drop = dz.seam_band_mask(samples.points, samples.values, zones, band,
                             vertices=getattr(plan, "vertices", None), joints=joints)
    keep = ~drop
    values, changed = dz.carve_values(samples.points[keep], samples.values[keep], zones)
    normals = None
    if samples.normals is not None:
        normals = np.array(samples.normals[keep], dtype=np.float32, copy=True)
        normals[changed] = 0.0        # carved points have no mesh normal

    def subset(array):
        return None if array is None else np.asarray(array)[keep]
    carved_samples = SdfSampleSet(
        samples.points[keep], values, subset(samples.thickness), dx=samples.dx,
        source=f"{samples.source}+zones-carved", coarse_mask=subset(samples.coarse_mask),
        normals=normals, thickness_sampling_power=samples.thickness_sampling_power)
    print(f"[DetailZones] main fit ignores {len(zones)} zone core(s): "
          f"{int(changed.sum()):,} training samples re-targeted, "
          f"{int(drop.sum()):,} left free at the seams")
    return carved_grid, carved_samples


# ── zone process ─────────────────────────────────────────────────────────────

class ZoneProcess(QtCore.QObject):
    """One zone fitted by ``detail_zone_worker.py`` in a separate process."""

    frame = QtCore.Signal()
    done = QtCore.Signal()

    def __init__(self, job: dict, window, plan, parent=None):
        super().__init__(parent)
        self.job = job
        self.latest = None            # normalized params of the newest frame
        self.result = None
        self.error: str | None = None
        self.step = 0
        self.total = 0
        self.finished = False
        self._buffer = ""
        self._dir = tempfile.mkdtemp(prefix="detail_zone_")
        settings = window._settings
        margin = required_relative_sdf_margin(window._slider_margin.value() / 100.0, 0.0, int(job["n"]))
        kwargs = dict(plan.worker_kwargs)
        kwargs.update(num_ellipsoids=int(job["num"]), max_ellipsoids=int(job["max"]))
        payload = dict(
            n=int(job["n"]), margin=float(margin), device=str(window._device),
            thickness_max_resolution=int(settings.get("thickness_max_resolution", 128)),
            use_sparse_sdf=bool(settings.get("use_sparse_sdf", True)),
            thickness_sampling_power=float(settings.get("thickness_sampling_power", 1.0)),
            seed=os.environ.get("DETAIL_ZONE_SEED"), kwargs=kwargs,
            median_diameter=float(job["zone"].median_diameter * job["scale"]),
            closed_target="full_vertices" in job)
        self._job_path = os.path.join(self._dir, "job.npz")
        arrays = dict(vertices=job["vertices"], faces=job["faces"])
        for key in ("full_vertices", "full_faces", "crop_lo", "crop_hi"):
            if key in job:
                arrays[key] = job[key]
        motion, global_voxel = zone_bone_motion(window, plan, job)
        if motion is not None:
            payload["bone_motion_voxel"] = global_voxel
            arrays.update(motion.to_arrays())
        np.savez(self._job_path, job=np.array(json.dumps(payload)), **arrays)
        self._process = QtCore.QProcess(self)
        self._process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self._process.setWorkingDirectory(str(WORKER_SCRIPT.parent))
        self._process.readyReadStandardOutput.connect(self._on_output)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_error)

    def start(self) -> None:
        self._process.start(sys.executable, ["-u", str(WORKER_SCRIPT), self._job_path])

    def kill(self) -> None:
        if self._process.state() != QtCore.QProcess.ProcessState.NotRunning:
            self._process.kill()
            self._process.waitForFinished(3000)
        self._cleanup()

    def _cleanup(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    @QtCore.Slot()
    def _on_output(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self._buffer = self._buffer.split("\n")
        updated = False
        for line in lines:
            line = line.strip()
            if not line.startswith(dz.MESSAGE_PREFIX):
                if "Error" in line or "Traceback" in line or line.startswith("[t] "):
                    print(f"[DetailZone {self.job['zone'].index}] {line}")
                continue
            try:
                message = json.loads(line[len(dz.MESSAGE_PREFIX):])
            except ValueError:
                continue
            kind = message.get("type")
            if kind == "stage" and message.get("stage") == "fit":
                self.total = int(message.get("total", 0))
            elif kind == "frame":
                self.latest = dz.unpack_params(message)
                self.step = int(message.get("step", 0))
                self.total = int(message.get("total", self.total))
                updated = True
            elif kind == "result":
                self.result = dz.unpack_params(message)
                self.latest = self.result
                updated = True
            elif kind == "check":
                retry = " after refit with the full zone budget" if message.get("retry") else ""
                print(f"[DetailZones] zone {self.job['zone'].index}: "
                      f"{100.0 * float(message.get('uncovered', 0.0)):.1f} % of the surface "
                      f"uncovered with {message.get('primitives')} primitives{retry}")
            elif kind == "error":
                self.error = str(message.get("message"))
        if updated:
            self.frame.emit()

    @QtCore.Slot(int, QtCore.QProcess.ExitStatus)
    def _on_finished(self, code, status) -> None:
        self._on_output()
        if self.result is None and self.error is None:
            self.error = f"zone process exited with code {code}"
        self.finished = True
        self._cleanup()
        self.done.emit()

    @QtCore.Slot(QtCore.QProcess.ProcessError)
    def _on_error(self, error) -> None:
        if error == QtCore.QProcess.ProcessError.FailedToStart and not self.finished:
            self.error = "zone process failed to start"
            self.finished = True
            self._cleanup()
            self.done.emit()


# ── in-process fallback (one zone at a time, after the main fit) ─────────────

class InProcessZoneFit(QtCore.QObject):
    """Fits one zone job in this process (used when its process failed)."""

    done = QtCore.Signal()

    def __init__(self, job: dict, window, plan, parent=None):
        super().__init__(parent)
        self.job = job
        self.result = None
        self.error = None
        self._w = window
        self._plan = plan
        self._computer = SdfComputer(device=window._device)
        self._worker = None
        self._last = None
        self._stopped = False

    def start(self) -> None:
        job, w = self.job, self._w
        self._computer.set_mesh(job["vertices"], job["faces"])
        margin = required_relative_sdf_margin(w._slider_margin.value() / 100.0, 0.0, int(job["n"]))
        result = self._computer.compute_voxel_grid(
            n=int(job["n"]), margin=margin, compute_thickness=True,
            thickness_max_resolution=int(w._settings.get("thickness_max_resolution", 128)))
        samples = None
        if bool(w._settings.get("use_sparse_sdf", True)):
            samples = self._computer.compute_sparse_samples(
                n=int(result.n), margin=margin, thickness_result=result,
                offsets_vox=sparse_band_offsets(0.0),
                thickness_sampling_power=float(w._settings.get("thickness_sampling_power", 1.0)))
        grid = np.asarray(result.grid, dtype=np.float32)
        if "full_vertices" in job:
            full = SdfComputer(device=w._device)
            full.set_mesh(job["full_vertices"], job["full_faces"])
            grid, samples = dz.close_zone_target(
                grid, result.origin, float(result.dx), samples,
                lambda pts: full.query_points(np.ascontiguousarray(pts, np.float32)),
                job["crop_lo"], job["crop_hi"])
        kwargs = dict(self._plan.worker_kwargs)
        kwargs.update(num_ellipsoids=int(job["num"]), max_ellipsoids=int(job["max"]),
                      sdf_target_np=grid, sdf_samples=samples,
                      origin=result.origin, dx=result.dx, n=result.n,
                      thickness_np=getattr(result, "thickness", None), sdf_blowup_fraction=0.0,
                      sdf_computer=self._computer, parent=self)
        motion, global_voxel = zone_bone_motion(w, self._plan, job)
        bone_motion.zone_fit_kwargs(kwargs, motion, global_voxel, float(result.dx))
        self._worker = OptimizationWorker(**kwargs)
        self._worker.step_visual.connect(self._on_step)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def stop(self) -> None:
        self._stopped = True
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait()

    @QtCore.Slot(int, float, object, object, object, object)
    def _on_step(self, step, loss, c, r, q, shape) -> None:
        self._last = (np.asarray(c, np.float32).copy(), np.asarray(r, np.float32).copy(),
                      np.asarray(q, np.float32).copy(),
                      None if shape is None else np.asarray(shape, np.float32).copy())

    @QtCore.Slot()
    def _on_finished(self) -> None:
        if self._worker is not None:
            self._worker.wait()
        if self._stopped:
            return
        error = getattr(self._worker, "error_message", None)
        if error or self._last is None:
            self.error = str(error or "no primitives")
        else:
            self.result = self._last
        self.done.emit()


# ── seam refit thread ────────────────────────────────────────────────────────

class SeamStitchThread(QtCore.QThread):
    """Runs ``detail_zone_stitch.solve`` (torch only) off the GUI thread."""

    progress = QtCore.Signal(int, int)

    def __init__(self, params, problems, dx: float, steps: int, device: str, parent=None,
                 elongation_max_ratio: float = 0.0):
        super().__init__(parent)
        self._elongation_max_ratio = float(elongation_max_ratio or 0.0)
        self._params = params
        self._problems = problems
        self._dx = float(dx)
        self._steps = int(steps)
        self._device = str(device)
        self._stop = False
        self.result = None
        self.error: str | None = None
        self.seams = len(problems)
        self.seconds = 0.0

    def request_stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        t0 = time.perf_counter()
        dump = __import__("os").environ.get("DPC_SEAM_DUMP")
        if dump:
            import pickle
            with open(dump, "wb") as fh:
                pickle.dump(dict(params=self._params, problems=self._problems, dx=self._dx,
                                 steps=self._steps, device=self._device,
                                 elongation_max_ratio=self._elongation_max_ratio), fh)
        try:
            result = dzs.solve(self._params, self._problems, self._dx, steps=self._steps,
                               device=self._device, should_stop=lambda: self._stop,
                               elongation_max_ratio=self._elongation_max_ratio,
                               progress=lambda done, total: self.progress.emit(int(done), int(total)))
            if not self._stop:
                self.result = result
        except Exception as exc:          # reported to the GUI thread
            self.error = f"{type(exc).__name__}: {exc}"
        self.seconds = time.perf_counter() - t0


# ── controller ───────────────────────────────────────────────────────────────

class DetailZoneRun(QtCore.QObject):
    """Runs all zone fits next to the main fit and merges the result."""

    finished = QtCore.Signal(bool)      # True when zone primitives were merged

    def __init__(self, window, plan):
        super().__init__(window)
        self._w = window
        self._plan = plan
        self._processes: list[ZoneProcess] = []
        self._fallback: InProcessZoneFit | None = None
        self._fallback_queue: list = []
        self._global = None
        self._global_done = False
        self._active = False
        self._last_render = 0.0
        self._started = 0.0
        self._fallback_results: list = []      # (job, normalized params)
        self._failed_zones: list = []
        self._fallback_scheduled: set = set()  # zone indices
        self._stitch: SeamStitchThread | None = None
        self._merged = None                    # merged params before the seam refit
        self._merged_any = False
        self._zones_fitted = 0

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        self._active = True
        self._started = time.perf_counter()
        allow = self._plan.settings.get("detail_zone_processes")
        allow_processes = True if allow is None else bool(allow)
        for job in self._plan.jobs:
            if allow_processes:
                process = ZoneProcess(job, self._w, self._plan, parent=self)
                process.frame.connect(self._on_zone_frame)
                process.done.connect(self._on_zone_done)
                self._processes.append(process)
                process.start()
            else:
                self._fallback_queue.append(job)
        self._w._viewer.show_region_boxes([(z.core_lo, z.core_hi) for z in self._plan.zones])

    def cancel(self) -> None:
        self._active = False
        for process in self._processes:
            process.kill()
        if self._fallback is not None:
            self._fallback.stop()
        self._fallback = None
        self._fallback_queue = []
        if self._stitch is not None:
            self._stitch.request_stop()
            self._stitch.wait()
        self._stitch = None
        self._w._viewer.clear_region_box()

    # ── live preview ────────────────────────────────────────────────────
    def _entries(self, final: bool, labels: list | None = None):
        """World params of every fitted zone (mirror partners reflected).

        ``labels`` (optional) receives the zone index of every entry."""
        entries = []
        sources = [(p.job, p.result if final else p.latest) for p in self._processes]
        sources += list(self._fallback_results)
        for job, params in sources:
            if params is None:
                continue
            world = dz.from_normalized(params, job["center"], job["scale"])
            entries.append(world)
            if labels is not None:
                labels.append(int(job["zone"].index))
            for partner in job["partners"]:
                entries.append(dz.mirror_params(world, partner.mirror_axis, partner.mirror_plane))
                if labels is not None:
                    labels.append(int(partner.index))
        return entries

    def preview(self, global_params):
        """Main-fit frame plus the newest frame of every zone (for display)."""
        if not self._active:
            return global_params
        keep = ~dz.inside_any_core(global_params[0], self._plan.zones)
        return dz.merge_zone_results(global_params, keep, self._entries(final=False))

    @QtCore.Slot()
    def _on_zone_frame(self) -> None:
        if not self._active:
            return
        steps = [p.step / max(1, p.total) for p in self._processes if p.total]
        if self._global_done:
            now = time.perf_counter()
            if now - self._last_render >= 0.1 and self._global is not None:
                self._last_render = now
                self._render(self.preview(self._global))
            if steps:
                self._w._progress_set(100.0 * float(np.mean(steps)),
                                      f"Detail zones · {100 * float(np.mean(steps)):.0f} %")

    # ── completion ──────────────────────────────────────────────────────
    def on_global_finished(self) -> None:
        """The main fit is done; merge as soon as every zone is."""
        w = self._w
        ellipsoids = w._ellipsoids
        if ellipsoids is None or not self._active:
            self.finished.emit(False)
            return
        shape = getattr(w, "_last_visual_shape", None)
        c = np.asarray(ellipsoids.centers, np.float32)
        if shape is not None and len(shape) != len(c):
            shape = None
        self._global = (c, np.asarray(ellipsoids.radii, np.float32),
                        np.asarray(ellipsoids.rotations, np.float32),
                        None if shape is None else np.asarray(shape, np.float32))
        self._global_done = True
        if TIMING:
            print(f"[DetailZones][t] main fit done at {time.perf_counter() - self._started:.1f} s", flush=True)
        w._btn_fit.setEnabled(False)
        w._btn_stop.setEnabled(True)
        if not self._try_finish():
            running = sum(not p.finished for p in self._processes)
            w._status.showMessage(f"Main fit done · waiting for {running} detail zone(s) …")
            self._render(self.preview(self._global))

    @QtCore.Slot()
    def _on_zone_done(self) -> None:
        if not self._active:
            return
        if TIMING:
            done = sum(bool(p.finished) for p in self._processes)
            print(f"[DetailZones][t] zone process done ({done}/{len(self._processes)}) at "
                  f"{time.perf_counter() - self._started:.1f} s", flush=True)
        for process in self._processes:
            index = process.job["zone"].index
            if (process.finished and process.result is None
                    and index not in self._fallback_scheduled):
                print(f"[DetailZones] zone {index} process failed "
                      f"({process.error}); refitting it in the main process")
                self._fallback_scheduled.add(index)
                self._fallback_queue.append(process.job)
        if self._global_done:
            self._try_finish()

    def _try_finish(self) -> bool:
        if not self._global_done or any(not p.finished for p in self._processes):
            return False
        if self._fallback is not None:
            return False
        if self._fallback_queue:
            self._start_fallback()
            return False
        self._finish()
        return True

    def _start_fallback(self) -> None:
        job = self._fallback_queue.pop(0)
        self._w._status.showMessage(f"Detail zone {job['zone'].index}: fitting in the main process …")
        fit = InProcessZoneFit(job, self._w, self._plan, parent=self)
        fit.done.connect(self._on_fallback_done)
        self._fallback = fit
        try:
            fit.start()
        except Exception as exc:
            print(f"[DetailZones] zone {job['zone'].index} could not be fitted: {exc}")
            self._fallback = None
            self._failed_zones.append(job)
            self._try_finish()

    @QtCore.Slot()
    def _on_fallback_done(self) -> None:
        fit = self._fallback
        self._fallback = None
        if not self._active or fit is None:
            return
        if fit.result is not None:
            self._fallback_results.append((fit.job, fit.result))
        else:
            print(f"[DetailZones] zone {fit.job['zone'].index} failed again: {fit.error}")
            self._failed_zones.append(fit.job)
        self._try_finish()

    def _finish(self) -> None:
        w = self._w
        failed = {job["zone"].index for job in self._failed_zones}
        for job in self._failed_zones:
            failed.update(p.index for p in job["partners"])
        if failed:
            print(f"[DetailZones] zones {sorted(failed)} have no zone fit; the main fit "
                  "did not cover them — refit without detail zones if this persists")
        entry_zones: list = []
        entries = self._entries(final=True, labels=entry_zones)
        keep = ~dz.inside_any_core(self._global[0], self._plan.zones)
        merged = dz.merge_zone_results(self._global, keep, entries)
        self._labels = np.concatenate(
            [np.full(int(keep.sum()), -1, np.int32)]
            + [np.full(len(e[0]), z, np.int32) for z, e in zip(entry_zones, entries)])
        self._merged = merged
        self._merged_any = bool(entries)
        self._zones_fitted = len(self._plan.zones) - len(failed)
        if TIMING:
            print(f"[DetailZones][t] merge at {time.perf_counter() - self._started:.1f} s", flush=True)
        if not self._start_stitch(merged):
            self._complete(merged, seams=0)

    def _record_for_poses(self):
        """Zone ownership of every primitive, so the morph-pose fits use the zones too."""
        w, plan = self._w, self._plan
        jobs = {}
        for job in plan.jobs:
            jobs[job["zone"].index] = dict(
                n=int(job["n"]), scale=float(job["scale"]),
                margin=required_relative_sdf_margin(w._slider_margin.value() / 100.0, 0.0, int(job["n"])))
        rig = getattr(getattr(w, "_rig_panel", None), "rigged_mesh", None)
        skeleton = joints = weights = None
        if rig is not None and len(rig.vertices) == len(plan.vertices):
            skeleton, joints, weights = rig.skeleton, rig.skin_joints, rig.skin_weights
        angles = (getattr(w, "_fitted_primitive_rotation", (0.0, 0.0, 0.0))
                  if w._api_job_id is None else (0.0, 0.0, 0.0))
        return dzp.build_record(
            plan.zones, self._labels, float(plan.dx), jobs, plan.vertices, plan.faces,
            dzp.fit_from_rig(angles, getattr(w, "_mesh_rot_center", np.zeros(3))),
            margin=0.1, closed=seam_settings(plan.settings)["closed_target"],
            skeleton=skeleton, skin_joints=joints, skin_weights=weights,
            face_allowance=getattr(plan, "face_allowance", None))

    def _complete(self, params, seams: int) -> None:
        w = self._w
        self._apply(params)
        w._detail_zone_record = None
        if self._merged_any:
            try:
                w._detail_zone_record = self._record_for_poses()
            except Exception as exc:          # the base fit stays usable without it
                print(f"[DetailZones] morph poses will not use the zones: {exc}")
        self._active = False
        w._viewer.clear_region_box()
        w._progress_end()
        refit = f" · {seams} seam(s) refitted" if seams else ""
        w._status.showMessage(
            f"Fit finished with {self._zones_fitted} detail zone(s) in parallel "
            f"({time.perf_counter() - self._started:.0f} s) · {len(params[0])} primitives{refit}")
        self.finished.emit(self._merged_any)

    # ── seam refit ──────────────────────────────────────────────────────
    def _start_stitch(self, merged) -> bool:
        """Refit the primitives at every seam in a worker thread; False when skipped."""
        w = self._w
        steps = seam_settings(self._plan.settings)["stitch_steps"]
        if steps <= 0 or not self._merged_any:
            return False
        kind = getattr(w._shape, "id", "ellipsoid")
        if kind not in dzs.SUPPORTED_SHAPES:
            print(f"[DetailZones] seam refit skipped: not supported for {kind} primitives")
            return False
        sdf = w._sdf
        if sdf is None or not sdf.is_ready:
            return False
        query = lambda points: sdf.query_points(np.ascontiguousarray(points, np.float32))  # noqa: E731
        try:
            problems = dzs.prepare(merged, self._plan.zones, self._plan.vertices,
                                   self._plan.faces, float(self._plan.dx), query)
        except Exception as exc:          # never lose the merged result
            print(f"[DetailZones] seam refit skipped: {exc}")
            return False
        if not problems:
            return False
        self._render(merged)
        thread = SeamStitchThread(merged, problems, float(self._plan.dx), steps,
                                  str(w._device), parent=self,
                                  elongation_max_ratio=elongation_cap(getattr(w, "_settings", {})))
        thread.progress.connect(self._on_stitch_progress)
        thread.finished.connect(lambda: self._on_stitch_finished(thread))
        self._stitch = thread
        w._status.showMessage(f"Detail zones merged · refitting {len(problems)} seam(s) …")
        thread.start()
        return True

    @QtCore.Slot(int, int)
    def _on_stitch_progress(self, done: int, total: int) -> None:
        if self._active and self._stitch is not None:
            pct = 100.0 * done / max(1, total)
            self._w._progress_set(pct, f"Seam refit · {pct:.0f} %")

    def _on_stitch_finished(self, thread) -> None:
        if thread is not self._stitch or not self._active:
            return
        self._stitch = None
        thread.wait()
        if thread.error is not None or thread.result is None:
            print(f"[DetailZones] seam refit failed, keeping the merged fit: {thread.error}")
            self._complete(self._merged, seams=0)
            return
        print(f"[DetailZones] {thread.seams} seam(s) refitted in {thread.seconds:.1f} s")
        self._complete(thread.result, seams=thread.seams)

    # ── output ──────────────────────────────────────────────────────────
    def _render(self, params) -> None:
        w = self._w
        c, r, q, shape = params
        w._shape.render(w._viewer, c, r, q, shape)
        w._lbl_ell_count.setText(f"Count: {len(c)}")

    def _apply(self, params) -> None:
        w = self._w
        c, r, q, shape = params
        self._render(params)
        ellipsoids = EllipsoidSet(device=w._device)
        ellipsoids.set_parameters(c, r, q)
        w._ellipsoids = ellipsoids
        w._last_visual_shape = None if shape is None else np.asarray(shape, np.float32).copy()
        kind = getattr(w._shape, "id", "ellipsoid")
        if kind in ("ellipsoid", "superquadric"):
            w._fitted_primitive_type = kind
            try:
                w._fitted_shape_exponents = w._api_shape_exponents_array(
                    None if shape is None else shape[:, :2], len(c),
                    primitive_type=kind, allow_missing_ellipsoid=True)
            except ValueError:
                w._fitted_shape_exponents = None
