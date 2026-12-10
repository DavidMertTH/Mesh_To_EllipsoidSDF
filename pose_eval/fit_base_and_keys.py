"""Step 1 of the pose-model evaluation: base fit + morph keys with the real app.

Drives the complete MainWindow workflow ("Fit Base + Morph Poses") offscreen,
with the user's persisted settings, overridden only where the thesis
(Sec. 4.2, Tab. "Parameters of the adaptation to multiple poses") fixes a
value:  30 deg angle step, 90 % range coverage, 4 passes (-> 63 poses),
1000 steps per pose, morph keys as the morph method, centres refitted.
Nothing is written to the user's settings; results go to
pose_eval/out/<run>/.

    .venv/Scripts/python.exe pose_eval/fit_base_and_keys.py [run_name]
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets  # noqa: E402

import app_settings  # noqa: E402
from main_window import MainWindow  # noqa: E402
from native_morph_io import save_native_morph_fit  # noqa: E402
from pose_correctives import PoseCorrectiveWorker  # noqa: E402
from primitive_set_io import save_primitive_set  # noqa: E402
from rig_loader import load_rigged_mesh  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "tpose"
# Options (environment, so the original command line keeps working):
#   DPC_MESH         mesh file in meshes/ (default T-Pose.fbx)
#   DPC_BASE_ONLY=1  fit the base pose only (ablations), save base_primitive_set.json
#   DPC_LOCKED_ONLY=1  fit only the key set with locked centres
#   DPC_OVERRIDE     JSON {"advanced": {...}, "shared": {...}, "shape": {...}}
MESH_NAME = os.environ.get("DPC_MESH", "T-Pose.fbx")
BASE_ONLY = os.environ.get("DPC_BASE_ONLY") == "1"
LOCKED_ONLY = os.environ.get("DPC_LOCKED_ONLY") == "1"
OVERRIDE = json.loads(os.environ.get("DPC_OVERRIDE", "{}"))
OUT = Path(__file__).resolve().parent / "out" / RUN
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "fit_base_and_keys.log", "a", encoding="utf-8")


def log(*parts):
    line = time.strftime("%H:%M:%S ") + " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


#   DPC_GC_PER_KEY=1  free cached GPU memory before every pose SDF and log the memory per pose
#                     (the mannequin key fit grew by ~120 MB per pose until the GPU spilled)
if os.environ.get("DPC_GC_PER_KEY") == "1":
    import gc

    import torch
    import warp as wp
    from sdf_compute import SdfComputer

    try:
        wp.set_mempool_release_threshold("cuda:0", 0)
    except Exception as exc:  # noqa: BLE001
        log("[mem] mempool threshold not set:", exc)
    _compute_voxel_grid = SdfComputer.compute_voxel_grid
    _sdf_calls = [0]

    def _compute_voxel_grid_gc(self, *args, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        wp.synchronize()
        free, total = torch.cuda.mem_get_info()
        _sdf_calls[0] += 1
        log(f"[mem] SDF {_sdf_calls[0]}: {(total - free) / 2**20:.0f} MiB used, "
            f"torch reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB")
        return _compute_voxel_grid(self, *args, **kwargs)

    SdfComputer.compute_voxel_grid = _compute_voxel_grid_gc


advanced = app_settings.defaults()
if app_settings._FILE.exists():
    advanced.update(json.loads(app_settings._FILE.read_text(encoding="utf-8")))
panel = json.loads(app_settings._PANEL_FILE.read_text(encoding="utf-8")) \
    if app_settings._PANEL_FILE.exists() else {}
panel = copy.deepcopy(panel)
panel["shape"] = "superquadric"
panel.setdefault("shared", {}).update(
    morph_method="keys", morph_model="keys",
    systematic_step=30, systematic_coverage=90, systematic_passes=4, systematic_roots=False,
    morph_steps=1000, blowup_fraction=0.0, bone_aware=True, fit_scope="full",
    morph_context=1, morph_falloff=8.0, morph_smoothing=0.12,
    # Thesis Tab. base-fit parameters: n0 = 150, n_max = 200, 5000 steps, K = 300.
    num_ellipsoids=150, max_ellipsoids=200, max_steps=5000)
panel.setdefault("shapes", {}).setdefault("superquadric", {}).update(superfit_every=300)
panel["shared"].update(OVERRIDE.get("shared", {}))
panel["shapes"]["superquadric"].update(OVERRIDE.get("shape", {}))
# Thesis: keys refit centre (trust region rho_c), semi-axes, rotation and exponents.
advanced.update(pose_fit_position=True, pose_fit_rotation=True, pose_fit_scale=True,
                pose_fit_exponents=True, detail_zone_morph_poses=True,
                pose_fit_neutral_reference=True, pose_fit_live_preview=False)
if LOCKED_ONLY:
    advanced["pose_fit_position"] = False
advanced.update(OVERRIDE.get("advanced", {}))
(OUT / "mesh.txt").write_text(MESH_NAME, encoding="utf-8")
(OUT / "settings_used.json").write_text(json.dumps({"advanced": advanced, "panel": panel}, indent=1),
                                        encoding="utf-8")

timing = {}
orig_run_all = PoseCorrectiveWorker._run_all


NEUTRAL = []          # neutral reference (bind-pose refit) of every key run


def timed_run_all(worker):
    t0 = time.perf_counter()
    try:
        return orig_run_all(worker)
    finally:
        NEUTRAL.append(worker.neutral_reference)
        timing.setdefault("keys_runs_seconds", []).append(time.perf_counter() - t0)
        timing["keys_seconds"] = timing["keys_runs_seconds"][0]
        log(f"morph keys: {timing['keys_runs_seconds'][-1]:.0f} s")


app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_for(pred, timeout, what):
    deadline = time.monotonic() + timeout
    last = 0.0
    while not pred():
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() - last > 60:
            last = time.monotonic()
            log("…", what, "|", window._status.currentMessage()[:160])


with mock.patch.object(app_settings, "load", return_value=advanced), \
        mock.patch.object(app_settings, "load_panel", return_value=panel), \
        mock.patch.object(app_settings, "save_panel"), \
        mock.patch.object(app_settings, "save", create=True), \
        mock.patch.object(MainWindow, "_restore_workspace_layout", new=lambda self: False,
                          create=True), \
        mock.patch.object(MainWindow, "_save_workspace_layout", new=lambda self: None), \
        mock.patch.object(PoseCorrectiveWorker, "_run_all", new=timed_run_all), \
        mock.patch("main_window.default_morph_fit_path",
                   side_effect=lambda name: OUT / "morph_fit_autosave.json"):
    window = MainWindow(mesh_dir=OUT)
    window._settings = dict(window._settings, **{k: advanced[k] for k in (
        "pose_fit_position", "pose_fit_rotation", "pose_fit_scale", "pose_fit_exponents",
        "detail_zone_morph_poses", "pose_fit_neutral_reference", "pose_fit_live_preview")},
        **OVERRIDE.get("advanced", {}))
    rp = window._rig_panel
    # Offscreen the window is never shown, so isVisible() is False and the app
    # would silently switch bone-aware fitting off.  The rig group is not
    # hidden on purpose (isHidden() is False), so report it as visible.
    window._grp_rig.isVisible = lambda: not window._grp_rig.isHidden()
    rp._spin_morph_steps.setValue(1000)
    log("morph method:", rp.morph_method, "| morph steps:", rp.morph_steps,
        "| base steps:", window._spin_max_steps.value(),
        "| n0/max:", window._spin_num_ellipsoids.value(), window._spin_max_ellipsoids.value())

    t_sdf = time.perf_counter()
    if MESH_NAME.startswith("smplx:"):        # SMPL-X body, loaded like the app's SMPL-X tab does
        from common import load_rig
        rig = load_rig(MESH_NAME)
        t_sdf = time.perf_counter()           # the body build is not part of the fit
        window._load_smplx_rig(rig)
    else:
        mesh_path = ROOT / "meshes" / MESH_NAME
        rig = load_rigged_mesh(mesh_path)
        t_sdf = time.perf_counter()
        window._load_rigged_mesh(str(mesh_path), rig)
    wait_for(lambda: window._sdf_worker is None and not window._sdf_finalize_active, 900, "bind-pose SDF")
    timing["sdf_seconds"] = time.perf_counter() - t_sdf
    log("SDF ready; systematic poses:", len(rp.active_poses), "| rig group hidden:",
        window._grp_rig.isHidden(), "| bone-aware checked:", window._chk_bone_aware.isChecked(),
        "| bone centres:", None if window._bone_centers is None else len(window._bone_centers))

    t0 = time.perf_counter()
    if BASE_ONLY:
        from skeleton import Pose
        rp._btn_fit_base.click()
        wait_for(lambda: (rp.bone_local is not None and window._opt_worker is None
                          and not window._pending_base_assign_after_fit), 3600, "base fit")
        timing["base_seconds"] = time.perf_counter() - t0
        record = getattr(window, "_detail_zone_record", None)
        timing["detail_zones"] = 0 if record is None else len(record.zone_indices())
        timing["primitives"] = int(rp.bone_local.num_ellipsoids)
        save_primitive_set(OUT / "base_primitive_set.json", rig, rp.bone_local, base_pose=Pose.t_pose())
        (OUT / "fit_timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
        log(f"base only: {rp.bone_local.num_ellipsoids} primitives, {timing['base_seconds']:.0f} s")
        raise SystemExit(0)
    rp._btn_workflow.click()
    base_seen = [False]

    def done():
        if not base_seen[0] and rp.bone_local is not None:
            base_seen[0] = True
            timing["base_seconds"] = time.perf_counter() - t0
            log(f"base fit ready: {rp.bone_local.num_ellipsoids} primitives, {timing['base_seconds']:.0f} s")
        return (not rp._pose_training_running and window._pose_corrective_worker is None
                and window._opt_worker is None and window._pending_systematic_after_sdf is None
                and not window._pending_base_assign_after_fit
                and not window._pending_pose_corrective_after_base_fit
                and window._pose_correctives is not None)

    wait_for(done, 4 * 3600, "base + morph poses")
    library = window._pose_correctives
    timing["total_seconds"] = time.perf_counter() - t0
    log(f"done: {len(library.keys)} keys, {library.base.num_ellipsoids} primitives, "
        f"{timing['total_seconds']:.0f} s | {window._status.currentMessage()[:200]}")
    save_native_morph_fit(library, rig, OUT / "morph_fit.json")
    if LOCKED_ONLY:
        save_native_morph_fit(library, rig, OUT / "morph_fit_locked.json")
    if NEUTRAL and NEUTRAL[0] is not None:
        save_primitive_set(OUT / "neutral_reference.json", rig, NEUTRAL[0], base_pose=library.base_pose)
    save_primitive_set(OUT / "base_primitive_set.json", rig, library.base, base_pose=library.base_pose)
    record = getattr(window, "_detail_zone_record", None)
    timing["detail_zones"] = 0 if record is None else len(record.zone_indices())
    timing["keys"] = len(library.keys)
    timing["primitives"] = int(library.base.num_ellipsoids)
    (OUT / "fit_timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    log("saved", OUT)

    # Optional second key set on the same base and detail zones: centres locked
    # (the "Refit position" switch off, as in the persisted app settings).
    if "--locked" in sys.argv:
        window._settings = dict(window._settings, pose_fit_position=False)
        previous = library
        t1 = time.perf_counter()
        rp._btn_fit_morphs.click()
        wait_for(lambda: (window._pose_correctives is not None and window._pose_correctives is not previous
                          and not rp._pose_training_running and window._pose_corrective_worker is None),
                 4 * 3600, "morph poses, centres locked")
        locked = window._pose_correctives
        if locked.base is not library.base and not all(
                (a == b).all() for a, b in ((locked.base.local_centers, library.base.local_centers),
                                            (locked.base.local_radii, library.base.local_radii))):
            raise RuntimeError("the locked key set does not share the base")
        timing["keys_locked_seconds"] = time.perf_counter() - t1
        save_native_morph_fit(locked, rig, OUT / "morph_fit_locked.json")
        if len(NEUTRAL) > 1 and NEUTRAL[1] is not None:
            save_primitive_set(OUT / "neutral_reference_locked.json", rig, NEUTRAL[1], base_pose=locked.base_pose)
        (OUT / "fit_timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
        log(f"locked keys: {len(locked.keys)} keys, {timing['keys_locked_seconds']:.0f} s")
