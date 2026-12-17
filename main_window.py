"""
main_window.py — Application main window (fullscreen, three columns).

  ┌──────────────────────────┬──────────────────┬──────────────────┐
  │  3-D Viewport            │  Slice / Mesh     │  Options column  │
  │  (mesh + skeleton +      │  (tabbed)        │  (scrollable):   │
  │   ellipsoids, overlay)   │  ┌ Mesh tab ────┐│   Mesh, Training,│
  │                          │  │ rotation/blow││   Maintenance    │
  │                          │  │ + FBX/rig    ││   (merge/spawn/  │
  │                          │  └ panel ───────┘│    split), LR,   │
  │                          ├──────────────────┤   colours, Fit   │
  │                          │  Convergence +   │                  │
  │                          │  statistics      │                  │
  └──────────────────────────┴──────────────────┴──────────────────┘

Starts fullscreen (F11 / Esc to toggle).
Left:    mesh, skeleton bones and fitted ellipsoids share one GL scene with an
         in-viewport overlay (visibility toggles + render mode).
Middle:  a tabbed top panel (Slice / Mesh) over the convergence curve + run
         statistics.  The "Mesh" tab holds per-mesh rotation/blowup controls and
         the FBX/rig panel (shown only when a rigged mesh is loaded).
Right:   a scrollable options column — every selectable control, including
         on/off switches for the merge / spawn / split maintenance moves and
         the learning-rate parameters.
"""

from __future__ import annotations

import os
import inspect
import time
from pathlib import Path

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import warp as wp

import branding
import theme
import app_settings
from settings_dialog import SettingsDialog
import shape_plugins
from shape_plugins import (
    widget_value, set_widget_value, widget_change_signal, available_shapes,
)
from api_rig_space import (
    correct_unity_rig_space, rig_snapshot_error, validate_unity_rig_snapshot,
)
from mesh_io import load_and_prepare, load_and_prepare_arrays
from sdf_compute import (
    SdfComputer,
    SdfResult,
    sample_thickness_at_face_corners,
    sample_thickness_at_vertices,
)
from sdf_blowup import (
    BLOWUP_CARRIER_MARGIN_VOXELS,
    MAX_UI_THICKNESS_FRACTION,
    apply_thickness_relative_blowup,
    build_surface_carried_thickness,
    legacy_voxel_blowup_to_thickness_fraction,
    relative_blowup_extent_voxels,
    required_relative_sdf_margin,
    sparse_band_offsets,
)
from sdf_samples import sample_sdf_grid_normals
from api_server import ApiServer
from rig_ingest import (
    assign_ellipsoids_to_bones,
    build_skeleton_from_bones,
    sphere_name,
    world_to_bone_local_entries,
)
from bone_separation import partition_mesh_by_bone
from bonesep_controller import BoneSeparationController
from batched_fit import BatchedFitWorker
from ellipsoid import EllipsoidSet, SDF_QUILEZ, SDF_METHOD_NAMES, best_device
from viewer3d import SceneViewer3D
from humanoid_joint_limits import apply_humanoid_joint_limits
from region_budget import build_mesh_region_budget
from widgets import SdfSlicePanel
from optimization import OptimizationWorker
import detail_zone_preview
import detail_zone_stage
from pose_correctives import PoseCorrectiveLibrary, PoseCorrectiveWorker
from native_morph import NativeMorphDriver
from native_morph_io import default_morph_fit_path, load_native_morph_fit, save_native_morph_fit
import figure_export
import primitive_set_io
from morph_curve_panel import MorphCurvePanel
from morph_error import SurfaceErrorMeter
from morph_error_panel import MorphErrorPanel
from smplx_panel import SmplxPanel
from morph_function import JointFunctionModel
from direct_morph_fit import DirectFitSettings, DirectFunctionWorker
from rig_world_transform import RigWorldTransform
from run_tracker import RunTrackerPanel
from dashboard import DashboardPanel
from workspace_ui import (
    AnalysisDrawer, CollapsibleSection, FileDragChip, LiveFitStatus, PresetControl,
    SegmentedControl, StepBar, card_frame, muted_label, primary_button_style,
    secondary_button_style, section_label, stop_button_style, style_cards, workspace_colors,
)
from mesh_settings import MeshSettingsPanel, rotate_mesh, rotation_matrix
from joint_dof import joint_rotation_frames
from rig_panel import RigModePanel, try_load_rigged
from rig_loader import RiggedMesh
from skinning import deform_mesh
from bone_ellipsoid_mapper import (
    BoneEllipsoidMapper,
    BoneLocalEllipsoids,
    apply_attachment_parameter_transform,
    attachment_parameter_transform,
)
from bone_motion import build_rig_motion
from skeleton import Bone, Pose, Skeleton, mat4_compose, quat_from_matrix, quat_multiply

# Supported mesh file extensions (trimesh + glTF for rigged)
MESH_EXTENSIONS = {".obj", ".stl", ".ply", ".glb", ".gltf", ".off", ".dae", ".fbx"}

# Default mesh directory relative to this file
DEFAULT_MESH_DIR = Path(__file__).parent / "meshes"


def _bone_region_sparse_plan(
    dense_count: int,
    offsets: tuple[float, ...] | None = None,
) -> tuple[int, tuple[float, ...], int] | None:
    """Return a bounded sparse plan that stays smaller than a region grid."""
    dense_count = max(1, int(dense_count))
    if offsets is None:
        offsets = (-2.0, -1.0, 0.0, 1.0, 2.0)
    offsets = tuple(float(value) for value in offsets)
    coarse_n = 8
    coarse_budget = coarse_n ** 3
    target = int(0.75 * dense_count)
    surface_samples = (target - coarse_budget) // len(offsets)
    if surface_samples < 128:
        return None
    return int(surface_samples), offsets, coarse_n


def _estimate_sparse_sample_count(
    surface_samples: int,
    offsets: tuple[float, ...],
    coarse_n: int,
) -> int:
    """Conservative upper estimate for a bounded sparse sample cloud."""
    return int(surface_samples) * len(offsets) + int(coarse_n) ** 3


SDF_CANCELED = "canceled"


class _SdfCanceled(RuntimeError):
    """Internal sentinel used to stop SDF workers without reporting a crash."""


class SdfWorker(QtCore.QThread):
    """Runs ``SdfComputer.compute_voxel_grid`` off the GUI thread.

    The heavy Warp grid + thickness pass otherwise stalls the main thread; here
    it runs in a QThread and streams progress via the ``progress`` signal so the
    UI stays responsive and can show a progress bar.
    """

    progress = QtCore.Signal(float, str)   # fraction 0..1, status message
    done = QtCore.Signal(object)           # SdfResult
    failed = QtCore.Signal(str)

    def __init__(self, computer: SdfComputer, n: int, margin: float,
                 parent: QtCore.QObject | None = None, symmetry: bool = False,
                 thickness_max_resolution: int | None = 128,
                 compute_thickness: bool = True,
                 compute_blowup_thickness: bool = False,
                 compute_sparse_samples: bool = False,
                 max_dist: float | None = None,
                 sdf_blowup_fraction: float = 0.0,
                 sdf_blowup_capacity_fraction: float | None = None,
                 sdf_blowup_carrier_fraction: float | None = None,
                 sdf_guard_voxels_per_side: int | None = None,
                 transported_vertex_thickness: np.ndarray | None = None,
                 transported_face_corner_thickness: np.ndarray | None = None,
                 cache_vertex_points: np.ndarray | None = None,
                 cache_face_corner_vertices: np.ndarray | None = None,
                 cache_face_corner_faces: np.ndarray | None = None,
                 thin_surface_fraction: float | None = 0.30,
                 thickness_sampling_power: float | None = None):
        super().__init__(parent)
        self._computer = computer
        self._n = n
        self._margin = margin
        self._symmetry = symmetry
        self._thickness_max_resolution = thickness_max_resolution
        self._compute_thickness = bool(compute_thickness)
        if thickness_sampling_power is None:
            thickness_sampling_power = (
                0.30 if thin_surface_fraction is None
                else float(np.clip(
                    float(thin_surface_fraction), 0.0, 1.0)))
        thickness_sampling_power = float(thickness_sampling_power)
        if (not np.isfinite(thickness_sampling_power)
                or thickness_sampling_power < 0.0):
            raise ValueError(
                "thickness_sampling_power must be finite and non-negative")
        self._thickness_sampling_power = thickness_sampling_power
        if (transported_vertex_thickness is not None
                and transported_face_corner_thickness is not None):
            raise ValueError(
                "transported vertex and face-corner thickness are mutually "
                "exclusive")
        self._transported_vertex_thickness = None
        if transported_vertex_thickness is not None:
            transported = np.asarray(
                transported_vertex_thickness, dtype=np.float32).reshape(-1)
            if not np.isfinite(transported).all():
                raise ValueError(
                    "transported_vertex_thickness must be finite")
            if np.any(transported < 0.0):
                raise ValueError(
                    "transported_vertex_thickness must be nonnegative")
            self._transported_vertex_thickness = np.ascontiguousarray(
                transported, dtype=np.float32)
        self._transported_face_corner_thickness = None
        if transported_face_corner_thickness is not None:
            transported = np.asarray(
                transported_face_corner_thickness,
                dtype=np.float32,
            ).reshape(-1)
            if transported.size % 3 != 0:
                raise ValueError(
                    "transported_face_corner_thickness must contain three "
                    "values per face")
            if not np.isfinite(transported).all():
                raise ValueError(
                    "transported_face_corner_thickness must be finite")
            if np.any(transported < 0.0):
                raise ValueError(
                    "transported_face_corner_thickness must be nonnegative")
            self._transported_face_corner_thickness = np.ascontiguousarray(
                transported.reshape(-1, 3), dtype=np.float32)
        self._has_transported_thickness = bool(
            self._transported_vertex_thickness is not None
            or self._transported_face_corner_thickness is not None)
        self._compute_blowup_thickness = bool(
            compute_blowup_thickness
            and (compute_thickness
                 or self._has_transported_thickness))
        self._compute_sparse_samples = bool(compute_sparse_samples)
        self._cache_vertex_points = None
        if cache_vertex_points is not None:
            cache_points = np.asarray(
                cache_vertex_points, dtype=np.float32).reshape(-1, 3)
            if not np.isfinite(cache_points).all():
                raise ValueError("cache_vertex_points must be finite")
            self._cache_vertex_points = np.ascontiguousarray(
                cache_points, dtype=np.float32)
        if ((cache_face_corner_vertices is None)
                != (cache_face_corner_faces is None)):
            raise ValueError(
                "cache_face_corner_vertices and cache_face_corner_faces must "
                "be provided together")
        self._cache_face_corner_vertices = None
        self._cache_face_corner_faces = None
        if cache_face_corner_vertices is not None:
            cache_vertices = np.asarray(
                cache_face_corner_vertices, dtype=np.float32).reshape(-1, 3)
            cache_faces = np.asarray(
                cache_face_corner_faces, dtype=np.int32).reshape(-1, 3)
            if not np.isfinite(cache_vertices).all():
                raise ValueError("cache_face_corner_vertices must be finite")
            if (cache_faces.size
                    and (int(cache_faces.min()) < 0
                         or int(cache_faces.max()) >= len(cache_vertices))):
                raise ValueError(
                    "cache_face_corner_faces contain an out-of-range index")
            self._cache_face_corner_vertices = np.ascontiguousarray(
                cache_vertices, dtype=np.float32)
            self._cache_face_corner_faces = np.ascontiguousarray(
                cache_faces, dtype=np.int32)
        self._max_dist = max_dist
        self._sdf_blowup_fraction = float(sdf_blowup_fraction)
        if (not np.isfinite(self._sdf_blowup_fraction)
                or not -0.5 < self._sdf_blowup_fraction < 0.5):
            raise ValueError(
                "sdf_blowup_fraction magnitude must be smaller than 0.5")
        if (self._sdf_blowup_fraction != 0.0
                and not self._compute_thickness
                and not self._has_transported_thickness):
            raise ValueError(
                "non-zero sdf_blowup_fraction requires feature thickness")
        if self._sdf_blowup_fraction != 0.0:
            self._compute_blowup_thickness = True
        self._sdf_blowup_capacity_fraction = float(
            self._sdf_blowup_fraction
            if sdf_blowup_capacity_fraction is None
            else sdf_blowup_capacity_fraction
        )
        if (not np.isfinite(self._sdf_blowup_capacity_fraction)
                or not -0.5 < self._sdf_blowup_capacity_fraction < 0.5):
            raise ValueError(
                "sdf_blowup_capacity_fraction magnitude must be smaller than 0.5")
        self._sdf_blowup_carrier_fraction = float(
            self._sdf_blowup_capacity_fraction
            if sdf_blowup_carrier_fraction is None
            else sdf_blowup_carrier_fraction
        )
        if (not np.isfinite(self._sdf_blowup_carrier_fraction)
                or not -0.5 < self._sdf_blowup_carrier_fraction < 0.5):
            raise ValueError(
                "sdf_blowup_carrier_fraction magnitude must be smaller than 0.5")
        # Bounds capacity is unsigned and must cover both the baked transform
        # and the carrier that supplies it.
        self._sdf_blowup_capacity_fraction = max(
            abs(self._sdf_blowup_capacity_fraction),
            abs(self._sdf_blowup_fraction),
            abs(self._sdf_blowup_carrier_fraction),
        )
        self._sdf_guard_voxels_per_side = int(
            BLOWUP_CARRIER_MARGIN_VOXELS
            if sdf_guard_voxels_per_side is None
            and self._sdf_blowup_capacity_fraction != 0.0
            else (sdf_guard_voxels_per_side or 0)
        )
        if (self._sdf_guard_voxels_per_side < 0
                or (sdf_guard_voxels_per_side is not None
                    and float(self._sdf_guard_voxels_per_side)
                    != float(sdf_guard_voxels_per_side))):
            raise ValueError(
                "sdf_guard_voxels_per_side must be a non-negative integer")
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _raise_if_stopped(self) -> None:
        if self._stop_requested:
            raise _SdfCanceled(SDF_CANCELED)

    def _emit_progress(self, frac: float, msg: str) -> None:
        self._raise_if_stopped()
        self.progress.emit(float(frac), str(msg))
        self._raise_if_stopped()

    def run(self):
        try:
            self._raise_if_stopped()
            effective_margin = required_relative_sdf_margin(
                self._margin,
                self._sdf_blowup_capacity_fraction,
                self._n,
            )
            if self._compute_sparse_samples:
                def _grid_progress(f, m):
                    self._emit_progress(0.72 * float(f), str(m))
            else:
                def _grid_progress(f, m):
                    self._emit_progress(float(f), str(m))
            result = self._computer.compute_voxel_grid(
                n=self._n, margin=effective_margin,
                compute_thickness=self._compute_thickness,
                compute_blowup_thickness=self._compute_blowup_thickness,
                thickness_max_resolution=self._thickness_max_resolution,
                max_dist=self._max_dist,
                progress_cb=_grid_progress,
                symmetry=self._symmetry,
                blowup_thickness_fraction=(
                    self._sdf_blowup_carrier_fraction),
                guard_voxels_per_side=self._sdf_guard_voxels_per_side,
                vertex_thickness=(
                    self._transported_vertex_thickness
                    if (not self._compute_sparse_samples
                        or self._sdf_blowup_fraction != 0.0)
                    else None),
                face_corner_thickness=(
                    self._transported_face_corner_thickness
                    if (not self._compute_sparse_samples
                        or self._sdf_blowup_fraction != 0.0)
                    else None),
            )
            self._raise_if_stopped()
            if self._compute_sparse_samples:
                samples = None
                dense_count = int(np.prod(np.asarray(result.grid).shape))
                blowup_thickness = getattr(
                    result, "blowup_thickness", None)
                if blowup_thickness is None:
                    blowup_thickness = result.thickness
                local_blowup_vox = relative_blowup_extent_voxels(
                    self._sdf_blowup_fraction,
                    blowup_thickness,
                    float(result.dx),
                )
                offsets = sparse_band_offsets(
                    local_blowup_vox,
                    base_offsets=(-2.0, -1.0, 0.0, 1.0, 2.0),
                )
                sparse_plan = _bone_region_sparse_plan(
                    dense_count, offsets=offsets)
                # A transported surface field needs the sparse path even for a
                # very small or extremely anisotropic grid.  Keeping a minimum
                # surface cloud is still much cheaper than rebuilding feature
                # thickness, and preserves the loss weighting exactly.
                if (sparse_plan is None
                        and self._has_transported_thickness):
                    sparse_plan = (128, tuple(offsets), 8)
                estimated_sparse = (
                    _estimate_sparse_sample_count(*sparse_plan)
                    if sparse_plan is not None else dense_count + 1
                )
                if (sparse_plan is not None
                        and (estimated_sparse < dense_count
                             or self._has_transported_thickness)):
                    surface_samples, offsets_vox, coarse_n = sparse_plan

                    def _sparse_progress(f, m):
                        self._emit_progress(
                            0.72 + 0.28 * float(f),
                            f"sparse · {m}",
                        )

                    samples = self._computer.compute_sparse_samples(
                        n=int(result.n),
                        margin=effective_margin,
                        surface_samples=surface_samples,
                        offsets_vox=offsets_vox,
                        coarse_n=coarse_n,
                        progress_cb=_sparse_progress,
                        thickness_result=result,
                        vertex_thickness=(
                            self._transported_vertex_thickness),
                        face_corner_thickness=(
                            self._transported_face_corner_thickness),
                        thickness_sampling_power=(
                            self._thickness_sampling_power),
                    )
                    if self._sdf_blowup_fraction != 0.0:
                        adjusted_grid = apply_thickness_relative_blowup(
                            result.grid,
                            self._sdf_blowup_fraction,
                            blowup_thickness,
                        )
                        adjusted_normals = sample_sdf_grid_normals(
                            adjusted_grid,
                            result.origin,
                            float(result.dx),
                            samples.points,
                        )
                        samples = samples.with_thickness_relative_offset(
                            self._sdf_blowup_fraction,
                            normals=adjusted_normals,
                        )
                    if (samples.size >= dense_count
                            and not self._has_transported_thickness):
                        samples = None
                else:
                    self._emit_progress(
                        1.0,
                        f"SDF done (dense training; sparse {estimated_sparse:,} >= dense {dense_count:,})",
                    )
                self._raise_if_stopped()
                setattr(result, "_sparse_samples", samples)
                setattr(result, "_sparse_samples_computed", True)
                setattr(
                    result,
                    "_sparse_thickness_sampling_power",
                    self._thickness_sampling_power,
                )
                setattr(
                    result,
                    "_sparse_blowup_fraction",
                    self._sdf_blowup_fraction,
                )
            if self._sdf_blowup_fraction != 0.0:
                blowup_thickness = getattr(
                    result, "blowup_thickness", None)
                if blowup_thickness is None:
                    blowup_thickness = result.thickness
                result.grid = apply_thickness_relative_blowup(
                    result.grid,
                    self._sdf_blowup_fraction,
                    blowup_thickness,
                )
                if blowup_thickness is not None:
                    # Loss weighting must include the moved exterior band.
                    result.thickness = blowup_thickness
            setattr(
                result, "_sdf_blowup_applied_fraction",
                self._sdf_blowup_fraction)
            setattr(
                result, "_sdf_blowup_fraction",
                self._sdf_blowup_fraction)
            setattr(
                result, "_sdf_blowup_capacity_fraction",
                max(
                    abs(self._sdf_blowup_capacity_fraction),
                    (min(
                        MAX_UI_THICKNESS_FRACTION,
                        0.5 * float(effective_margin))
                     if self._sdf_guard_voxels_per_side
                     >= int(BLOWUP_CARRIER_MARGIN_VOXELS) else 0.0),
                ),
            )
            if (self._cache_vertex_points is not None
                    and result.thickness is not None):
                def _cache_progress(_frac, msg):
                    self._emit_progress(
                        1.0,
                        f"Caching surface feature thickness · {msg}",
                    )

                _cache_progress(0.0, "Preparing vertices")
                setattr(
                    result,
                    "_pose_vertex_thickness",
                    sample_thickness_at_vertices(
                        result,
                        self._cache_vertex_points,
                        progress_cb=_cache_progress,
                    ),
                )
            if (self._cache_face_corner_vertices is not None
                    and result.thickness is not None):
                def _face_cache_progress(_frac, msg):
                    self._emit_progress(
                        1.0,
                        f"Caching surface feature thickness · {msg}",
                    )

                _face_cache_progress(0.0, "Preparing face-corner probes")
                setattr(
                    result,
                    "_pose_face_corner_thickness",
                    sample_thickness_at_face_corners(
                        result,
                        self._cache_face_corner_vertices,
                        self._cache_face_corner_faces,
                        progress_cb=_face_cache_progress,
                    ),
                )
            self._raise_if_stopped()
            self.done.emit(result)
        except _SdfCanceled:
            self.failed.emit(SDF_CANCELED)
        except Exception as e:                       # surfaced on the GUI thread
            self.failed.emit(str(e))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, mesh_dir: Path | str | None = None, progress=None):
        super().__init__()
        self.setWindowTitle("Mesh → Ellipsoid SDF Approximation")

        # Optional 0..1 progress callback (used by the startup splash screen).
        # Accepts a fraction plus a short status message for the splash's bottom
        # line; degrades gracefully if the callback takes only a fraction.
        def _tick(frac: float, msg: str = "") -> None:
            if progress is None:
                return
            try:
                progress(frac, msg)
            except TypeError:
                progress(frac)

        self._mesh_dir = Path(mesh_dir) if mesh_dir else DEFAULT_MESH_DIR
        self._mesh_dir.mkdir(parents=True, exist_ok=True)

        # Meshes loaded this session from *outside* the mesh dir (drag-and-drop
        # of an external file, or a mesh pushed in over the Unity/HTTP API).
        # They are added to the selector so they stay selectable; this list lets
        # a folder rescan re-add them instead of dropping them.
        #   _extra_mesh_paths : {normalised-key → original path} of dropped
        #     external files (the original path preserves the display casing)
        #   _special_mesh_loaders : data-key → callable that re-displays a
        #     non-file mesh (e.g. the in-memory Unity mesh)
        self._extra_mesh_paths: dict = {}
        self._special_mesh_loaders: dict = {}
        self._special_mesh_labels: dict = {}
        self._unity_mesh_cache: dict = {}

        wp.init()
        self._device = best_device()
        _tick(0.20, "Initializing GPU …")

        self._sdf = SdfComputer(device=self._device)
        self._ellipsoids: EllipsoidSet | None = None
        self._fitted_primitive_type: str = "ellipsoid"
        self._fitted_shape_exponents: np.ndarray | None = None
        # Raw per-primitive shape array of the last rendered optimizer frame
        # ((N,2) exponents, or (N,4) with bend), reused by the detail-zone stage.
        self._last_visual_shape: np.ndarray | None = None
        # Detail zones: the plan made for the next full-object fit, the plan of
        # the running global fit, and the zone stage that runs after it.
        self._detail_zone_plan_pending = None
        self._detail_zone_plan = None
        self._detail_zone_stage = None

        self._last_mesh_result: SdfResult | None = None

        # ── Headless/Unity API state ────────────────────────────────────────
        # When a fit is driven over the HTTP API instead of the GUI, these track
        # the in-flight job so the SDF-done / step / finished slots can chain
        # compute → fit → result and report progress back to the API client.
        self._api_server: ApiServer | None = None
        self._api_job_id: str | None = None
        self._api_stage: str | None = None        # None | "sdf" | "fit" | "correctives" | "canceled"
        self._api_norm = None                     # NormalizationTransform
        self._api_options: dict | None = None
        self._api_last = None                     # (centers, radii, rotations, eps)
        self._api_local_last = None               # optimized bone-local parameters
        self._api_symmetry = None                 # detected base-fit mirror layout
        self._api_fit_existing: bool = False
        self._api_initial_ellipsoids = None       # normalized (centers, radii, rotations, eps)
        self._api_initial_ellipsoid_meta = None   # Unity ids/names/bones for fit-pose
        self._api_primitive_type: str = "ellipsoid"
        self._api_shape_fit_kwargs: dict = {"primitive_shape": "ellipsoid"}
        self._api_train_correctives: bool = False
        self._api_pose_corrective_source: str | None = None
        self._api_pending_base_result: dict | None = None
        # Synthetic pose batches favor throughput over live visualization.  The
        # numerical SDF/fit path stays identical; only GUI-only work is skipped.
        self._api_batch_pipeline: bool = False
        self._api_preview_last_step: int = -1
        self._api_preview_last_time: float = 0.0
        self._api_progress_last_time: float = 0.0
        self._api_cached_raw_faces: np.ndarray | None = None
        self._api_cached_oriented_faces: np.ndarray | None = None
        self._api_cached_vertex_count: int = -1
        # Feature thickness belongs to stable surface regions, not to one
        # skinned pose.  A batch stores it once in Unity/original length units
        # and re-normalizes it for every following pose.
        self._api_pose_thickness_cache: dict | None = None
        self._api_batch_id: str | None = None
        self._api_pose_index: int | None = None
        self._api_verts = None                    # original (un-normalized) verts
        self._api_rig: dict | None = None         # Unity skinning payload
        self._api_rig_validation: dict | None = None
        self._api_base_pose: Pose | None = None
        self._api_unity_pose_frames: bool = False

        # Bone Separation: parallel (batched) controller.  ``_bonesep_ctl`` is the
        # orchestration state machine (None when idle); ``_batched_worker`` is the
        # single Adam loop fitting all bones at once; ``_region_sdf_active`` routes
        # the shared SDF worker's result to the controller during precompute.
        self._bonesep_ctl: BoneSeparationController | None = None
        self._batched_worker: BatchedFitWorker | None = None
        self._region_sdf_active: bool = False
        self._bonesep_on_complete = None
        self._bonesep_is_api: bool = False
        self._bonesep_fit_kwargs: dict = {}
        self._bonesep_sdf_blowup_fraction: float = 0.0
        # Dedicated SDF computer/worker for the region-SDF precompute phase, kept
        # separate from ``self._sdf`` so per-bone grids never clobber the loaded
        # mesh's grid, slice view or viewport volume.
        self._region_sdf: SdfComputer | None = None
        self._region_sdf_worker: SdfWorker | None = None
        # Sequential per-bone fit (reverted from the batched all-bones loop): one
        # bone is fitted fully on its own region SDF with the single-bone
        # ``OptimizationWorker`` before the next bone's SDF is computed.
        self._region_fit_worker: OptimizationWorker | None = None
        self._region_fit_active: bool = False
        self._region_last_params = None            # (centers, radii, rotations)
        # Ellipsoids of the bones already fitted this run, kept so the viewport
        # shows the GROWING union (finished bones + current bone in progress)
        # instead of resetting to just the current bone every frame.
        self._bonesep_done_c: list = []
        self._bonesep_done_r: list = []
        self._bonesep_done_q: list = []

        # Mesh-Blowup preview: cached per-bone submeshes + their centroids for
        # the exploded region view (None when no preview is active).
        self._region_parts: list | None = None
        self._region_centroids: np.ndarray | None = None
        self._region_global_center: np.ndarray | None = None
        self._region_colors: np.ndarray | None = None

        # Single unified viewport: mesh + skeleton + ellipsoids together.
        self._viewer = SceneViewer3D()
        self._viewer.connect_ellipsoid_metric_changed(self._on_view_ellipsoid_metric_changed)
        # Clicked primitives show the bone they are assigned to.
        self._viewer.set_primitive_info_provider(self._primitive_bone_info)
        self._active_ellipsoid_metric = self._viewer.ellipsoid_metric_mode()
        # The Slice panel shows the mesh SDF or the color-coded fit error.
        # Without a CUDA GPU the n³ SDF runs on the CPU, so start at a much
        # smaller default grid (128 vs 512).
        self._cpu_only = not str(self._device).startswith("cuda")
        self._mesh_sdf_panel = SdfSlicePanel(
            default_n=128 if self._cpu_only else 512)
        self._mesh_sdf_panel.set_error_source_provider(
            self._viewer.slice_ellipsoid_parameters)
        self._viewer.connect_slice_data_changed(
            self._mesh_sdf_panel.refresh_error_slice)
        # Visual-refresh cadence (steps between viewport/dashboard updates).  On
        # GPU each emit forces a device sync + readback, so a wider stride (20)
        # keeps throughput up; on CPU steps are slow, so refresh more often (5)
        # for responsiveness — the sync is essentially free there.
        self._report_every = 5 if self._cpu_only else 20

        self._run_tracker = RunTrackerPanel()
        # Compact live status board (cards + mini graphs); complements the tracker.
        self._dashboard = DashboardPanel()
        # Per-mesh adjustments: live SDF blowup + bone-region preview.
        self._mesh_settings = MeshSettingsPanel()
        self._base_verts: np.ndarray | None = None       # loaded mesh
        self._base_faces: np.ndarray | None = None
        # Global display rotation (degrees) about a fixed pivot.  There is no
        # UI for it any more, so GUI fits keep it at zero; the transform
        # helpers stay so every pose/primitive path remains consistent.
        self._mesh_rotation = (0.0, 0.0, 0.0)
        self._mesh_rot_center: np.ndarray | None = None

        # ── Rig mode (modular) ──
        self._rig_panel = RigModePanel()

        self._status = self.statusBar()
        # Bottom-right progress area: a label saying what's happening (left) +
        # a wide, theme-coloured progress bar (right).  Added in this order so
        # the label sits immediately to the LEFT of the bar.
        self._progress_label = QtWidgets.QLabel("")
        self._progress_label.setVisible(False)
        self._status.addPermanentWidget(self._progress_label)

        self._sdf_progress = QtWidgets.QProgressBar()
        # High internal resolution (0..1000, not 0..100) so the animated fill
        # moves smoothly instead of in 1 % integer jumps.
        self._sdf_progress.setRange(0, 1000)
        self._sdf_progress.setMinimumWidth(320)
        self._sdf_progress.setMaximumWidth(480)
        # The built-in percentage text (dark-on-purple) is hard to read; show
        # it in the left label instead (always on the neutral status-bar bg).
        self._sdf_progress.setTextVisible(False)
        self._sdf_progress.setVisible(False)
        self._status.addPermanentWidget(self._sdf_progress)

        # Smoothly interpolate (lerp) the bar between successive values instead
        # of snapping — animates the int ``value`` property in the background.
        # The left label's percentage rides the same animation (see
        # _update_progress_label) so the number counts up smoothly too.
        self._progress_msg = ""
        self._progress_anim = QtCore.QPropertyAnimation(
            self._sdf_progress, b"value", self)
        self._progress_anim.setDuration(320)
        self._progress_anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._progress_anim.valueChanged.connect(self._update_progress_label)

        # Second bar: the overall Bone-Separation progress (how many bone regions
        # are done), shown to the RIGHT of the per-bone bar above.  Only visible
        # during a bone-separation run; the per-bone bar tracks the current bone.
        self._overall_label = QtWidgets.QLabel("")
        self._overall_label.setVisible(False)
        self._status.addPermanentWidget(self._overall_label)
        self._overall_progress = QtWidgets.QProgressBar()
        self._overall_progress.setRange(0, 1000)
        self._overall_progress.setMinimumWidth(220)
        self._overall_progress.setMaximumWidth(320)
        self._overall_progress.setTextVisible(False)
        self._overall_progress.setVisible(False)
        self._status.addPermanentWidget(self._overall_progress)
        self._overall_msg = ""
        self._overall_anim = QtCore.QPropertyAnimation(
            self._overall_progress, b"value", self)
        self._overall_anim.setDuration(320)
        self._overall_anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._overall_anim.valueChanged.connect(self._update_overall_label)

        self._style_progress_bar()
        self._sdf_worker: SdfWorker | None = None
        self._worker_generation: int = 0
        self._sdf_worker_generation: int = 0
        self._sdf_finalize_generation: int = 0
        self._sdf_finalize_active: bool = False
        self._sdf_cancel_message: str | None = None
        self._pending_blowup_capacity_fraction: float = 0.0

        # ── Shape plugins (multi-shape fitting infrastructure) ──
        # Each plugin owns its shape-specific options + how they map to the
        # optimiser.  Only EllipsoidShape is implemented; others are greyed-out
        # placeholders.  Must exist before _build_layout (the options column
        # builds the shape selector + mounts the active shape's widgets).
        self._shapes = available_shapes()
        self._shapes_by_id = {s.id: s for s in self._shapes}
        self._shape = next((s for s in self._shapes if s.available), self._shapes[0])

        # Advanced fitting / maintenance settings must exist before
        # _build_layout(), because the default mesh load can immediately kick
        # off an SDF computation that reads SDF/thickness settings.
        self._settings = app_settings.load()
        # Read the panel state before the default mesh starts its worker.  In
        # particular this lets a persisted non-zero blowup build its carrier in
        # that worker, instead of doing the expensive first build later in the
        # GUI thread during result finalization.
        self._startup_panel_state = app_settings.load_panel()
        self._startup_blowup_fraction: float | None = None
        try:
            _startup_shared = self._startup_panel_state.get("shared", {})
            if (isinstance(_startup_shared, dict)
                    and "sdf_grid_n" in _startup_shared):
                set_widget_value(
                    self._mesh_sdf_panel.spin_n, "int",
                    _startup_shared["sdf_grid_n"])
            if "blowup_fraction" in _startup_shared:
                self._startup_blowup_fraction = float(
                    _startup_shared["blowup_fraction"])
            elif "blowup" in _startup_shared:
                self._startup_blowup_fraction = (
                    legacy_voxel_blowup_to_thickness_fraction(
                        float(_startup_shared["blowup"])))
            if (self._startup_blowup_fraction is not None
                    and not np.isfinite(self._startup_blowup_fraction)):
                self._startup_blowup_fraction = None
        except (AttributeError, TypeError, ValueError):
            self._startup_blowup_fraction = None
        self._settings_dialog: SettingsDialog | None = None
        _tick(0.45, "Loading 3-D viewport & panels …")

        self._build_layout()
        self._viewer.configure_pose_fit_colors(self._settings)
        _tick(0.80, "Building interface …")
        self._build_toolbar()
        _tick(0.92, "Building toolbar …")
        self._connect_signals()
        _tick(1.0, "Done")

        self._opt_worker: OptimizationWorker | None = None
        self._opt_worker_generation: int = 0
        self._opt_cancel_requested = False
        self._opt_cancel_message: str | None = None
        # Live-render decoupling: the optimizer can emit ``step_visual`` far faster
        # than the GUI can render (tiny bones in Bone-Separation hit ~800 steps/s).
        # Doing the heavy work (3D rebuild, dashboard re-plot, animated progress
        # bars) in the signal slot floods the GUI event queue and freezes the UI
        # (Stop needs dozens of clicks).  Instead the slot only *stashes* the
        # latest frame; a GUI-thread timer renders it at a fixed rate, so the
        # update cost is bounded no matter how fast the optimizer runs.
        self._pending_visual: tuple | None = None
        self._visual_timer = QtCore.QTimer(self)
        self._visual_timer.setInterval(45)               # ~22 FPS GUI refresh
        self._visual_timer.timeout.connect(self._flush_visual)
        self._brand_icon_timer = QtCore.QTimer(self)
        self._brand_icon_timer.setSingleShot(True)
        self._brand_icon_timer.setInterval(250)
        self._brand_icon_timer.timeout.connect(self._update_brand_icon)
        self._color_dialog_active = False
        self._applying_theme = False
        self._last_theme_signature = None
        self._pose_corrective_worker: PoseCorrectiveWorker | None = None
        self._pose_correctives: PoseCorrectiveLibrary | None = None
        self._morph_driver: NativeMorphDriver | None = None
        # (library, key count, model or None): joint functions fitted to the keys
        self._joint_function = None
        self._error_meter: SurfaceErrorMeter | None = None
        self._rig_transform: RigWorldTransform | None = None
        self._morph_preview_timer = QtCore.QTimer(self)
        self._morph_preview_timer.setInterval(33)
        self._morph_preview_timer.timeout.connect(self._on_morph_preview_tick)
        self._morph_last_tick = time.perf_counter()
        self._pending_systematic_after_sdf = None
        self._pending_full_fit_after_sdf = None
        self._fitted_primitive_rotation = (0.0, 0.0, 0.0)
        self._native_sdf_context = None
        self._fitted_primitive_context = None
        self._pose_corrective_cancel_requested = False
        self._pose_corrective_cancel_message: str | None = None
        self._pose_corrective_last_error: str | None = None
        self._pending_pose_visual: tuple | None = None
        self._pose_visual_timer = QtCore.QTimer(self)
        self._pose_visual_timer.setInterval(45)
        self._pose_visual_timer.timeout.connect(self._flush_pose_corrective_visual)
        self._pending_pose_corrective_after_base_fit = False
        self._pending_base_assign_after_fit = False
        self._pending_systematic_fit_morphs = True
        self._current_mesh_name: str = ""
        self._current_sdf_mode: int = SDF_QUILEZ
        # Bind-pose bone centres for the bone-awareness penalty (rigged meshes).
        self._bone_centers: np.ndarray | None = None
        self._bone_expected_counts: np.ndarray | None = None

        # Rig pose scrubbing: switching poses updates the view instantly while
        # the (heavy n³) SDF recompute is debounced + run async, so dragging
        # through poses stays real-time instead of blocking on every step.
        self._pending_pose_mesh: tuple | None = None
        self._pose_sdf_timer = QtCore.QTimer(self)
        self._pose_sdf_timer.setSingleShot(True)
        self._pose_sdf_timer.setInterval(200)   # ms after the user settles
        self._pose_sdf_timer.timeout.connect(self._recompute_pose_sdf)
        self._suppress_pose_sdf_recompute = False

        self._mesh_settings.blowupChanged.connect(
            self._on_sdf_blowup_changed)
        self._mesh_settings.regionPreviewToggled.connect(
            self._on_region_preview_toggled)
        self._mesh_settings.regionBlowupChanged.connect(
            self._on_region_blowup_changed)

        # Restore the right-hand options panel from the last session and keep it
        # persisted on every change (panel_settings.json).
        self._init_panel_persistence()
        # Model loading can start workers and emit rig signals. All callbacks,
        # timers and restored settings must exist before loading the default.
        self._load_default_mesh()

    # ── workflow workspace: top bar, step pages, analysis drawer ──────────
    #
    # The window follows the fitting workflow instead of free docks:
    #   top bar   — mesh selector, the steps (Mesh → Fit → Motion → Export),
    #               live fit status, Stop and the one primary action of the step
    #   centre    — the 3-D view (with the animation timeline for rigs) and an
    #               inspector beside it that shows the current step's page;
    #               every page keeps expert knobs in a collapsed "Advanced" part
    #   bottom    — the analysis drawer (progress graphs, SDF slice, runs,
    #               morph curves, pose error), folded to its tab row by default
    # Motion and Export only appear for rigged models (both need a rig).

    _WORKSPACE_KEY = "workspace/v2"
    _INSPECTOR_WIDTH = 340
    _STEPS = (
        ("mesh", "Mesh", "Load a mesh, a rigged model or an SMPL-X body; its SDF is computed"),
        ("fit", "Fit", "Fit the primitives to the mesh (the base pose for rigs)"),
        ("motion", "Motion", "Make the primitives follow the joints (rigged models)"),
        ("export", "Export", "Save the primitive set for Unity and the Blender add-on"),
    )
    # Optimizer steps of the base-fit quality presets (all ≥ 3000 steps).
    _QUALITY_PRESETS = (
        ("Fast", 3000, "3000 optimizer steps: a quick look"),
        ("Balanced", 5000, "5000 optimizer steps"),
        ("Best", 8000, "8000 optimizer steps: slowest, lowest error"),
    )

    def _build_layout(self):
        """Build the workflow workspace (see the comment above)."""
        self._build_option_widgets()
        self._morph_curves = MorphCurvePanel()
        self._morph_error = MorphErrorPanel()
        self._smplx_panel = SmplxPanel()
        self._smplx_panel.rigReady.connect(self._load_smplx_rig)
        self._smplx_panel.previewReady.connect(self._preview_smplx_body)

        # Widgets that belong to no visible page (the rig panel's frame and its
        # per-step fit buttons, which the top bar drives) live in a holder that
        # is never shown, so a stray setVisible(True) cannot pop them up.
        self._hidden_holder = QtWidgets.QWidget(self)
        self._hidden_holder.hide()
        self._rig_panel.setParent(self._hidden_holder)
        self._btn_open_dir.setParent(self._hidden_holder)
        self._btn_fit.setParent(self._hidden_holder)
        self._btn_stop.setParent(self._hidden_holder)

        centre = QtWidgets.QWidget(self)
        centre.setObjectName("WorkspaceCentre")
        outer = QtWidgets.QVBoxLayout(centre)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(MainWindow._build_top_bar(self))

        self._inspector = QtWidgets.QStackedWidget()
        self._inspector.setMinimumWidth(280)
        self._step_pages = {}
        for key, builder in (("mesh", MainWindow._build_mesh_page),
                             ("fit", MainWindow._build_fit_page),
                             ("motion", MainWindow._build_motion_page),
                             ("export", MainWindow._build_export_page)):
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            scroll.setWidget(builder(self))
            self._step_pages[key] = scroll
            self._inspector.addWidget(scroll)

        viewport = QtWidgets.QWidget()
        viewport_layout = QtWidgets.QVBoxLayout(viewport)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.setSpacing(0)
        viewport_layout.addWidget(self._viewer.widget, 1)
        viewport_layout.addWidget(self._rig_panel.transport_bar)
        self._rig_panel.transport_bar.setVisible(False)

        self._upper_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self._upper_split.setObjectName("WorkspaceUpperSplit")
        self._upper_split.addWidget(viewport)
        self._upper_split.addWidget(self._inspector)
        self._upper_split.setStretchFactor(0, 1)
        self._upper_split.setStretchFactor(1, 0)
        self._upper_split.setCollapsible(0, False)
        self._upper_split.setCollapsible(1, False)

        self._analysis = AnalysisDrawer("Analysis")
        self._analysis.add_page("dashboard", self._dashboard, "Progress")
        self._analysis.add_page("slice", self._mesh_sdf_panel, "SDF slice")
        self._analysis.add_page("runs", self._run_tracker, "Runs")
        self._analysis.add_page("morph_curves", self._morph_curves, "Morph curves")
        self._analysis.add_page("pose_error", self._morph_error, "Pose error")

        self._main_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self._main_split.setObjectName("WorkspaceMainSplit")
        self._main_split.addWidget(self._upper_split)
        self._main_split.addWidget(self._analysis)
        self._main_split.setStretchFactor(0, 1)
        self._main_split.setStretchFactor(1, 0)
        self._main_split.setCollapsible(0, False)
        self._main_split.setCollapsible(1, False)
        outer.addWidget(self._main_split, 1)
        self.setCentralWidget(centre)

        self._layout_settings = QtCore.QSettings("EllipSDF", "MeshToEllipsoidSDF")
        self._analysis_height = 320
        self._workspace_sized = False
        self._analysis.openChanged.connect(
            lambda open_: MainWindow._on_analysis_open_changed(self, open_))
        self._dashboard.statusChanged.connect(
            lambda text, frac: self._live_status.set_status(
                text, None if frac < 0 else frac))

        # Primary action and done marks follow the buttons they stand for.
        self._workflow_refresh_timer = QtCore.QTimer(self)
        self._workflow_refresh_timer.setSingleShot(True)
        self._workflow_refresh_timer.setInterval(0)
        self._workflow_refresh_timer.timeout.connect(
            lambda: MainWindow._refresh_workflow_state(self))
        # While work runs, look again now and then (one pending poll at most).
        self._workflow_poll_timer = QtCore.QTimer(self)
        self._workflow_poll_timer.setSingleShot(True)
        self._workflow_poll_timer.setInterval(400)
        self._workflow_poll_timer.timeout.connect(self._schedule_workflow_refresh)
        panel = self._rig_panel
        for button in (self._btn_fit, self._btn_stop, panel._btn_fit_base,
                       panel._btn_fit_morphs, panel._btn_save_set,
                       panel._btn_workflow):
            button.installEventFilter(self)
        panel._cmb_morph_method.currentIndexChanged.connect(
            self._schedule_workflow_refresh)
        self._cmb_fit_scope.currentIndexChanged.connect(
            self._schedule_workflow_refresh)

        MainWindow._set_rig_ui(self, False)
        MainWindow._restore_workspace_state(self)
        self._style_workspace()

        # File: meshes and primitive sets (primitives + joint curves).
        self._file_menu = self.menuBar().addMenu("File")
        act_open_mesh = self._file_menu.addAction(
            "Open mesh…", lambda: MainWindow._on_open_mesh_file(self))
        act_open_mesh.setShortcut(QtGui.QKeySequence("Ctrl+Shift+O"))
        self._file_menu.addAction("Show mesh folder", self._open_mesh_dir)
        self._file_menu.addSeparator()
        act_open_set = self._file_menu.addAction(
            "Open primitive set…", lambda: MainWindow._on_open_primitive_set(self))
        act_open_set.setShortcut(QtGui.QKeySequence.Open)
        act_save_set = self._file_menu.addAction(
            "Save primitive set…", lambda: MainWindow._on_save_primitive_set(self))
        act_save_set.setShortcut(QtGui.QKeySequence.Save)
        # 'Settings' is a clickable menu-bar entry (not a submenu) that opens a
        # dialog with every detailed fitting knob + theme colours.
        self._settings_action = self.menuBar().addAction(
            "Settings", self._open_settings_dialog)
        self._scan_mesh_dir()

    # ── top bar ──────────────────────────────────────────────────────────

    def _build_top_bar(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QFrame()
        bar.setObjectName("WorkspaceTopBar")
        self._top_bar = bar
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(6)

        self._mesh_combo.setMinimumWidth(180)
        self._mesh_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self._mesh_combo.setToolTip(
            "Meshes in the meshes/ folder (and files opened this session).\n"
            "Drop a mesh file onto the 3-D view to open it.")
        row.addWidget(self._mesh_combo)
        self._btn_refresh.setText("↻")
        self._btn_refresh.setFixedWidth(30)
        row.addWidget(self._btn_refresh)
        self._btn_open_mesh = QtWidgets.QPushButton("Open…")
        self._btn_open_mesh.setToolTip("Open a mesh file (Ctrl+Shift+O)")
        self._btn_open_mesh.clicked.connect(lambda: MainWindow._on_open_mesh_file(self))
        row.addWidget(self._btn_open_mesh)
        row.addSpacing(14)

        self._step_bar = StepBar(self._STEPS)
        self._step_bar.stepSelected.connect(
            lambda key: MainWindow._show_step(self, key))
        row.addWidget(self._step_bar)
        row.addStretch(1)

        self._live_status = LiveFitStatus()
        row.addWidget(self._live_status)
        self._btn_stop_top = QtWidgets.QPushButton("■ Stop")
        self._btn_stop_top.setToolTip("Stop the running fit")
        self._btn_stop_top.clicked.connect(lambda: self._on_stop_clicked())
        self._btn_stop_top.setVisible(False)
        row.addWidget(self._btn_stop_top)
        self._btn_fit_all = QtWidgets.QPushButton("▶▶ Fit all")
        self._btn_fit_all.setMinimumWidth(110)
        self._btn_fit_all.clicked.connect(lambda: MainWindow._on_fit_all(self))
        self._btn_fit_all.setVisible(False)
        row.addWidget(self._btn_fit_all)
        self._btn_step_action = QtWidgets.QPushButton("▶ Fit")
        self._btn_step_action.setMinimumWidth(170)
        self._btn_step_action.clicked.connect(lambda: MainWindow._on_primary_action(self))
        row.addWidget(self._btn_step_action)
        return bar

    # ── step pages ───────────────────────────────────────────────────────

    @staticmethod
    def _new_page() -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        return page, layout

    def _build_mesh_page(self) -> QtWidgets.QWidget:
        page, v = MainWindow._new_page()
        v.addWidget(section_label("Source"))
        self._seg_mesh_source = SegmentedControl(
            [("File", "file", "A mesh or rigged model from a file"),
             ("SMPL-X body", "smplx", "Build a rigged SMPL-X body from shape sliders")])
        self._seg_mesh_source.setCurrentIndex(0)
        self._seg_mesh_source.currentIndexChanged.connect(
            lambda _i: MainWindow._on_mesh_source_changed(self))
        v.addWidget(self._seg_mesh_source)

        card, card_layout = card_frame()
        self._lbl_model_info = QtWidgets.QLabel("No mesh loaded")
        self._lbl_model_info.setWordWrap(True)
        card_layout.addWidget(self._lbl_model_info)
        self._model_card = card
        v.addWidget(card)
        self._lbl_mesh_hint = muted_label(
            "Pick a mesh in the top bar, open a file, or drop one onto the 3-D view. "
            "Rigged FBX files unlock the Motion and Export steps.")
        v.addWidget(self._lbl_mesh_hint)
        self._smplx_panel.setVisible(False)
        v.addWidget(self._smplx_panel)

        v.addWidget(section_label("SDF resolution"))
        n = self._mesh_sdf_panel.spin_n
        sizes = (64, 128, 192) if self._cpu_only else (256, 512, 640)
        self._lbl_sdf_hint = muted_label("")
        self._preset_sdf = PresetControl(
            n,
            [("Coarse", sizes[0], f"{sizes[0]}³ grid: fast, loses thin parts"),
             ("Normal", sizes[1], f"{sizes[1]}³ grid"),
             ("Fine", sizes[2], f"{sizes[2]}³ grid: slower, more GPU memory")],
            hint=self._lbl_sdf_hint,
            describe=lambda value, name: f"{value}³ grid · changing it recomputes the SDF")
        self._preset_sdf.currentIndexChanged.connect(
            lambda _i: self._on_compute_all())
        v.addWidget(self._preset_sdf)
        v.addWidget(self._lbl_sdf_hint)

        advanced = CollapsibleSection("Advanced: SDF and mesh")
        grid = self._mesh_sdf_panel.grid_controls
        advanced.add_widget(grid)
        margin_row = QtWidgets.QWidget()
        margin_form = QtWidgets.QFormLayout(margin_row)
        margin_form.setContentsMargins(0, 0, 0, 0)
        margin_box = QtWidgets.QHBoxLayout()
        margin_box.addWidget(self._slider_margin)
        margin_box.addWidget(self._lbl_margin)
        margin_form.addRow("SDF margin:", margin_box)
        advanced.add_widget(margin_row)
        advanced.add_widget(self._mesh_settings)
        v.addWidget(advanced)
        v.addStretch(1)
        return page

    def _build_fit_page(self) -> QtWidgets.QWidget:
        page, v = MainWindow._new_page()
        v.addWidget(section_label("Primitives"))
        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignLeft)
        # Shape selector — picks which primitive is fitted; its own options
        # are mounted in the Advanced part below.
        self._combo_shape = QtWidgets.QComboBox()
        for shape in self._shapes:
            self._combo_shape.addItem(shape.display_name, shape.id)
            if not shape.available:
                item = self._combo_shape.model().item(self._combo_shape.count() - 1)
                item.setEnabled(False)            # greyed-out placeholder
                self._combo_shape.setItemData(
                    self._combo_shape.count() - 1,
                    f"{shape.display_name} — coming soon", QtCore.Qt.ToolTipRole)
        self._combo_shape.setToolTip("Primitive type to fit to the mesh SDF")
        self._select_shape_in_combo(self._shape)
        self._combo_shape.currentIndexChanged.connect(self._on_shape_changed)
        form.addRow("Type:", self._combo_shape)
        count_row = QtWidgets.QHBoxLayout()
        count_row.addWidget(self._spin_num_ellipsoids, 1)
        count_row.addWidget(QtWidgets.QLabel("up to"))
        count_row.addWidget(self._spin_max_ellipsoids, 1)
        self._lbl_count_row = QtWidgets.QLabel("Count:")
        form.addRow(self._lbl_count_row, count_row)
        v.addLayout(form)
        v.addWidget(muted_label(
            "The fit starts with the first number and may grow up to the second."))

        v.addWidget(section_label("Quality"))
        self._lbl_quality_hint = muted_label("")
        self._preset_quality = PresetControl(
            self._spin_max_steps, self._QUALITY_PRESETS,
            hint=self._lbl_quality_hint,
            describe=lambda value, name: (
                f"{value} optimizer steps" if name != "Custom"
                else f"Custom: {value} optimizer steps (Advanced)"))
        v.addWidget(self._preset_quality)
        v.addWidget(self._lbl_quality_hint)

        v.addWidget(section_label("Options"))
        v.addWidget(self._chk_symmetry)
        # Rig-only fit options (bone awareness); shown with a rigged model.
        self._grp_rig = QtWidgets.QWidget()
        rig_box = QtWidgets.QVBoxLayout(self._grp_rig)
        rig_box.setContentsMargins(0, 0, 0, 0)
        rig_box.addWidget(self._chk_bone_aware)
        v.addWidget(self._grp_rig)
        self._chk_detail_zones = QtWidgets.QCheckBox("Detail zones (fingers, toes)")
        self._chk_detail_zones.setChecked(bool(self._settings.get("detail_zones", True)))
        self._chk_detail_zones.setToolTip(
            "Fit regions thinner than the SDF grid can resolve (fingers, toes) in their\n"
            "own finer grid, in parallel with the main fit. Settings → Local fit →\n"
            "Detail zones holds the thresholds.")
        self._chk_detail_zones.toggled.connect(
            lambda on: MainWindow._on_detail_zones_toggled(self, on))
        v.addWidget(self._chk_detail_zones)
        self._zone_preview = detail_zone_preview.ZonePreviewPanel(
            compute=lambda: detail_zone_preview.compute_preview(
                self, *MainWindow._primitive_budget(self)),
            get_excluded=lambda verts: detail_zone_stage.excluded_zone_points(self, verts),
            set_excluded=lambda points, verts: detail_zone_stage.set_excluded_zone_points(
                self, points, verts),
            show=self._viewer.show_detail_zones,
            clear=self._viewer.clear_detail_zones)
        self._zone_preview.setVisible(self._chk_detail_zones.isChecked())
        v.addWidget(self._zone_preview)
        self._zone_preview_timer = QtCore.QTimer(self)
        self._zone_preview_timer.setSingleShot(True)
        self._zone_preview_timer.setInterval(200)
        self._zone_preview_timer.timeout.connect(self._zone_preview.refresh)
        for signal in (self._spin_num_ellipsoids.valueChanged,
                       self._spin_max_ellipsoids.valueChanged,
                       self._chk_symmetry.toggled):
            signal.connect(lambda *_: self._zone_preview_timer.start())
        self._lbl_ell_count.setStyleSheet("color: gray;")
        v.addWidget(self._lbl_ell_count)

        advanced = CollapsibleSection("Advanced fit settings")
        adv = QtWidgets.QWidget()
        adv_form = QtWidgets.QFormLayout(adv)
        adv_form.setContentsMargins(0, 0, 0, 0)
        adv_form.setLabelAlignment(QtCore.Qt.AlignLeft)
        adv_form.addRow("Steps:", self._spin_max_steps)
        adv_form.addRow(self._chk_region_budget)
        self._fit_scope_row = QtWidgets.QWidget()
        scope_row = QtWidgets.QHBoxLayout(self._fit_scope_row)
        scope_row.setContentsMargins(0, 0, 0, 0)
        scope_row.addWidget(QtWidgets.QLabel("Fit scope:"))
        scope_row.addWidget(self._cmb_fit_scope, 1)
        adv_form.addRow(self._fit_scope_row)
        adv_form.addRow("Learning rate start:", self._spin_lr_init)
        adv_form.addRow("Learning rate end:", self._spin_lr_final)
        adv_form.addRow("Decay k:", self._spin_lr_decay)
        advanced.add_widget(adv)
        # Shape-specific options — mounted/swapped by the shape selector.
        self._shape_options_container = QtWidgets.QWidget()
        self._shape_options_layout = QtWidgets.QVBoxLayout(self._shape_options_container)
        self._shape_options_layout.setContentsMargins(0, 0, 0, 0)
        self._shape_options_layout.setSpacing(8)
        advanced.add_widget(self._shape_options_container)
        self._mount_shape_options(self._shape)
        v.addWidget(advanced)
        v.addStretch(1)
        self._update_primitive_labels()
        return page

    def _build_motion_page(self) -> QtWidgets.QWidget:
        page, v = MainWindow._new_page()
        v.addWidget(section_label("Joint functions"))
        v.addWidget(muted_label(
            "Each primitive gets a small function of its nearby joint rotations, "
            "fitted on random poses inside the joint limits."))
        v.addWidget(self._rig_panel.motion_section)
        advanced = CollapsibleSection("Advanced: method, poses, morph keys")
        advanced.add_widget(self._rig_panel.motion_advanced)
        v.addWidget(advanced)
        v.addStretch(1)
        return page

    def _build_export_page(self) -> QtWidgets.QWidget:
        page, v = MainWindow._new_page()
        v.addWidget(section_label("Primitive set"))
        card, card_layout = card_frame()
        self._lbl_export_info = QtWidgets.QLabel("")
        self._lbl_export_info.setWordWrap(True)
        card_layout.addWidget(self._lbl_export_info)
        v.addWidget(card)
        panel = self._rig_panel

        # One file per tool: the character, its motion and the primitives.
        self._figure_exports = {}
        for target, title, hint, drop in (
                ("unity", "Export for Unity",
                 "Drag the .ellipsdf file into Unity's Project window: it becomes a prefab with the "
                 "character, its motion and the primitives. Drag that into the scene and press Play. "
                 "Dropped on your own character instead, it adds only the primitives.",
                 "Drag into Unity"),
                ("blender", "Export for Blender",
                 "Drag the .ellipsdf file into Blender's 3D viewport (EllipSDF add-on 1.2): armature, "
                 "mesh, motion and primitives in one go; press Space to play. With your own character "
                 "selected, it adds only the primitives.",
                 "Drag into Blender")):
            v.addWidget(section_label(title.replace("Export for ", "")))
            button = QtWidgets.QPushButton(f"{title}…")
            button.setMinimumHeight(34)
            button.clicked.connect(lambda _checked=False, t=target: MainWindow._on_export_figure(self, t))
            v.addWidget(button)
            v.addWidget(muted_label(hint))
            chip = FileDragChip(f"{drop} — or double-click to show it in its folder")
            v.addWidget(chip)
            self._figure_exports[target] = (button, chip)
        self._lbl_export_motion = muted_label("")
        v.addWidget(self._lbl_export_motion)

        v.addWidget(panel.export_section)
        more = CollapsibleSection("More formats")
        panel._btn_save_set.setText("Save primitive set (.json)…")
        more.add_widget(panel._btn_save_set)
        more.add_widget(panel._btn_export)
        v.addWidget(more)
        v.addStretch(1)
        return page

    def _figure_export_ready(self) -> bool:
        return MainWindow._is_rig_ui(self) and MainWindow._primitive_set_source(self) is not None

    def _on_export_figure(self, target: str) -> None:
        """Write an ``.ellipsdf`` file: primitives, joint functions, character and motion."""
        source = MainWindow._primitive_set_source(self)
        if source is None:
            self._status.showMessage("Fit the base pose first; then it can be exported.")
            return
        if MainWindow._is_fit_running(self):
            self._status.showMessage("Wait until the running fit has finished, then export.")
            return
        rm, base, library = source
        settings = self._layout_settings
        key = f"export/{target}Dir"
        folder = Path(str(settings.value(key, "") or "")) if settings.value(key, "") else None
        if folder is None or not folder.is_dir():
            folder = Path(__file__).parent / "exports"
        stem = Path(str(self._current_mesh_name or rm.mesh_name or "figure")).stem or "figure"
        name = "Unity" if target == "unity" else "Blender"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export for {name}", str(folder / f"{stem}{figure_export.EXTENSION}"),
            figure_export.FILE_FILTER)
        if not path:
            return
        if Path(path).suffix.lower() != figure_export.EXTENSION:
            path += figure_export.EXTENSION
        track = self._rig_panel.animation_track
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            curves = MainWindow._joint_function_for(self, library) if library is not None else None
            out = figure_export.save_figure_bundle(
                path, rm, base, base_pose=library.base_pose if library is not None else None,
                curves=curves, track=track)
        except (OSError, ValueError, np.linalg.LinAlgError) as exc:
            self._status.showMessage(f"Export for {name} failed: {exc}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        settings.setValue(key, str(Path(out).parent))
        self._figure_exports[target][1].set_file(out)
        motion = track.name if track is not None else "bind pose (no motion)"
        functions = "with joint functions" if curves is not None else "without joint functions"
        self._status.showMessage(
            f"Exported for {name}: {base.num_ellipsoids} primitives {functions}, motion '{motion}' → {out}")

    # ── step switching, primary action, workflow state ───────────────────

    def _show_step(self, key: str) -> None:
        if not self._step_bar.is_step_visible(key):
            key = "fit"
        self._step_bar.set_current(key)
        page = self._step_pages.get(key)
        if page is not None:
            self._inspector.setCurrentWidget(page)
        MainWindow._refresh_workflow_state(self)

    def _schedule_workflow_refresh(self, *_args) -> None:
        timer = getattr(self, "_workflow_refresh_timer", None)
        if timer is not None:
            timer.start()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt override
        if event.type() == QtCore.QEvent.EnabledChange:
            self._schedule_workflow_refresh()
        return super().eventFilter(obj, event)

    def _set_rig_ui(self, active: bool) -> None:
        """Show or hide the rig-only parts of the workspace.

        Rig mode adds the Motion and Export steps, the animation timeline under
        the view and the bone-aware / fit-scope options of the Fit step.
        """
        active = bool(active)
        self._rig_ui_enabled = active
        self._grp_rig.setVisible(active)
        scope_row = getattr(self, "_fit_scope_row", None)
        if scope_row is not None:
            scope_row.setVisible(active)
        if hasattr(self, "_step_bar"):
            self._rig_panel.transport_bar.setVisible(active)
            self._step_bar.set_step_visible("motion", active)
            self._step_bar.set_step_visible("export", active)
            if not active and self._step_bar.current() in ("motion", "export"):
                MainWindow._show_step(self, "fit")
            MainWindow._refresh_workflow_state(self)

    def _is_rig_ui(self) -> bool:
        """Whether a rigged model is active in the workspace."""
        return bool(getattr(self, "_rig_ui_enabled", False))

    def _primary_target(self):
        """The (hidden) button the top bar's primary action stands for."""
        step = self._step_bar.current()
        panel = self._rig_panel
        rig = (MainWindow._is_rig_ui(self) and panel.is_active
               and panel.rigged_mesh is not None)
        if step == "fit":
            if rig and self._cmb_fit_scope.currentData() != "bone":
                return panel._btn_fit_base
            return self._btn_fit
        if step == "motion":
            return panel._btn_fit_morphs
        return None                 # export: the page's own two export buttons

    def _primary_text(self, step: str) -> str:
        panel = self._rig_panel
        if step == "mesh":
            return "Next: Fit  ›"
        if step == "fit":
            if MainWindow._primary_target(self) is panel._btn_fit_base:
                return "▶ Fit base pose"
            return self._btn_fit.text()
        if step == "motion":
            return ("▶ Fit joint functions" if panel.morph_method == "direct"
                    else "▶ Fit morph poses")
        return "Save primitive set…"

    def _on_primary_action(self) -> None:
        step = self._step_bar.current()
        if step == "mesh":
            MainWindow._show_step(self, "fit")
            return
        target = MainWindow._primary_target(self)
        if target is not None and target.isEnabled():
            target.click()

    def _fit_all_block(self) -> str | None:
        """Why "Fit all" cannot start now (None: it can)."""
        panel = self._rig_panel
        if not (MainWindow._is_rig_ui(self) and panel.is_active and panel.rigged_mesh is not None):
            return "Load a rigged model first."
        if self._cmb_fit_scope.currentData() == "bone":
            return "Fit all fits the whole object: set the fit scope to Full Object."
        if MainWindow._is_work_running(self) or not panel._btn_workflow.isEnabled():
            return "Wait until the running job has finished."
        return None

    def _on_fit_all(self) -> None:
        """The whole chain in one go: base pose, then motion; ends on the Export step."""
        reason = MainWindow._fit_all_block(self)
        if reason is not None:
            self._status.showMessage(reason)
            return
        MainWindow._show_step(self, "fit")
        self._fit_all_active = True
        self._fit_all_motion_before = getattr(self, "_joint_function", None)
        self._rig_panel._btn_workflow.click()
        if not MainWindow._is_work_running(self):
            self._fit_all_active = False       # refused (e.g. no joint ranges): message shown
        MainWindow._refresh_workflow_state(self)

    def _follow_fit_all(self, busy: bool, step: str) -> bool:
        """Show the chain's stage while it runs; open Export when it is done (True: step changed)."""
        if not getattr(self, "_fit_all_active", False):
            return False
        if busy:
            if step == "fit" and self._pose_corrective_worker is not None:
                MainWindow._show_step(self, "motion")      # the base is done: motion runs
                return True
            return False
        # Between the stages (bone assignment after the base fit) the app is
        # idle for an instant: decide once the event loop has moved on.
        QtCore.QTimer.singleShot(250, self, lambda: MainWindow._end_fit_all_if_idle(self))
        return False

    def _end_fit_all_if_idle(self) -> None:
        if not getattr(self, "_fit_all_active", False) or MainWindow._is_work_running(self):
            return
        self._fit_all_active = False
        motion = getattr(self, "_joint_function", None)
        if motion is not None and motion is not getattr(self, "_fit_all_motion_before", None):
            self._motion_done_seen = True
            MainWindow._show_step(self, "export")
        else:
            MainWindow._refresh_workflow_state(self)

    def _refresh_workflow_state(self) -> None:
        """Step marks, primary action and the info cards from the app state."""
        if not hasattr(self, "_step_bar"):
            return
        panel = self._rig_panel
        rig = MainWindow._is_rig_ui(self)
        bar = self._step_bar
        bar.set_done("mesh", self._last_mesh_result is not None)
        fitted = (panel.bone_local is not None) if rig else (self._ellipsoids is not None)
        bar.set_done("fit", bool(fitted))
        bar.set_done("motion", rig and getattr(self, "_joint_function", None) is not None)

        busy = MainWindow._is_work_running(self)
        self._btn_stop_top.setVisible(busy)
        if busy:
            # Workers finish without touching a watched button sometimes
            # (e.g. the SDF finalize); look again shortly.
            self._workflow_poll_timer.start()
        step = bar.current() or "fit"
        if MainWindow._follow_fit_all(self, busy, step):
            return
        motion_done = bar.is_done("motion")
        if (motion_done and not getattr(self, "_motion_done_seen", False) and not busy
                and step == "motion"):
            # The joint functions are fitted: the exports come next.
            self._motion_done_seen = True
            MainWindow._show_step(self, "export")
            return
        if not busy:
            self._motion_done_seen = motion_done
        target = MainWindow._primary_target(self)
        self._btn_step_action.setVisible(step != "export")
        self._btn_step_action.setText(MainWindow._primary_text(self, step))
        chain_block = MainWindow._fit_all_block(self)
        self._btn_fit_all.setVisible(rig and step != "export")
        self._btn_fit_all.setEnabled(chain_block is None)
        motion = ("the joint functions on random poses"
                  if getattr(panel, "morph_method", "direct") == "direct"
                  else "the morph poses")
        self._btn_fit_all.setToolTip(
            chain_block if chain_block is not None and not getattr(self, "_fit_all_active", False)
            else f"Fit everything in one go: the base pose, then {motion}; the primitive set is "
                 "saved and the Export step opens.")
        ready = not MainWindow._is_fit_running(self) and MainWindow._figure_export_ready(self)
        for button, _chip in getattr(self, "_figure_exports", {}).values():
            button.setEnabled(ready)
            button.setToolTip("" if ready else "Fit the base pose first (Fit step).")
        if step == "mesh":
            enabled = not busy
        else:
            enabled = target is not None and target.isEnabled() and not busy
        self._btn_step_action.setEnabled(enabled)
        self._btn_step_action.setToolTip(target.toolTip() if target is not None else
                                         "Go on to the fit settings")
        MainWindow._update_model_info(self)

    _WORK_ATTRS = ("_sdf_worker", "_opt_worker", "_pose_corrective_worker",
                   "_region_sdf_worker", "_region_fit_worker", "_batched_worker",
                   "_detail_zone_stage", "_bonesep_ctl",
                   "_pending_systematic_after_sdf", "_pending_full_fit_after_sdf")

    def _is_work_running(self) -> bool:
        """Whether an SDF, fit or pose job is running or queued.

        The Stop button is not a reliable signal: it stays enabled after a
        finished mesh SDF.
        """
        if getattr(self, "_sdf_finalize_active", False):
            return True
        if getattr(self, "_api_job_id", None) is not None:
            return True
        if any(getattr(self, name, None) is not None for name in MainWindow._WORK_ATTRS):
            return True
        return bool(getattr(self._rig_panel, "_pose_training_running", False))

    _FIT_ATTRS = ("_opt_worker", "_pose_corrective_worker", "_region_fit_worker", "_batched_worker",
                  "_detail_zone_stage", "_bonesep_ctl", "_pending_systematic_after_sdf",
                  "_pending_full_fit_after_sdf")

    def _is_fit_running(self) -> bool:
        """Whether a job that changes the primitives runs or waits (SDF previews do not count)."""
        if getattr(self, "_api_job_id", None) is not None:
            return True
        if any(getattr(self, name, None) is not None for name in MainWindow._FIT_ATTRS):
            return True
        return bool(getattr(self._rig_panel, "_pose_training_running", False))

    def _update_model_info(self) -> None:
        panel = self._rig_panel
        name = getattr(self, "_current_mesh_name", "") or ""
        verts = getattr(self, "_base_verts", None)
        faces = getattr(self, "_base_faces", None)
        if verts is None:
            text = "No mesh loaded"
        else:
            text = f"<b>{name or 'Mesh'}</b><br>{len(verts):,} vertices · {len(faces):,} faces"
            rig = panel.rigged_mesh if (MainWindow._is_rig_ui(self) and panel.is_active) else None
            if rig is not None:
                text += f"<br>Rig: {rig.skeleton.num_bones} bones"
            else:
                text += "<br>No rig (static mesh)"
            result = self._last_mesh_result
            text += (f"<br>SDF ready ({result.n}³)" if result is not None
                     else "<br>SDF not computed yet")
        self._lbl_model_info.setText(text)

        track = panel.animation_track if panel.rigged_mesh is not None else None
        if hasattr(self, "_lbl_export_motion"):
            self._lbl_export_motion.setText(
                f"Motion in the files: <b>{track.name}</b> ({track.duration:.0f} s) — pick another "
                "clip in the timeline under the view." if track is not None and track.duration > 0
                else "No motion selected: the files show the bind pose.")
        base = panel.bone_local
        if base is None:
            info = "Nothing to export yet: fit the base pose first."
        else:
            info = f"<b>{base.num_ellipsoids} primitives</b> on the rig's bones"
            if getattr(self, "_joint_function", None) is not None:
                info += "<br>Joint functions: fitted"
            else:
                info += "<br>No joint functions yet (Motion step)"
            path = getattr(self, "_primitive_set_path", None)
            if path:
                info += f"<br>Last saved: {Path(path).name}"
        self._lbl_export_info.setText(info)

    def _on_mesh_source_changed(self) -> None:
        smplx = self._seg_mesh_source.currentData() == "smplx"
        self._smplx_panel.setVisible(smplx)
        self._lbl_mesh_hint.setVisible(not smplx)

    def _on_open_mesh_file(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(MESH_EXTENSIONS))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open mesh", str(self._mesh_dir), f"Meshes ({patterns});;All files (*)")
        if path:
            self._load_mesh(path)

    def _on_detail_zones_toggled(self, on: bool) -> None:
        self._settings["detail_zones"] = bool(on)
        app_settings.save(self._settings)
        MainWindow._sync_zone_preview(self)

    def _sync_zone_preview(self) -> None:
        """Show the zone preview with the detail-zone switch; redraw it with new settings."""
        panel = getattr(self, "_zone_preview", None)
        if panel is None:
            return
        on = bool(self._settings.get("detail_zones", True))
        panel.setVisible(on)
        if not on:
            panel.button.setChecked(False)
        else:
            panel.refresh()

    def _show_analysis(self, key: str, open_drawer: bool | None = None) -> None:
        analysis = getattr(self, "_analysis", None)
        if analysis is not None:
            analysis.show_page(key, open_drawer)

    # ── workspace look + persistence ─────────────────────────────────────

    def _style_workspace(self) -> None:
        """Theme the workspace chrome (same palette as the former dock tabs)."""
        if not hasattr(self, "_step_bar"):
            return
        colors = workspace_colors()
        self._top_bar.setStyleSheet(
            "QFrame#WorkspaceTopBar {"
            f" background: {colors['bar']}; border-bottom: 1px solid {colors['border']}; }}")
        self._rig_panel.transport_bar.setStyleSheet(
            "QFrame#RigTransportBar {"
            f" background: {colors['bar']}; border-top: 1px solid {colors['border']}; }}")
        for widget in (self._step_bar, self._analysis, self._live_status,
                       self._seg_mesh_source, self._preset_sdf, self._preset_quality,
                       self._rig_panel._function_form_seg):
            widget.apply_theme()
        for section in self.findChildren(CollapsibleSection):
            section.apply_theme()
        style_cards(self._inspector)
        self._btn_step_action.setStyleSheet(primary_button_style())
        self._btn_fit_all.setStyleSheet(secondary_button_style())
        self._btn_stop_top.setStyleSheet(stop_button_style())
        for button, chip in getattr(self, "_figure_exports", {}).values():
            button.setStyleSheet(primary_button_style())
            chip.apply_theme()

    def _on_analysis_open_changed(self, open_: bool) -> None:
        """The user opened/closed the drawer: remember its height, resize."""
        if not open_:
            current = self._main_split.sizes()[1]
            if current > self._analysis.header_height() + 40:
                self._analysis_height = current
        MainWindow._apply_analysis_sizes(self, open_)

    def _apply_analysis_sizes(self, open_: bool) -> None:
        split = self._main_split
        total = sum(split.sizes())
        header = self._analysis.header_height()
        if open_:
            height = max(160, min(int(self._analysis_height), total - 200))
            split.setSizes([max(1, total - height), height])
        else:
            split.setSizes([max(1, total - header), header])
        split.handle(1).setEnabled(open_)

    def _restore_workspace_state(self) -> None:
        settings = self._layout_settings
        key = self._WORKSPACE_KEY
        upper = settings.value(f"{key}/upperSplit")
        restored = isinstance(upper, QtCore.QByteArray) and not upper.isEmpty() \
            and self._upper_split.restoreState(upper)
        self._workspace_sized = bool(restored)
        try:
            self._analysis_height = int(settings.value(f"{key}/analysisHeight", 320))
        except (TypeError, ValueError):
            self._analysis_height = 320
        tab = settings.value(f"{key}/analysisTab")
        if isinstance(tab, str):
            self._analysis.show_page(tab)
        open_ = str(settings.value(f"{key}/analysisOpen", "false")).lower() == "true"
        self._analysis.set_open(open_)
        self._main_split.handle(1).setEnabled(open_)
        step = settings.value(f"{key}/step")
        MainWindow._show_step(self, step if isinstance(step, str) else "mesh")

    def _save_workspace_layout(self) -> None:
        if not hasattr(self, "_layout_settings") or not hasattr(self, "_main_split"):
            return
        settings = self._layout_settings
        key = self._WORKSPACE_KEY
        settings.setValue(f"{key}/upperSplit", self._upper_split.saveState())
        if self._analysis.is_open():
            self._analysis_height = self._main_split.sizes()[1]
        settings.setValue(f"{key}/analysisHeight", int(self._analysis_height))
        settings.setValue(f"{key}/analysisOpen", bool(self._analysis.is_open()))
        settings.setValue(f"{key}/analysisTab", self._analysis.current_key() or "dashboard")
        settings.setValue(f"{key}/step", self._step_bar.current() or "fit")
        settings.sync()

    def _reset_workspace_layout(self) -> None:
        """Default sizes: wide 3-D view, fixed inspector, closed analysis drawer."""
        total = max(self._upper_split.width(), self._INSPECTOR_WIDTH * 3)
        self._upper_split.setSizes(
            [total - self._INSPECTOR_WIDTH, self._INSPECTOR_WIDTH])
        self._analysis.set_open(False)
        self._workspace_sized = True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_workspace_sized", True):
            QtCore.QTimer.singleShot(0, self._reset_workspace_layout)
        if hasattr(self, "_analysis"):
            open_ = self._analysis.is_open()
            QtCore.QTimer.singleShot(
                0, lambda: MainWindow._apply_analysis_sizes(self, open_))

    def _load_default_mesh(self):
        """Load T-Pose.fbx (if present) as the startup model."""
        default = self._mesh_dir / "T-Pose.fbx"
        if not default.is_file():
            return
        # _load_mesh selects it in the combo (via _select_loaded_mesh) itself.
        self._load_mesh(str(default))

    # ── option widgets + right-hand options column ────────────────────────

    def _build_option_widgets(self):
        """Create every option control (kept as attributes used elsewhere)."""
        # Mesh selection
        self._mesh_combo = QtWidgets.QComboBox()
        self._mesh_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self._btn_refresh = QtWidgets.QPushButton("↻ Rescan")
        self._btn_refresh.setToolTip("Rescan meshes/ folder")
        self._btn_open_dir = QtWidgets.QPushButton("📂 Folder")
        self._btn_open_dir.setToolTip(f"Open {self._mesh_dir}")

        # SDF margin
        self._slider_margin = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._slider_margin.setRange(0, 100)
        self._slider_margin.setValue(50)
        self._slider_margin.setToolTip("Fractional margin around the mesh bounding box (0.0–1.0)")
        self._lbl_margin = QtWidgets.QLabel("0.50")
        self._slider_margin.valueChanged.connect(
            lambda v: self._lbl_margin.setText(f"{v / 100:.2f}"))

        # Training
        self._spin_num_ellipsoids = QtWidgets.QSpinBox()
        self._spin_num_ellipsoids.setRange(1, 2_000_000_000)
        self._spin_num_ellipsoids.setValue(60)
        self._spin_num_ellipsoids.setToolTip(
            "Number of ellipsoids to fit. Higher values can use a lot of GPU/CPU memory."
        )

        self._spin_max_ellipsoids = QtWidgets.QSpinBox()
        self._spin_max_ellipsoids.setRange(1, 2_000_000_000)
        self._spin_max_ellipsoids.setValue(180)
        self._spin_max_ellipsoids.setToolTip(
            "SuperFit ellipsoid budget. Higher values can use a lot of GPU/CPU memory."
        )

        self._chk_region_budget = QtWidgets.QCheckBox("Regional limit")
        self._chk_region_budget.setChecked(bool(
            self._settings.get("size_region_budget_enabled", True)))
        self._chk_region_budget.setToolTip(
            "Limit how many ellipsoids can occupy each coloured mesh region.\n"
            "Turn this off to use only the global Max value. The change applies\n"
            "to the next fit."
        )

        self._spin_max_steps = QtWidgets.QSpinBox()
        self._spin_max_steps.setRange(100, 100000)
        self._spin_max_steps.setValue(7000)
        self._spin_max_steps.setSingleStep(1000)
        self._spin_max_steps.setToolTip("Maximum training steps")

        # NOTE: the ellipsoid-specific controls (SDF method, SuperFit, local
        # fit, soft-min, maintenance moves) now live in EllipsoidShape
        # (shape_plugins.py) and are mounted dynamically per selected shape.
        # Symmetry stays here — it is shape-agnostic and also drives the SDF
        # grid computation (see _on_compute_all).
        self._chk_symmetry = QtWidgets.QCheckBox("Symmetry (auto)")
        self._chk_symmetry.setChecked(True)
        self._chk_symmetry.setToolTip(
            "Auto-detect a mirror plane and mirror-project during training —\n"
            "only applied if the mesh is actually symmetric.")

        # Rig / bone awareness (only shown when a rigged FBX is loaded)
        self._chk_bone_aware = QtWidgets.QCheckBox("Bone-aware")
        self._chk_bone_aware.setChecked(True)
        self._chk_bone_aware.setToolTip(
            "Fit primitives that stay on the skin when the rig moves: surface\n"
            "that would drift off the mesh in bent test poses is penalised, and\n"
            "primitives straddling a mobile joint are split at that joint.\n"
            "Settings → Advanced → Bone-awareness.")

        # Fit scope: whole mesh at once, or one independent SDF+fit per bone.
        self._cmb_fit_scope = QtWidgets.QComboBox()
        self._cmb_fit_scope.addItem("Full Object", "full")
        self._cmb_fit_scope.addItem("Bone Separation", "bone")
        self._cmb_fit_scope.setToolTip(
            "Full Object: one SDF for the whole mesh (default).\n"
            "Bone Separation: carve the mesh into per-bone regions, then build a\n"
            "separate SDF for each and fit it independently, one bone at a time.\n"
            "Needs skinning data (rigged FBX or a Unity rig payload).")

        # Learning rate
        self._spin_lr_init = QtWidgets.QDoubleSpinBox()
        self._spin_lr_init.setRange(0.0001, 0.5)
        self._spin_lr_init.setDecimals(4)
        self._spin_lr_init.setSingleStep(0.001)
        self._spin_lr_init.setValue(0.01)
        self._spin_lr_init.setToolTip("Initial learning rate")
        self._spin_lr_final = QtWidgets.QDoubleSpinBox()
        self._spin_lr_final.setRange(0.00001, 0.1)
        self._spin_lr_final.setDecimals(5)
        self._spin_lr_final.setSingleStep(0.0001)
        self._spin_lr_final.setValue(0.0002)
        self._spin_lr_final.setToolTip("Final learning rate (floor)")
        self._spin_lr_decay = QtWidgets.QDoubleSpinBox()
        self._spin_lr_decay.setRange(0.0, 20.0)
        self._spin_lr_decay.setDecimals(1)
        self._spin_lr_decay.setSingleStep(0.5)
        self._spin_lr_decay.setValue(7.0)
        self._spin_lr_decay.setToolTip("Decay steepness — higher drops the LR faster")

        # Actions + status
        self._btn_fit = QtWidgets.QPushButton("▶ Fit Ellipsoids")
        self._btn_fit.setToolTip("Start fitting ellipsoids to the loaded mesh SDF")
        self._btn_fit.setEnabled(False)
        self._btn_stop = QtWidgets.QPushButton("■ Stop")
        self._btn_stop.setToolTip("Stop the running optimisation")
        self._btn_stop.setEnabled(False)
        self._lbl_ell_count = QtWidgets.QLabel("Count: 0")
        self._lbl_ell_count.setToolTip("Current number of ellipsoids")

        # Theme colour pickers
        self._btn_primary = QtWidgets.QPushButton()
        self._btn_primary.setFixedSize(30, 22)
        self._btn_primary.setToolTip("Primary color (mesh) — live")
        self._btn_primary.clicked.connect(
            lambda: self._pick_color(self._btn_primary,
                                     lambda: theme.BLUE, theme.set_primary))
        self._btn_secondary = QtWidgets.QPushButton()
        self._btn_secondary.setFixedSize(30, 22)
        self._btn_secondary.setToolTip("Secondary color (ellipsoids) — live")
        self._btn_secondary.clicked.connect(
            lambda: self._pick_color(self._btn_secondary,
                                     lambda: theme.YELLOW, theme.set_secondary))
        self._refresh_color_swatches()

    # ── shape selection ───────────────────────────────────────────────────

    def _select_shape_in_combo(self, shape) -> None:
        idx = self._combo_shape.findData(shape.id)
        if idx >= 0:
            self._combo_shape.blockSignals(True)
            self._combo_shape.setCurrentIndex(idx)
            self._combo_shape.blockSignals(False)

    def _mount_shape_options(self, shape) -> None:
        """Show *shape*'s option widget in the dynamic container."""
        while self._shape_options_layout.count():
            item = self._shape_options_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)               # detach (plugin keeps it alive)
        self._shape_options_layout.addWidget(shape.options_widget())

    def _update_primitive_labels(self) -> None:
        """Re-word the shared count label + fit button for the active shape."""
        noun = self._shape.primitive_noun
        plural = noun + "s"
        self._lbl_count_row.setText(f"{plural.capitalize()}:")
        self._btn_fit.setText(f"▶ Fit {plural.capitalize()}")
        self._schedule_workflow_refresh()

    def _on_shape_changed(self, index: int) -> None:
        sid = self._combo_shape.itemData(index)
        shape = self._shapes_by_id.get(sid)
        if shape is None or shape is self._shape:
            return
        if not shape.available:
            # Shouldn't happen (item disabled) — revert defensively.
            self._select_shape_in_combo(self._shape)
            self._status.showMessage(f"{shape.display_name} fitting is coming soon.")
            return
        self._save_panel_settings()             # persist the outgoing shape
        self._shape = shape
        self._mount_shape_options(shape)
        self._update_primitive_labels()
        self._save_panel_settings()             # remember the new selection
        self._status.showMessage(f"Shape: {shape.display_name}")

    def _make_color_row(self) -> QtWidgets.QWidget:
        """A small row holding the (existing) primary/secondary swatch buttons.

        Built once and embedded into the Settings dialog's Appearance tab; reuses
        the same button objects so the live preview / persistence keep working.
        """
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        h.addWidget(QtWidgets.QLabel("Primary"))
        h.addWidget(self._btn_primary)
        h.addSpacing(12)
        h.addWidget(QtWidgets.QLabel("Secondary"))
        h.addWidget(self._btn_secondary)
        h.addStretch()
        return w

    def _make_appearance_mode_row(self) -> QtWidgets.QWidget:
        """Light/dark selector + a 'Sync with OS' checkbox for the Settings tab.

        Changes apply live (and persist) — toggling re-themes the whole UI via
        Qt's colour-scheme hint, which fires the palette-change handler.
        """
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)

        self._chk_sync_os = QtWidgets.QCheckBox("Sync with OS")
        self._chk_sync_os.setToolTip(
            "Follow the operating system's light/dark setting.")
        v.addWidget(self._chk_sync_os)

        row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(18, 0, 0, 0)
        h.setSpacing(12)
        self._rb_light = QtWidgets.QRadioButton("Light")
        self._rb_dark = QtWidgets.QRadioButton("Dark")
        self._mode_btn_group = QtWidgets.QButtonGroup(w)
        self._mode_btn_group.addButton(self._rb_light)
        self._mode_btn_group.addButton(self._rb_dark)
        h.addWidget(self._rb_light)
        h.addWidget(self._rb_dark)
        h.addStretch()
        v.addWidget(row)

        # Initialise from the persisted mode.
        mode = theme.MODE
        self._chk_sync_os.setChecked(mode == "system")
        # When syncing, reflect the *current* effective scheme in the radios.
        effective_light = (mode == "light") or (
            mode == "system" and not theme.is_dark_mode())
        self._rb_light.setChecked(effective_light)
        self._rb_dark.setChecked(not effective_light)
        self._update_mode_controls_enabled()

        self._chk_sync_os.toggled.connect(self._on_appearance_mode_changed)
        self._rb_light.toggled.connect(self._on_appearance_mode_changed)
        return w

    def _update_mode_controls_enabled(self) -> None:
        """Grey out the Light/Dark radios while 'Sync with OS' is active."""
        sync = self._chk_sync_os.isChecked()
        self._rb_light.setEnabled(not sync)
        self._rb_dark.setEnabled(not sync)

    def _on_appearance_mode_changed(self, *_) -> None:
        """Apply + persist the chosen appearance mode (live re-theme)."""
        self._update_mode_controls_enabled()
        if self._chk_sync_os.isChecked():
            mode = "system"
        else:
            mode = "light" if self._rb_light.isChecked() else "dark"
        theme.apply_mode(mode)
        theme.save_mode()
        # _apply_theme() is normally triggered by the palette-change event, but
        # call it directly too so the refresh is immediate and reliable.
        self._apply_theme()

    def _open_settings_dialog(self) -> None:
        """Open (or reopen) the Settings window and commit/persist on OK."""
        if self._settings_dialog is None:
            self._settings_dialog = SettingsDialog(
                self._settings, self._make_color_row(),
                self._make_appearance_mode_row(), self)
        else:
            self._settings_dialog.load_values(self._settings)
        if self._settings_dialog.exec() == QtWidgets.QDialog.Accepted:
            old_sampling_power = float(self._settings.get(
                "thickness_sampling_power", 1.0))
            self._settings.update(self._settings_dialog.values())
            app_settings.save(self._settings)
            self._viewer.configure_pose_fit_colors(self._settings)
            if self._api_fit_existing and self._opt_worker is not None:
                self._opt_worker._emit_intermediate_progress = bool(
                    self._settings.get("pose_fit_live_preview", True))
            if MainWindow._api_pose_live_preview_enabled(self):
                self._visual_timer.start()
            elif self._api_batch_pipeline:
                self._visual_timer.stop()
            new_sampling_power = float(self._settings.get(
                "thickness_sampling_power", 1.0))
            if not np.isclose(
                    old_sampling_power, new_sampling_power, atol=1.0e-12):
                # Sparse surface points are thickness-weighted while they are
                # created; changing the power must rebuild that candidate cloud.
                result = self._last_mesh_result
                if result is not None:
                    setattr(result, "_sparse_samples", None)
                    setattr(result, "_sparse_samples_computed", False)
                    setattr(result, "_sparse_thin_surface_fraction", None)
                    setattr(
                        result, "_sparse_thickness_sampling_power", None)
                    setattr(result, "_sparse_blowup_fraction", None)
                    if not self._api_batch_pipeline:
                        self._mesh_sdf_panel.set_sparse_samples(None)
                        self._viewer.set_sparse_samples(None)
            enabled = bool(self._settings.get(
                "size_region_budget_enabled", True))
            self._chk_region_budget.blockSignals(True)
            self._chk_region_budget.setChecked(enabled)
            self._chk_region_budget.blockSignals(False)
            self._chk_detail_zones.blockSignals(True)
            self._chk_detail_zones.setChecked(bool(self._settings.get("detail_zones", True)))
            self._chk_detail_zones.blockSignals(False)
            MainWindow._sync_zone_preview(self)
            if not enabled:
                self._viewer.clear_region_budget()

    def _on_region_budget_toggled(self, enabled: bool) -> None:
        """Persist the prominent regional-cap switch for subsequent fits."""
        enabled = bool(enabled)
        self._settings["size_region_budget_enabled"] = enabled
        app_settings.save(self._settings)
        if self._settings_dialog is not None:
            self._settings_dialog.load_values(self._settings)
        if not enabled:
            self._viewer.clear_region_budget()
        state = "enabled" if enabled else "disabled"
        self._status.showMessage(
            f"Regional ellipsoid limit {state} for the next fit.")

    # ── options-panel persistence (right-hand column) ─────────────────────
    # Layout of panel_settings.json:
    #   { "shape": "<id>",
    #     "shared": { ...shared controls... },
    #     "shapes": { "<id>": { ...that shape's options... }, ... } }
    # Shared controls live in MainWindow; each shape persists its own options.

    def _shared_setting_specs(self) -> list:
        """(key, widget, kind) for the SHARED controls (shape-agnostic).

        The mesh selector is intentionally excluded (depends on the folder).
        Shape-specific controls are persisted by each ShapePlugin instead.
        """
        return [
            ("margin",          self._slider_margin,       "int"),
            ("sdf_grid_n",      self._mesh_sdf_panel.spin_n, "int"),
            ("num_ellipsoids",  self._spin_num_ellipsoids, "int"),
            ("max_ellipsoids",  self._spin_max_ellipsoids, "int"),
            ("max_steps",       self._spin_max_steps,      "int"),
            ("symmetry",        self._chk_symmetry,        "bool"),
            ("bone_aware",      self._chk_bone_aware,      "bool"),
            ("lr_init",         self._spin_lr_init,        "float"),
            ("lr_final",        self._spin_lr_final,       "float"),
            ("lr_decay",        self._spin_lr_decay,       "float"),
            ("fit_scope",       self._cmb_fit_scope,       "combo_data"),
        ] + self._rig_panel.pose_tool_setting_specs()

    def _init_panel_persistence(self) -> None:
        """Restore saved panel values (shared + per-shape), then auto-persist."""
        # Debounced save so dragging a slider doesn't hammer the disk.
        self._panel_save_timer = QtCore.QTimer(self)
        self._panel_save_timer.setSingleShot(True)
        self._panel_save_timer.setInterval(400)
        self._panel_save_timer.timeout.connect(self._save_panel_settings)

        saved = getattr(self, "_startup_panel_state", None)
        if not isinstance(saved, dict):
            saved = app_settings.load_panel()
        self._startup_panel_state = None
        shared = saved.get("shared", {}) if isinstance(saved, dict) else {}
        shapes_state = saved.get("shapes", {}) if isinstance(saved, dict) else {}

        # Apply persisted values BEFORE wiring autosave, so restoring them
        # doesn't immediately trigger a (redundant) save.
        if isinstance(shared, dict):
            for key, w, kind in self._shared_setting_specs():
                if key in shared:
                    set_widget_value(w, kind, shared[key])
        # SDF blowup lives on the Mesh-settings panel (not a shared widget).  Its
        # startup value was already supplied to the first SDF worker; applying
        # it here again keeps the control synchronized when no default mesh was
        # available.
        if isinstance(shared, dict) and (
                "blowup_fraction" in shared or "blowup" in shared):
            try:
                if "blowup_fraction" in shared:
                    fraction = float(shared["blowup_fraction"])
                else:
                    fraction = legacy_voxel_blowup_to_thickness_fraction(
                        float(shared["blowup"]))
                self._mesh_settings.set_blowup_fraction(fraction)
                self._on_sdf_blowup_changed(
                    self._mesh_settings.blowup_fraction())
            except Exception:
                pass
        if isinstance(shapes_state, dict):
            for shape in self._shapes:
                st = shapes_state.get(shape.id)
                if isinstance(st, dict):
                    shape.options_widget()          # ensure widgets exist
                    shape.apply_panel_state(st)

        # Restore the last selected shape (only if it's available).
        last = saved.get("shape") if isinstance(saved, dict) else None
        sel = self._shapes_by_id.get(last)
        if sel is not None and sel.available and sel is not self._shape:
            self._shape = sel
            self._mount_shape_options(sel)
            self._update_primitive_labels()
            self._select_shape_in_combo(sel)

        # Wire autosave on every change (shared widgets + each shape's widgets).
        kick = lambda *_: self._panel_save_timer.start()
        for _key, w, kind in self._shared_setting_specs():
            widget_change_signal(w, kind).connect(kick)
        self._mesh_settings.blowupChanged.connect(kick)   # persist SDF blowup too
        for shape in self._shapes:
            shape.options_widget()          # ensure widgets exist before wiring
            shape.connect_changed(lambda: self._panel_save_timer.start())

    def _save_panel_settings(self) -> None:
        shared = {key: widget_value(w, kind)
                  for key, w, kind in self._shared_setting_specs()}
        shared["blowup_fraction"] = self._mesh_settings.blowup_fraction()
        shapes_state = {s.id: s.panel_state() for s in self._shapes if s.available}
        app_settings.save_panel({
            "shape": self._shape.id,
            "shared": shared,
            "shapes": shapes_state,
        })

    def _build_toolbar(self):
        act_compute = QtGui.QAction("Compute SDF Grid (G)", self)
        act_compute.setShortcut(QtGui.QKeySequence("G"))
        act_compute.triggered.connect(self._on_compute_all)

        act_maximize = QtGui.QAction("Toggle Maximise (F11)", self)
        act_maximize.setShortcut(QtGui.QKeySequence("F11"))
        act_maximize.triggered.connect(self._toggle_maximize)

        # No top toolbar — these actions are kept only for their keyboard
        # shortcuts (G = compute SDF grid, F11 = toggle maximise).
        self.addAction(act_compute)
        self.addAction(act_maximize)

    def _toggle_maximize(self) -> None:
        # Windowed fullscreen ↔ normal window (never exclusive fullscreen, which
        # makes combo-box popups appear behind the window on Windows).
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def keyPressEvent(self, event) -> None:
        if event.key() == QtCore.Qt.Key.Key_Escape and self.isMaximized():
            self.showNormal()
            return
        super().keyPressEvent(event)

    def _connect_signals(self):
        self._viewer.widget.fileDropped.connect(self._on_file_dropped)
        self._mesh_sdf_panel.computeRequested.connect(self._on_compute_all)
        self._mesh_combo.activated.connect(self._on_combo_selected)
        self._btn_refresh.clicked.connect(self._scan_mesh_dir)
        self._btn_open_dir.clicked.connect(self._open_mesh_dir)
        self._btn_fit.clicked.connect(self._on_fit_clicked)
        self._btn_stop.clicked.connect(self._on_stop_clicked)
        self._chk_region_budget.toggled.connect(
            self._on_region_budget_toggled)

        # ── Rig mode signals ──
        self._rig_panel.poseChanged.connect(self._on_rig_pose_changed)
        self._rig_panel.jointEditRequested.connect(self._viewer.select_joint)
        self._viewer.connect_joint_rotation_controls(
            self._rig_panel.set_joint_rotation,
            self._rig_panel.reset_joint_rotation,
            self._rig_panel.reset_joint_rotations,
            self._rig_panel.select_joint,
            limits_changed=self._rig_panel._update_systematic_summary)
        self._rig_panel.rigLoaded.connect(lambda _rig: MainWindow._sync_morph_curves(self))
        self._rig_panel.fitRequested.connect(self._on_native_fit_requested)
        self._rig_panel.morphPreviewChanged.connect(self._on_morph_preview_changed)
        self._rig_panel.animationPoseChanged.connect(self._on_animation_pose)
        self._rig_panel.animationStateChanged.connect(self._on_animation_state_changed)
        self._rig_panel.saveMorphRequested.connect(self._on_save_morph_fit)
        self._rig_panel.loadMorphRequested.connect(self._on_load_morph_fit)
        self._rig_panel.savePrimitiveSetRequested.connect(
            lambda: MainWindow._on_save_primitive_set(self))
        self._rig_panel.openPrimitiveSetRequested.connect(
            lambda: MainWindow._on_open_primitive_set(self))
        self._rig_panel.exportUnityRequested.connect(self._on_export_unity_clicked)

    # ── runtime light/dark switching ──────────────────────────────────────

    def changeEvent(self, event):
        # The OS / Qt switching colour scheme delivers an ApplicationPaletteChange
        # to every widget; re-colour our custom-styled ones (standard widgets
        # follow the palette automatically).
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.Type.ApplicationPaletteChange,
            QtCore.QEvent.Type.PaletteChange,
        ) and not getattr(self, "_applying_theme", False):
            self._apply_theme()

    def _apply_theme(self) -> None:
        if not hasattr(self, "_btn_primary"):
            return                      # window not fully built yet
        is_dark = theme.is_dark_mode()
        signature = (theme.BLUE, theme.YELLOW, is_dark)
        if getattr(self, "_last_theme_signature", None) == signature:
            return
        self._last_theme_signature = signature
        if getattr(self, "_applying_theme", False):
            return
        self._applying_theme = True
        try:
            # pyqtgraph defaults for any widgets created afterwards.
            if is_dark:
                pg.setConfigOptions(foreground="d", background="k")
            else:
                pg.setConfigOptions(foreground="k", background="w")
            self._viewer.apply_theme()
            self._mesh_sdf_panel.apply_theme()
            self._run_tracker.apply_theme()
            self._dashboard.apply_theme()
            self._morph_curves.apply_theme()
            self._morph_error.apply_theme()
            if not getattr(self, "_color_dialog_active", False):
                self._schedule_brand_icon_update()
                self._clear_custom_ui_style()
            self._style_workspace()
            self._refresh_color_swatches()
            self._style_progress_bar()
        finally:
            self._applying_theme = False

    def _schedule_brand_icon_update(self) -> None:
        if hasattr(self, "_brand_icon_timer"):
            self._brand_icon_timer.start()

    def _update_brand_icon(self) -> None:
        # Do not set a new QIcon while the native/non-native QColorDialog is
        # actively emitting live colour changes; on Windows that can destabilise
        # the dialog/window-icon plumbing.  Reschedule until the dialog closes.
        if getattr(self, "_color_dialog_active", False):
            self._schedule_brand_icon_update()
            return
        icon = branding.make_sdf_icon()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.setWindowIcon(icon)
        self.setWindowIcon(icon)

    def _clear_custom_ui_style(self) -> None:
        """Use Qt's native widget styling; branding stays in logo/progress/view."""
        if self.styleSheet():
            self.setStyleSheet("")

    # ── status-bar progress bar (themed + animated) ───────────────────────

    def _style_progress_bar(self) -> None:
        """Theme the status-bar progress bar with the brand colours.

        The filled chunk is a primary→secondary gradient so it tracks the
        user's chosen colours live (re-applied from ``_apply_theme``).
        """
        if not hasattr(self, "_sdf_progress"):
            return
        primary = theme.BLUE_HEX
        secondary = theme.YELLOW_HEX
        fg = "#e6e6e6" if theme.is_dark_mode() else "#1e1e1e"
        css = f"""
            QProgressBar {{
                border: 1px solid rgba(128, 128, 128, 0.5);
                border-radius: 7px;
                background: rgba(128, 128, 128, 0.22);
                text-align: center;
                color: {fg};
                min-height: 16px;
                padding: 0px;
            }}
            QProgressBar::chunk {{
                border-radius: 6px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                            stop:0 {primary}, stop:1 {secondary});
            }}
        """
        self._sdf_progress.setStyleSheet(css)
        if hasattr(self, "_overall_progress"):
            self._overall_progress.setStyleSheet(css)

    def _update_progress_label(self, value: int) -> None:
        """Sync the left label's percentage to *value* (in bar units)."""
        span = max(1, self._sdf_progress.maximum())
        pct = int(round(value / span * 100))
        self._progress_label.setText(
            f"{self._progress_msg} · {pct}%" if self._progress_msg else f"{pct}%")

    def _progress_begin(self, msg: str) -> None:
        """Show the progress area, reset to 0, and set the activity label."""
        self._progress_msg = msg
        self._progress_anim.stop()
        self._sdf_progress.setValue(0)
        self._sdf_progress.setVisible(True)
        self._update_progress_label(0)
        self._progress_label.setVisible(True)

    def _progress_set(self, value: float, msg: str | None = None) -> None:
        """Lerp the bar toward *value* (a 0–100 percentage); update the label."""
        if msg is not None:
            self._progress_msg = msg
        self._sdf_progress.setVisible(True)
        self._progress_label.setVisible(True)
        span = self._sdf_progress.maximum()
        target = int(max(0, min(span, round(value / 100.0 * span))))
        self._progress_anim.stop()
        self._progress_anim.setStartValue(self._sdf_progress.value())
        self._progress_anim.setEndValue(target)
        self._progress_anim.start()
        # Sync immediately too, so a no-op animation (start == target) or a
        # message-only change still refreshes the label.
        self._update_progress_label(self._sdf_progress.value())

    def _progress_end(self) -> None:
        """Hide the progress bar and its activity label."""
        self._progress_anim.stop()
        self._progress_msg = ""
        self._sdf_progress.setVisible(False)
        self._progress_label.clear()
        self._progress_label.setVisible(False)

    # ── overall (bone-separation) progress bar ────────────────────────────

    def _update_overall_label(self, value: int) -> None:
        """Sync the overall bar's label percentage to *value* (in bar units)."""
        span = max(1, self._overall_progress.maximum())
        pct = int(round(value / span * 100))
        self._overall_label.setText(
            f"{self._overall_msg} · {pct}%" if self._overall_msg else f"{pct}%")

    def _overall_begin(self, msg: str) -> None:
        """Show the overall progress bar, reset to 0, and set the label."""
        self._overall_msg = msg
        self._overall_anim.stop()
        self._overall_progress.setValue(0)
        self._overall_progress.setVisible(True)
        self._update_overall_label(0)
        self._overall_label.setVisible(True)

    def _overall_set(self, value: float, msg: str | None = None) -> None:
        """Lerp the overall bar toward *value* (0–100 %); update the label."""
        if msg is not None:
            self._overall_msg = msg
        self._overall_progress.setVisible(True)
        self._overall_label.setVisible(True)
        span = self._overall_progress.maximum()
        target = int(max(0, min(span, round(value / 100.0 * span))))
        self._overall_anim.stop()
        self._overall_anim.setStartValue(self._overall_progress.value())
        self._overall_anim.setEndValue(target)
        self._overall_anim.start()
        self._update_overall_label(self._overall_progress.value())

    def _overall_end(self) -> None:
        """Hide the overall progress bar and its label."""
        self._overall_anim.stop()
        self._overall_msg = ""
        self._overall_progress.setVisible(False)
        self._overall_label.clear()
        self._overall_label.setVisible(False)

    # ── provisional colour pickers ───────────────────────────────────────

    def _refresh_color_swatches(self) -> None:
        for btn, rgb in ((self._btn_primary, theme.BLUE),
                         (self._btn_secondary, theme.YELLOW)):
            btn.setStyleSheet(
                f"background-color: {theme.hex_str(rgb)};"
                " border: 1px solid #888; border-radius: 3px;")

    def _pick_color(self, swatch_btn, getter, setter) -> None:
        """Open a live colour dialog; previews update the whole UI immediately.

        Uses the non-native Qt dialog so ``currentColorChanged`` fires live while
        dragging.  Cancelling reverts to the colour in use when it opened.
        """
        original = getter()
        dlg = QtWidgets.QColorDialog(QtGui.QColor(*original), self)
        dlg.setOption(
            QtWidgets.QColorDialog.ColorDialogOption.DontUseNativeDialog, True)
        self._color_dialog_active = True

        def _live(c: QtGui.QColor) -> None:
            if not c.isValid():
                return
            setter((c.red(), c.green(), c.blue()))
            self._apply_theme()

        def _revert() -> None:
            setter(original)
            self._apply_theme()

        dlg.currentColorChanged.connect(_live)
        dlg.rejected.connect(_revert)
        # Remember the final choice across restarts (fires after accept/revert),
        # then update the dynamic icon once the colour dialog is gone.
        def _finished(_result: int) -> None:
            self._color_dialog_active = False
            theme.save_colors()
            self._last_theme_signature = None
            self._apply_theme()
            self._update_brand_icon()

        dlg.finished.connect(_finished)
        dlg.open()

    # ── mesh directory scanning ───────────────────────────────────────────

    @staticmethod
    def _norm_path(p) -> str:
        """Normalised absolute path used as the combo's per-file data key."""
        return os.path.normcase(os.path.abspath(str(p)))

    def _scan_mesh_dir(self):
        self._mesh_combo.blockSignals(True)
        prev_data = self._mesh_combo.currentData()
        self._mesh_combo.clear()
        self._mesh_combo.addItem("— select mesh —")

        if self._mesh_dir.is_dir():
            files = sorted(
                f for f in self._mesh_dir.iterdir()
                if f.is_file() and f.suffix.lower() in MESH_EXTENSIONS
            )
            for f in files:
                self._mesh_combo.addItem(f.name, self._norm_path(f))

        # Re-add session meshes loaded from outside the dir so a rescan doesn't
        # drop them from the selector.  External files that no longer exist are
        # forgotten; the special (in-memory) loaders are always re-added.
        self._extra_mesh_paths = {
            k: orig for k, orig in self._extra_mesh_paths.items()
            if os.path.isfile(orig)}
        for key, orig in self._extra_mesh_paths.items():
            if self._mesh_combo.findData(key) < 0:
                self._mesh_combo.addItem(Path(orig).name, key)
        for key, label in self._special_mesh_labels.items():
            if self._mesh_combo.findData(key) < 0:
                self._mesh_combo.addItem(label, key)

        if prev_data is not None:
            idx = self._mesh_combo.findData(prev_data)
            if idx >= 1:
                self._mesh_combo.setCurrentIndex(idx)
        self._mesh_combo.blockSignals(False)

    def _register_file_in_combo(self, path: str) -> int:
        """Ensure *path* has a selector entry (adding external files); return idx."""
        key = self._norm_path(path)
        idx = self._mesh_combo.findData(key)
        if idx < 0:
            # A file from outside the mesh dir — add it and remember it (with its
            # original path, to preserve display casing) so a later folder rescan
            # keeps it selectable.
            self._extra_mesh_paths[key] = str(path)
            self._mesh_combo.addItem(Path(path).name, key)
            idx = self._mesh_combo.findData(key)
        return idx

    def _select_loaded_mesh(self, path: str) -> None:
        """Register *path* if needed and show it as the current selection."""
        idx = self._register_file_in_combo(path)
        self._mesh_combo.blockSignals(True)
        self._mesh_combo.setCurrentIndex(idx if idx >= 1 else 0)
        self._mesh_combo.blockSignals(False)

    def _on_combo_selected(self, idx: int):
        if idx < 1:
            return
        data = self._mesh_combo.itemData(idx)
        if data in self._special_mesh_loaders:
            self._special_mesh_loaders[data]()
            return
        if data:
            self._load_mesh(data)

    def _open_mesh_dir(self):
        path = str(self._mesh_dir.resolve())
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    # ── slots ─────────────────────────────────────────────────────────────

    def _on_file_dropped(self, path: str):
        self._load_mesh(path)

    def _load_mesh(self, path: str):
        # ── Try as rigged mesh first (if rig mode possible) ──
        rigged = try_load_rigged(path, target_scale=1.0)
        if rigged is not None:
            self._load_rigged_mesh(path, rigged)
            return

        # ── Static mesh (original behaviour) ──
        self._prepare_model_change()
        self._rig_panel.setChecked(False)  # Deactivate rig mode
        MainWindow._set_rig_ui(self, False)  # Hide rig-only steps and options
        self._viewer.remove_skeleton()     # No skeleton → hide its overlay toggle
        self._mesh_settings.set_region_available(False)  # no rig → no regions
        self._bone_centers = None
        self._bone_expected_counts = None
        self._pose_correctives = None
        self._morph_driver = None
        self._morph_preview_timer.stop()
        self._pending_systematic_after_sdf = None
        self._pending_full_fit_after_sdf = None
        try:
            mesh = load_and_prepare(path, target_scale=1.0)
            verts = mesh.vertices.view(np.ndarray)
            faces = mesh.faces.view(np.ndarray)

            self._set_base_mesh(verts, faces)
            self._viewer.show_mesh(verts, faces)
            self._ensure_sdf_idle()
            self._sdf.set_mesh(verts, faces)
            self._current_mesh_name = Path(path).name

            self._select_loaded_mesh(path)

            self._status.showMessage(
                f"Loaded: {path} | verts={len(verts)} faces={len(faces)} | device={self._device}"
            )
            self._on_compute_all()

        except Exception as e:
            self._status.showMessage(f"Failed to load: {path} ({e})")

    def _load_rigged_mesh(self, path: str, rigged):
        """Load a rigged mesh file and activate rig mode."""
        self._activate_rigged_mesh(
            rigged, Path(path).name, lambda: self._select_loaded_mesh(path))

    def _preview_smplx_body(self, body: dict) -> None:
        """Draw the body the SMPL-X sliders describe right away (display only).

        The loaded model, its SDF and fits stay as they are until the rig is
        loaded (the tab's auto-load does that once the sliders rest).  The old
        primitives are hidden because they no longer match what is shown.
        """
        self._viewer.clear_ellipsoids()
        self._viewer.show_mesh(body["vertices"], body["faces"])
        self._viewer.show_bones(body["joints"], body["parents"], joint_names=body["names"])
        self._status.showMessage(
            f"SMPL-X preview: height {body['height_m']:.3f} m (not loaded yet)")

    def _load_smplx_rig(self, rigged, label: str = "") -> None:
        """Open a body from the SMPL-X tab in rig mode.

        It is not a file, so the mesh selector gets one in-memory entry that
        re-opens the most recent body when it is picked again.  The file-safe
        ``rigged.mesh_name`` names saved fits; *label* is only displayed.
        """
        key = "::smplx::"
        label = label or rigged.mesh_name or "SMPL-X"
        self._smplx_rig_cache = rigged

        def select():
            self._special_mesh_labels[key] = label
            idx = self._mesh_combo.findData(key)
            self._mesh_combo.blockSignals(True)
            if idx < 0:
                self._mesh_combo.addItem(label, key)
                idx = self._mesh_combo.findData(key)
            else:
                self._mesh_combo.setItemText(idx, label)
            self._mesh_combo.setCurrentIndex(idx)
            self._mesh_combo.blockSignals(False)

        self._special_mesh_loaders[key] = lambda: self._activate_rigged_mesh(
            self._smplx_rig_cache, self._smplx_rig_cache.mesh_name, select)
        self._activate_rigged_mesh(rigged, rigged.mesh_name, select)

    def _activate_rigged_mesh(self, rigged, name: str, select_in_combo) -> None:
        """Activate rig mode for *rigged*; *select_in_combo* updates the selector."""
        self._prepare_model_change()
        self._precomputed_meshes = {}
        self._pending_pose_mesh = None
        self._pose_correctives = None
        self._morph_driver = None
        self._morph_preview_timer.stop()
        self._pending_systematic_after_sdf = None
        self._pending_full_fit_after_sdf = None
        self._rig_panel.setChecked(True)
        self._rig_panel.set_rigged_mesh(rigged)
        MainWindow._set_rig_ui(self, True)  # Reveal rig-only steps and options
        self._mesh_settings.set_region_available(True)  # enable Mesh Blowup
        self._bone_centers = self._compute_bone_centers(rigged)
        self._bone_expected_counts = self._compute_bone_expected_counts(rigged)

        verts = rigged.vertices
        faces = rigged.faces

        self._set_base_mesh(verts, faces)
        self._viewer.show_mesh(verts, faces)
        self._ensure_sdf_idle()
        self._set_rig_sdf_mesh(verts, faces, Pose.t_pose())
        self._current_mesh_name = name

        # Show skeleton bones in bind pose
        self._show_skeleton_for_pose(rigged, None)

        select_in_combo()

        self._status.showMessage(
            f"Rigged mesh: {name} | verts={len(verts)} faces={len(faces)} | "
            f"{rigged.skeleton.num_bones} bones | {len(rigged.poses)} poses"
        )
        self._on_compute_all()

    def _primitive_bone_info(self, index: int, count: int):
        """Rig assignment of displayed primitive *index* (viewer info provider).

        Only a bone layout with exactly the displayed population count is
        trusted; a live fit or a detail-zone preview shows other primitives.
        """
        panel = getattr(self, "_rig_panel", None)
        rig = panel.rigged_mesh if panel is not None and panel.is_active else None
        if rig is None:
            return None
        bones = rig.skeleton.bones
        layout = panel.bone_local
        if layout is None or layout.num_ellipsoids != count or not 0 <= index < count:
            return {"note": "Not assigned (run 1 · Fit Base Pose)"}

        def name(bone_index):
            bone_index = int(bone_index)
            return bones[bone_index].name if 0 <= bone_index < len(bones) else f"#{bone_index}"

        assignments = np.asarray(layout.bone_assignments).reshape(-1)
        bone_index = int(assignments[index])
        same_bone = np.flatnonzero(assignments == bone_index)
        info = {
            "bone_index": bone_index,
            "bone_name": name(bone_index),
            "parent_name": None,
            "bone_primitive_count": int(len(same_bone)),
            "bone_primitive_rank": int(np.searchsorted(same_bone, index)),
            "local_center": np.asarray(layout.local_centers[index], dtype=np.float64),
        }
        if 0 <= bone_index < len(bones):
            parent = int(bones[bone_index].parent_index)
            info["parent_name"] = name(parent) if parent >= 0 else None
        if layout.attachment_joints is not None and layout.attachment_weights is not None:
            pairs = [(name(j), float(w)) for j, w in zip(
                layout.attachment_joints[index], layout.attachment_weights[index]) if w > 1e-3]
            info["attachments"] = sorted(pairs, key=lambda pair: -pair[1])
        return info

    def _show_skeleton_for_pose(self, rigged, pose):
        """Render skeleton bones for a given pose (None = bind pose)."""
        world = rigged.skeleton.compute_world_transforms(pose)
        positions = world[:, :3, 3]
        rotations = joint_rotation_frames(world)
        rotations = rotation_matrix(*self._mesh_rotation)[None] @ rotations
        # The global mesh rotation applies to the skeleton too.
        positions = self._apply_rotation(np.asarray(positions, dtype=np.float32))
        parent_indices = np.array(
            [b.parent_index for b in rigged.skeleton.bones], dtype=np.int32,
        )
        angles = edited = None
        panel = getattr(self, "_rig_panel", None)
        if (panel is not None and panel.rigged_mesh is rigged and panel.is_active
                and not panel._pose_training_running):
            angles, edited = panel.joint_rotation_state(pose)
        self._viewer.show_bones(
            positions, parent_indices, joint_rotations=rotations,
            joint_names=[bone.name for bone in rigged.skeleton.bones],
            joint_dofs=[bone.joint_dof for bone in rigged.skeleton.bones],
            rig_key=rigged.skeleton, joint_angles=angles, joint_edited=edited)

    def _bone_motion_data(self, num_poses: int):
        """Rig motion for bone-aware fitting, in the frame of the fit to start.

        The base fit runs on the rig mesh deformed into the SDF's source pose
        and rotated by the display rotation about the bind-pose pivot.  The
        motion data must live in exactly that frame; if the mesh on screen does
        not match it, the term is skipped instead of pulling in wrong places.
        """
        rigged = self._rig_panel.rigged_mesh
        if rigged is None or int(num_poses) <= 0:
            return None
        context = getattr(self, "_fitted_primitive_context", None)
        base_pose = (context[1] if context is not None and context[0] is rigged
                     else Pose.t_pose())
        angles = tuple(float(a) for a in getattr(self, "_fitted_primitive_rotation", (0, 0, 0)))
        rotation = rotation_matrix(*angles) if any(angles) else None
        try:
            data = build_rig_motion(
                rigged.skeleton, rigged.vertices, rigged.faces,
                rigged.skin_joints, rigged.skin_weights, base_pose,
                frame_rotation=rotation,
                frame_pivot=getattr(self, "_mesh_rot_center", None),
                num_poses=int(num_poses))
        except Exception as exc:
            print(f"[BoneMotion] disabled for this fit: {exc}")
            return None
        geometry = self._viewer.mesh_geometry()
        if geometry is not None and len(geometry[0]) == len(data.vertices):
            shown = np.asarray(geometry[0], dtype=np.float32)
            extent = float(np.ptp(shown, axis=0).max()) or 1.0
            error = float(np.abs(shown - data.vertices).max())
            if error > 1.0e-3 * extent:
                print(f"[BoneMotion] disabled: rig frame does not match the fitted "
                      f"mesh (max deviation {error:.4g})")
                return None
        return data

    def _seam_joint_positions(self, motion=None):
        """Mobile rig joints in the frame of the fit to start (None without a matching rig).

        Detail-zone seams use them so the free seam band never reaches past a
        joint.  Reuses the fit's bone-motion data; otherwise builds it with a
        single test pose, which also checks that the rig matches the mesh.
        """
        if motion is None:
            rig_panel = getattr(self, "_rig_panel", None)
            if rig_panel is None or rig_panel.rigged_mesh is None:
                return None
            motion = MainWindow._bone_motion_data(self, 1)
        if motion is None:
            return None
        mobile = np.asarray(motion.joint_mobile, dtype=bool)
        return np.asarray(motion.joint_positions, dtype=np.float32)[mobile]

    @staticmethod
    def _compute_bone_centers(rigged) -> np.ndarray | None:
        """Bind-pose centre of each bone segment (parent-joint → joint midpoint).

        One representative point per actual bone (root joints, which have no
        parent segment, are skipped) for the bone-awareness penalty.
        """
        positions, _ = rigged.skeleton.compute_bone_positions_rotations(None)
        positions = np.asarray(positions, dtype=np.float32)
        centers = []
        for i, b in enumerate(rigged.skeleton.bones):
            pi = b.parent_index
            if pi is not None and pi >= 0:
                centers.append(0.5 * (positions[i] + positions[pi]))
        if not centers:
            return None
        return np.asarray(centers, dtype=np.float32)

    @staticmethod
    def _compute_bone_expected_counts(rigged) -> np.ndarray | None:
        """Relative expected ellipsoid counts from bone-owned mesh size."""
        positions, _ = rigged.skeleton.compute_bone_positions_rotations(None)
        positions = np.asarray(positions, dtype=np.float32)
        area_per_bone = None
        try:
            verts = np.asarray(rigged.vertices, dtype=np.float32).reshape(-1, 3)
            faces = np.asarray(rigged.faces, dtype=np.int64).reshape(-1, 3)
            joints = np.asarray(rigged.skin_joints).reshape(len(verts), -1).astype(np.int64)
            weights = np.asarray(rigged.skin_weights, dtype=np.float32).reshape(len(verts), -1)
            if joints.shape == weights.shape and len(faces) > 0:
                dominant = joints[np.arange(len(verts)), np.argmax(weights, axis=1)]
                tri = verts[faces]
                tri_area = 0.5 * np.linalg.norm(
                    np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                    axis=1,
                )
                area_per_bone = np.zeros(rigged.skeleton.num_bones, dtype=np.float64)
                dom_tri = dominant[faces]
                for j in range(3):
                    np.add.at(area_per_bone, dom_tri[:, j], tri_area / 3.0)
        except Exception:
            area_per_bone = None

        sizes = []
        for i, b in enumerate(rigged.skeleton.bones):
            pi = b.parent_index
            if pi is not None and pi >= 0:
                length = float(np.linalg.norm(positions[i] - positions[pi]))
                area = 0.0 if area_per_bone is None else float(area_per_bone[i])
                sizes.append(max(area, length, 1.0e-6))
        if not sizes:
            return None
        return np.asarray(sizes, dtype=np.float32)

    # ── Rig-mode: pose changed ───────────────────────────────────────

    def _on_rig_pose_changed(self, pose_index: int):
        """User selected a pose — switch the view *instantly*; SDF updates async.

        Only the cheap, visible parts (deform → mesh + skeleton + ellipsoids)
        run here so scrubbing through poses stays real-time.  The expensive n³
        SDF recompute is debounced and run on the background ``SdfWorker`` (see
        ``_recompute_pose_sdf``) once the user settles on a pose.
        """
        if not self._rig_panel.is_active:
            return

        rm = self._rig_panel.rigged_mesh
        if rm is None:
            return
        if getattr(self._rig_panel, "animation_active", False):
            MainWindow._on_animation_pose(self, self._rig_panel.current_pose, 0.0, None)
            return

        frame = self._rig_panel.current_pose_frame
        pose = self._rig_panel.pose_at_frame(frame)
        MainWindow._sync_morph_curves(self)

        # ── Instant, non-blocking visible update ──
        deformed = self._rig_panel.get_deformed_mesh(frame)
        if deformed is not None:
            # The global mesh rotation rides on top of every pose.
            deformed = self._apply_rotation(deformed)
            self._viewer.show_mesh(deformed, rm.faces)

            self._show_skeleton_for_pose(rm, pose)

            # Defer the heavy SDF recompute; keep only the latest pose pending.
            if self._suppress_pose_sdf_recompute:
                self._pending_pose_mesh = None
                self._pose_sdf_timer.stop()
            else:
                self._pending_pose_mesh = (deformed, rm.faces)
                self._pose_sdf_timer.start()

        MainWindow._render_rig_primitives(self, pose, frame=frame)

        self._status.showMessage(
            f"Pose {frame:.2f}: {pose.name}"
        )

    def _sync_morph_curves(self):
        panel = getattr(self, "_morph_curves", None)
        if panel is None:
            return
        rig = self._rig_panel.rigged_mesh if self._rig_panel.is_active else None
        library = getattr(self, "_pose_correctives", None)
        if library is not None and library.base is not self._rig_panel.bone_local:
            library = None
        function = None
        if rig is not None and library is not None and not getattr(self._rig_panel, "_pose_training_running", False):
            function = MainWindow._joint_function_for(self, library)
        panel.set_source(rig, library, function)

    def _render_rig_primitives(self, pose, *, frame=None, dt=0.0, playback_time=None):
        """Draw the rig primitives in *pose*: morphed when a morph fit exists, else the base."""
        panel = self._rig_panel
        mapper = panel.mapper
        library = self._pose_correctives
        if library is not None and mapper is not None and library.base is panel.bone_local:
            self._viewer.set_pose_fit_reference(library.base.local_radii)
            self._render_pose_morph(pose, frame=frame, dt=dt, playback_time=playback_time)
            return
        self._viewer.set_pose_fit_reference(None)
        bone_local = panel.bone_local
        if bone_local is None or mapper is None:
            MainWindow._update_pose_error(self, pose, None, None, "none", None, dt, playback_time)
            return
        pose_map = MainWindow._rig_pose_map(self, bone_local, pose)
        wc, wr, wq = (RigWorldTransform.apply(bone_local, pose_map) if pose_map is not None
                      else mapper.local_to_world_np(bone_local, pose))
        render_shape = self._shapes_by_id.get(
            getattr(bone_local, "primitive_type", "ellipsoid"), self._shape)
        wc, wq = MainWindow._pose_preview_parameters(self, wc, wq)
        render_shape.render(self._viewer, wc, wr, wq, getattr(bone_local, "shape_exponents", None))
        MainWindow._update_pose_error(self, pose, None, bone_local, "none", None, dt, playback_time,
                                      pose_map)

    def _morph_driver_for(self, library):
        panel = self._rig_panel
        settings = panel.morph_settings()
        driver = getattr(self, "_morph_driver", None)
        if (driver is None or driver.library is not library
                or driver.skeleton is not panel.rigged_mesh.skeleton or driver.settings != settings):
            driver = NativeMorphDriver(panel.rigged_mesh.skeleton, library, settings)
            self._morph_driver = driver
        return driver

    def _joint_function_for(self, library):
        """Joint functions fitted to *library*'s keys (cached; refitted when the keys change)."""
        cached = getattr(self, "_joint_function", None)
        if cached is not None and cached[0] is library and cached[1] == len(library.keys):
            return cached[2]
        panel = self._rig_panel
        try:
            model = JointFunctionModel(panel.rigged_mesh.skeleton, library)
            model.gate_by_geometry(panel.rigged_mesh)
            text = f"Joint functions: {model.summary()} · fitted in {model.fit_seconds:.1f} s"
        except (ValueError, np.linalg.LinAlgError) as exc:
            model, text = None, f"Joint functions unavailable: {exc}"
        self._joint_function = (library, len(library.keys), model)
        if hasattr(panel, "set_function_summary"):
            panel.set_function_summary(text)
        return model

    def _rig_pose_map(self, layout, pose):
        """Vectorized local→world map shared by the preview and the error meter."""
        rig = self._rig_panel.rigged_mesh
        if rig is None or layout is None:
            return None
        transform = getattr(self, "_rig_transform", None)
        try:
            if transform is None or not transform.matches(rig.skeleton, layout):
                transform = RigWorldTransform(rig.skeleton, layout)
                self._rig_transform = transform
            return transform.pose_map(pose)
        except (ValueError, np.linalg.LinAlgError):
            return None

    def _update_pose_error(self, pose, library, shown, active, driver, dt=0.0, playback_time=None,
                           pose_map=None):
        """Measure the total error of the shown primitives (and the alternatives) in *pose*."""
        view = getattr(self, "_morph_error", None)
        panel = self._rig_panel
        rig = panel.rigged_mesh
        if view is None:
            return
        base = library.base if library is not None else shown
        if rig is None or base is None:
            view.set_unavailable("Fit a base pose to measure the error.")
            return
        if playback_time is not None:
            # While playing, about 8 measurements per second are enough for the
            # plot; the skipped time still advances the reference key blend.
            self._error_pending_dt = getattr(self, "_error_pending_dt", 0.0) + float(dt or 0.0)
            last = getattr(self, "_error_last_playback", None)
            if last is not None and 0 <= playback_time - last < 0.12:
                return
            self._error_last_playback = playback_time
            dt, self._error_pending_dt = self._error_pending_dt, 0.0
        meter = getattr(self, "_error_meter", None)
        try:
            skip_buried = bool(getattr(self, "_settings", {}).get("direct_fit_ignore_buried", True))
            if meter is None or not meter.matches(rig, base, skip_buried):
                meter = SurfaceErrorMeter(rig, base, getattr(library, "base_pose", None),
                                          skip_buried=skip_buried)
                self._error_meter = meter
            series = {"none": base}
            if active != "none":
                series[active] = shown
            if library is not None and not panel._pose_training_running:
                if "keys" not in series:
                    reference = driver if driver is not None else MainWindow._morph_driver_for(self, library)
                    if reference.has_descriptors:
                        series["keys"] = reference.evaluate(pose, dt=dt)
                if "function" not in series:
                    function = MainWindow._joint_function_for(self, library)
                    if function is not None:
                        series["function"] = function.evaluate(pose)
            errors = meter.measure_many(pose, series, pose_map=pose_map)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            view.set_unavailable(f"Error could not be measured: {exc}")
            return
        view.update_errors(errors, active, height=meter.height, playback_time=playback_time)

    def _render_pose_morph(self, pose, *, frame=None, dt=0.0, playback_time=None):
        """Update shape deltas from actual joint rotations, independently of source."""
        panel = self._rig_panel
        library = self._pose_correctives
        timer = getattr(self, "_morph_preview_timer", None)
        if library is None or panel.rigged_mesh is None or library.base is not panel.bone_local:
            if timer is not None:
                timer.stop()
            return
        driver, active = None, "none"
        if panel.morph_preview_enabled:
            driver = MainWindow._morph_driver_for(self, library)
            function = None
            if getattr(panel, "morph_model", "keys") == "function" and not panel._pose_training_running:
                function = MainWindow._joint_function_for(self, library)
            if function is not None:
                corrected, active = function.evaluate(pose), "function"
                if timer is not None:
                    timer.stop()
            else:
                # Older in-memory libraries without descriptors retain their original
                # timeline preview. New/native and API-trained keys use pose matching.
                corrected = (driver.evaluate(pose, dt=dt) if driver.has_descriptors
                             else library.corrected_blend(panel.current_pose_frame if frame is None else frame))
                active = "keys"
                if (timer is not None and not driver.settled and not panel._pose_training_running
                        and not getattr(panel, "animation_playing", False)):
                    if not timer.isActive():
                        self._morph_last_tick = time.perf_counter()
                        timer.start()
                elif timer is not None:
                    timer.stop()
        else:
            corrected = library.corrected_bone_local(None)
            if timer is not None:
                timer.stop()
        pose_map = MainWindow._rig_pose_map(self, library.base, pose)
        wc, wr, wq = (RigWorldTransform.apply(corrected, pose_map) if pose_map is not None
                      else panel.mapper.local_to_world_np(corrected, pose))
        wc, wq = MainWindow._pose_preview_parameters(self, wc, wq)
        render_shape = self._shapes_by_id.get(corrected.primitive_type, self._shape)
        render_shape.render(self._viewer, wc, wr, wq, corrected.shape_exponents)
        MainWindow._update_pose_error(self, pose, library, corrected, active, driver, dt,
                                      playback_time, pose_map)

    def _on_animation_pose(self, pose, dt=0.0, playback_time=None):
        """Show one animation frame: skinned mesh, skeleton and live primitives (no SDF work)."""
        panel = self._rig_panel
        rig = panel.rigged_mesh
        if rig is None or pose is None or not panel.is_active:
            return
        deformed = deform_mesh(rig.vertices, rig.skin_joints, rig.skin_weights,
                               rig.skeleton.compute_skin_matrices(pose))
        self._viewer.show_mesh(self._apply_rotation(deformed), rig.faces)
        self._show_skeleton_for_pose(rig, pose)
        MainWindow._render_rig_primitives(self, pose, dt=dt, playback_time=playback_time)

    def _on_animation_state_changed(self, active):
        panel = self._rig_panel
        self._morph_preview_timer.stop()
        if active:
            # Animation frames never change the numerical mesh SDF.
            self._cancel_pending_pose_sdf()
            self._morph_error.clear_history()
            self._error_last_playback = None
            self._error_pending_dt = 0.0
            analysis = getattr(self, "_analysis", None)
            if analysis is not None and analysis.is_open():
                analysis.show_page("pose_error")
            return
        if panel.is_active and panel.rigged_mesh is not None:
            # Back to the timeline pose, whose SDF is still current.
            self._suppress_pose_sdf_recompute = True
            try:
                self._on_rig_pose_changed(panel.current_pose_index)
            finally:
                self._suppress_pose_sdf_recompute = False

    def _pose_preview_parameters(self, centers, rotations):
        """Apply the same display rotation to primitives as to the skinned mesh."""
        angles = getattr(self, "_mesh_rotation", (0.0, 0.0, 0.0))
        if not any(angles):
            return centers, rotations
        global_q = quat_from_matrix(rotation_matrix(*angles))
        rotations = np.array([quat_multiply(global_q, q) for q in rotations], dtype=np.float32)
        return self._apply_rotation(centers), rotations

    def _fitted_parameters_in_rig_space(self):
        """Undo the display rotation baked into a native base optimization."""
        centers, rotations = self._ellipsoids.centers, self._ellipsoids.rotations
        angles = getattr(self, "_fitted_primitive_rotation", getattr(self, "_mesh_rotation", (0, 0, 0)))
        if self._api_job_id is not None or not any(angles):
            return centers, rotations
        matrix = rotation_matrix(*angles)
        pivot = np.asarray(self._mesh_rot_center)
        centers = np.asarray((centers - pivot) @ matrix + pivot, dtype=np.float32)
        inverse_q = quat_from_matrix(matrix.T)
        rotations = np.array([quat_multiply(inverse_q, q) for q in rotations], dtype=np.float32)
        return centers, rotations

    def _set_rig_sdf_mesh(self, vertices, faces, pose):
        """Keep the source pose with the numerical mesh, across UI changes."""
        self._sdf.set_mesh(vertices, faces)
        self._native_sdf_context = (
            self._rig_panel.rigged_mesh,
            Pose(pose.name, {i: local.copy() for i, local in pose.bone_locals.items()}),
            tuple(self._mesh_rotation))

    def _native_base_assignment_pose(self, rigged):
        context = getattr(self, "_fitted_primitive_context", None)
        return context[1] if context is not None and context[0] is rigged else Pose.t_pose()

    @staticmethod
    def _assignment_mesh(rigged, pose):
        return deform_mesh(rigged.vertices, rigged.skin_joints, rigged.skin_weights,
                           rigged.skeleton.compute_skin_matrices(pose))

    def _on_morph_preview_tick(self):
        panel = self._rig_panel
        if not panel.is_active or panel._pose_training_running or self._pose_correctives is None:
            self._morph_preview_timer.stop()
            return
        now = time.perf_counter()
        dt = max(0, now - self._morph_last_tick)
        self._morph_last_tick = now
        self._render_pose_morph(panel.current_pose, dt=dt)

    def _on_morph_preview_changed(self):
        if not hasattr(self, "_morph_preview_timer"):
            return
        self._morph_preview_timer.stop()
        self._morph_driver = None
        if self._rig_panel.is_active and not self._rig_panel._pose_training_running:
            self._render_pose_morph(self._rig_panel.current_pose)

    def _on_native_fit_requested(self, fit_base=True, fit_morphs=True):
        """Native rig workflow: fit the base pose, then the joint-range morph poses.

        ``fit_base`` refits the bind pose from scratch and assigns it to bones.
        ``fit_morphs`` fits every nearby joint-range pose as a morph key with
        the panel's own "Steps per morph pose" and saves the morph fit.
        """
        if self._api_job_id is not None:
            self._status.showMessage("Finish or stop the active Unity API job before starting a native pose fit.")
            return
        if not self._rig_panel.is_active or self._rig_panel.rigged_mesh is None:
            return
        if fit_morphs and not self._rig_panel.generate_systematic_source():
            self._status.showMessage("No movable joint ranges selected for morph poses.")
            return
        if not fit_base:
            if self._rig_panel.bone_local is None and self._ellipsoids is None:
                self._status.showMessage("Fit the base pose first (1 · Fit Base Pose).")
                return
            self._on_auto_pipeline_clicked()
            return
        self.stop_optimization()
        self._stop_pose_corrective_fit()
        self._morph_preview_timer.stop()
        # The base is fitted in the pose shown in the preview: the paused
        # animation frame, else the timeline pose (with manual joint edits).
        # Morph keys are stored relative to it (``base_fit_pose``).
        self._rig_panel.pause_animation()
        pose = MainWindow._preview_pose(self)
        self._cancel_pending_pose_sdf()
        rm = self._rig_panel.rigged_mesh
        self._pending_systematic_after_sdf = rm
        self._pending_systematic_fit_morphs = bool(fit_morphs)
        self._rig_panel.set_auto_pipeline_running(True)
        if MainWindow._pose_sdf_ready(self, rm, pose):
            self._start_systematic_after_sdf()
            return
        MainWindow._compute_rig_pose_sdf(self, rm, pose)

    def _preview_pose(self) -> Pose:
        """The pose shown in the rig preview (animation frame or timeline), copied."""
        pose = self._rig_panel.current_pose
        if pose is None:
            return Pose.t_pose()
        return Pose(pose.name, {int(i): np.array(local, dtype=np.float64, copy=True)
                                for i, local in pose.bone_locals.items()})

    @staticmethod
    def _same_pose(skeleton, a, b) -> bool:
        for index, bone in enumerate(skeleton.bones):
            bind = bone.local_bind_transform
            if not np.allclose(a.bone_locals.get(index, bind), b.bone_locals.get(index, bind),
                               rtol=0.0, atol=1.0e-9):
                return False
        return True

    def _pose_sdf_ready(self, rigged, pose) -> bool:
        """Whether the finished mesh SDF already is this rig in ``pose``."""
        context = getattr(self, "_native_sdf_context", None)
        return (self._last_mesh_result is not None
                and getattr(self, "_sdf_worker", None) is None
                and not getattr(self, "_sdf_finalize_active", False)
                and context is not None and context[0] is rigged
                and tuple(context[2]) == tuple(getattr(self, "_mesh_rotation", (0, 0, 0)))
                and MainWindow._same_pose(rigged.skeleton, context[1], pose))

    def _bind_pose_sdf_ready(self, rigged) -> bool:
        """Whether the finished mesh SDF already is this rig's bind pose."""
        return MainWindow._pose_sdf_ready(self, rigged, Pose.t_pose())

    def _compute_rig_pose_sdf(self, rigged, pose) -> None:
        """Start the mesh SDF of the rig deformed into ``pose``."""
        self._ensure_sdf_idle()
        deformed = MainWindow._assignment_mesh(rigged, pose)
        self._set_rig_sdf_mesh(self._apply_rotation(deformed), rigged.faces, pose)
        self._last_mesh_result = None
        self._on_compute_all()

    def _prepare_model_change(self):
        """Retire all work before replacing its rig and shared SDF mesh."""
        if (self._api_job_id is not None or self._sdf_worker is not None
                or self._opt_worker is not None or self._pose_corrective_worker is not None
                or self._batched_worker is not None or self._region_fit_worker is not None
                or self._region_sdf_worker is not None or self._bonesep_ctl is not None
                or getattr(self, "_detail_zone_stage", None) is not None
                or self._pending_systematic_after_sdf is not None
                or getattr(self, "_pending_full_fit_after_sdf", None) is not None):
            self._cancel_active_work(api_job_id=self._api_job_id, api_reason="Model changed")
        self._morph_preview_timer.stop()
        self._rig_panel.stop_animation(notify=False)
        self._cancel_pending_pose_sdf()
        if getattr(self, "_zone_preview", None) is not None:
            self._zone_preview.invalidate()      # redrawn when the new SDF is ready

    def _start_systematic_after_sdf(self):
        rig = self._pending_systematic_after_sdf
        fit_morphs = getattr(self, "_pending_systematic_fit_morphs", True)
        self._pending_systematic_after_sdf = None
        self._rig_panel.set_auto_pipeline_running(False)
        if (rig is self._rig_panel.rigged_mesh and self._api_job_id is None
                and self._rig_panel.is_active and self._last_mesh_result is not None):
            MainWindow._start_native_base_fit(self, fit_morphs)

    def _start_native_base_fit(self, fit_morphs: bool) -> None:
        """Fit the bind pose from scratch; then assign to bones (+ morph poses)."""
        self._rig_panel.set_bone_local(None)
        self._pose_correctives = None
        self._morph_driver = None
        MainWindow._sync_morph_curves(self)
        self._pending_base_assign_after_fit = True
        self._pending_pose_corrective_after_base_fit = bool(fit_morphs)
        self._rig_panel.set_auto_pipeline_running(True)
        self._status.showMessage("Fitting the base pose…")
        self._start_base_pose_optimization()

    def _on_save_morph_fit(self):
        rm = self._rig_panel.rigged_mesh
        library = self._pose_correctives
        if rm is None or library is None or not library.keys or library.base is not self._rig_panel.bone_local:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save native morph fit",
            f"{Path(self._current_mesh_name).stem or 'model'}_morph_fit.json", "JSON files (*.json)")
        if path:
            try:
                save_native_morph_fit(library, rm, path)
                self._status.showMessage(f"Saved morph fit: {path}")
            except (OSError, ValueError) as exc:
                self._status.showMessage(f"Morph fit could not be saved: {exc}")

    def _autosave_morph_fit(self):
        """Store a finished native morph-pose fit at its default location."""
        rm = self._rig_panel.rigged_mesh
        library = self._pose_correctives
        if rm is None or library is None or not library.keys:
            return None
        path = default_morph_fit_path(self._current_mesh_name or rm.mesh_name)
        try:
            save_native_morph_fit(library, rm, path)
        except (OSError, ValueError) as exc:
            self._status.showMessage(f"Morph poses fitted, but could not be saved: {exc}")
            return None
        self._rig_panel.set_morph_saved_path(path)
        self._status.showMessage(
            f"Morph poses fitted — {len(library.keys)} pose key(s) saved to {path}")
        return path

    def _on_load_morph_fit(self):
        rm = self._rig_panel.rigged_mesh
        if rm is None or self._api_job_id is not None or self._rig_panel._pose_training_running:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load native morph fit", "", "JSON files (*.json)")
        if not path:
            return
        try:
            library = load_native_morph_fit(rm, path)
            # Validate/cache the complete runtime before replacing visible data.
            driver = NativeMorphDriver(rm.skeleton, library, self._rig_panel.morph_settings())
            driver.evaluate(self._rig_panel.current_pose)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._status.showMessage(f"Morph fit could not be loaded: {exc}")
            return
        self._rig_panel.set_bone_local(library.base)
        self._pose_correctives = library
        self._morph_driver = driver
        self._rig_panel.set_morph_library_count(len(library.keys))
        self._on_rig_pose_changed(self._rig_panel.current_pose_index)
        self._status.showMessage(f"Loaded {len(library.keys)} morph keys from {Path(path).name}")

    # ── Primitive sets (primitives + joint curves in one file) ──────────────

    def _primitive_set_source(self):
        """(rig, base, library or None) when the rig has primitives to save, else None."""
        panel = self._rig_panel
        rm = panel.rigged_mesh if panel.is_active else None
        base = panel.bone_local
        if rm is None or base is None:
            return None
        library = self._pose_correctives
        if library is not None and library.base is not base:
            library = None
        return rm, base, library

    def _on_save_primitive_set(self):
        """Save the rig's primitives with their joint curves (functions of the joint rotations)."""
        source = MainWindow._primitive_set_source(self)
        if source is None:
            self._status.showMessage(
                "No primitives to save: load a rigged model and fit it, or open a primitive set.")
            return
        if self._api_job_id is not None or self._rig_panel._pose_training_running:
            self._status.showMessage("Wait until the running fit has finished, then save the primitive set.")
            return
        rm, base, library = source
        start = getattr(self, "_primitive_set_path", None)
        if start is None:
            start = primitive_set_io.default_primitive_set_path(self._current_mesh_name or rm.mesh_name)
            try:
                start.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save primitive set", str(start), primitive_set_io.FILE_FILTER)
        if not path:
            return
        if not Path(path).suffix:
            path += ".json"
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            # Curves are the joint functions fitted to the morph keys (cached), or
            # the ones a previously opened set brought along.
            curves = MainWindow._joint_function_for(self, library) if library is not None else None
            out = primitive_set_io.save_primitive_set(
                path, rm, base, base_pose=library.base_pose if library is not None else None,
                curves=curves)
        except (OSError, ValueError, np.linalg.LinAlgError) as exc:
            self._status.showMessage(f"Primitive set could not be saved: {exc}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._primitive_set_path = out
        if curves is not None:
            detail = f"{base.num_ellipsoids} primitives + {len(curves.contexts)} curves"
        elif library is not None:
            detail = (f"{base.num_ellipsoids} primitives without curves "
                      "(curves need at least 5 fitted morph poses)")
        else:
            detail = f"{base.num_ellipsoids} primitives without curves (fit morph poses for curves)"
        self._status.showMessage(f"Saved primitive set: {detail} → {out}")

    def _on_open_primitive_set(self):
        """Open a saved primitive set onto the loaded rig (same skeleton required)."""
        panel = self._rig_panel
        rm = panel.rigged_mesh if panel.is_active else None
        if rm is None:
            self._status.showMessage(
                "Load the rigged model first; the primitive set is placed on its skeleton.")
            return
        if self._api_job_id is not None or panel._pose_training_running:
            self._status.showMessage("Wait until the running fit has finished, then open the primitive set.")
            return
        previous = getattr(self, "_primitive_set_path", None)
        start = (Path(previous).parent if previous is not None
                 else primitive_set_io.DEFAULT_PRIMITIVE_SET_DIR)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open primitive set", str(start if start.exists() else ""),
            primitive_set_io.OPEN_FILE_FILTER)
        if not path:
            return
        try:
            primitive_set = primitive_set_io.load_primitive_set(rm, path)
        except (OSError, ValueError, np.linalg.LinAlgError) as exc:
            self._status.showMessage(f"Primitive set could not be opened: {exc}")
            return
        MainWindow._apply_primitive_set(self, primitive_set, path)

    def _apply_primitive_set(self, primitive_set, path):
        """Replace the rig's primitives (and morph data) with an opened set."""
        panel = self._rig_panel
        self._morph_preview_timer.stop()
        panel.set_bone_local(primitive_set.base)
        self._morph_driver = None
        curves = primitive_set.curves
        name = Path(path).name
        if curves is not None:
            # A key-less library carries the base pose; the stored curves drive it.
            self._pose_correctives = primitive_set.library
            self._joint_function = (primitive_set.library, len(primitive_set.library.keys), curves)
            if hasattr(panel, "set_morph_model"):
                panel.set_morph_model("function")
            panel.set_function_summary(f"Joint functions: {curves.summary()} · from {name}")
        else:
            self._pose_correctives = None
            self._joint_function = None
            panel.set_function_summary("")
        self._primitive_set_path = Path(path)
        self._on_rig_pose_changed(panel.current_pose_index)
        message = (f"Opened {primitive_set.count} primitives"
                   + (f" + {len(curves.contexts)} curves" if curves is not None else " (no curves)")
                   + f" from {name}")
        if primitive_set.warnings:
            message += " · " + " ".join(primitive_set.warnings)
        self._status.showMessage(message)

    def _recompute_pose_sdf(self) -> None:
        """Debounced async SDF recompute for the current rig pose.

        Fires a short moment after the user stops changing poses.  Never blocks
        the GUI: if an SDF worker is still busy it just retries a little later,
        and the actual n³ work runs on the background ``SdfWorker``.
        """
        pending = self._pending_pose_mesh
        if pending is None or not self._rig_panel.is_active:
            return
        # Do not start an expensive mesh-SDF recompute while a fit/template run
        # is active or while the user is stopping it.  Pose changes can queue a
        # timer shortly before Stop is pressed; without this guard the timer
        # fires after the worker has stopped and looks like Stop triggered SDF.
        if ((self._opt_worker is not None and self._opt_worker.isRunning())
                or (self._pose_corrective_worker is not None
                    and self._pose_corrective_worker.isRunning())
                or self._region_fit_active
                or self._batched_worker is not None
                or self._bonesep_ctl is not None):
            self._pending_pose_mesh = None
            return
        # Don't swap the mesh out from under a running worker — retry shortly.
        if self._sdf_worker is not None and self._sdf_worker.isRunning():
            self._pose_sdf_timer.start()
            return
        deformed, faces = pending
        self._pending_pose_mesh = None
        self._set_rig_sdf_mesh(deformed, faces, self._rig_panel.current_pose)
        self._on_compute_all()

    def _cancel_pending_pose_sdf(self) -> None:
        """Drop delayed rig-pose SDF recomputes queued by pose scrubbing."""
        self._pending_pose_mesh = None
        self._pose_sdf_timer.stop()

    # ── Mesh settings: SDF blowup ───────────────────────────
    def _set_base_mesh(self, verts: np.ndarray, faces: np.ndarray) -> None:
        """Remember the loaded mesh + a fixed rotation pivot; reset controls."""
        self._ellipsoids = None
        self._fitted_primitive_type = "ellipsoid"
        self._fitted_shape_exponents = None
        self._native_sdf_context = None
        self._fitted_primitive_context = None
        MainWindow._sync_morph_curves(self)
        self._viewer.clear_ellipsoids()
        # Drop any exploded region preview from the previous mesh (reset() below
        # unchecks the toggle silently, so clear the cached geometry here).
        self._clear_region_preview_state()
        self._viewer.set_pose_fit_reference(None)
        self._base_verts = np.ascontiguousarray(verts, dtype=np.float32)
        self._base_faces = np.ascontiguousarray(faces)
        # Keep the old raw preview visible until the new SDF arrives, but release
        # its potentially very large adaptive carrier before computing the next.
        self._mesh_sdf_panel.set_blowup_thickness(None, update=False)
        self._viewer.set_blowup_thickness(None, update=False)
        self._last_mesh_result = None
        # Fixed pivot (bind-pose bbox centre) so the rotation is stable across
        # poses and the skeleton.
        self._mesh_rot_center = 0.5 * (self._base_verts.min(axis=0)
                                       + self._base_verts.max(axis=0))
        self._mesh_rotation = (0.0, 0.0, 0.0)
        self._fitted_primitive_rotation = (0.0, 0.0, 0.0)
        startup_blowup = getattr(
            self, "_startup_blowup_fraction", None)
        self._mesh_settings.reset()
        if startup_blowup is not None:
            self._mesh_settings.set_blowup_fraction(startup_blowup)
            self._startup_blowup_fraction = None
        self._on_sdf_blowup_changed(
            self._mesh_settings.blowup_fraction())

    def _set_api_batch_mesh(self, verts: np.ndarray, faces: np.ndarray) -> None:
        """Swap the numerical mesh for a pose fit without rebuilding GUI state.

        Synthetic pose requests always carry the same topology and their own
        complete rig/ellipsoid snapshots.  Reinitialising panels, clearing
        previews, and rebuilding the rig UI for every queued pose only creates a
        CPU bubble between two GPU jobs; none of that state participates in the
        fixed-population fit.
        """
        self._cancel_pending_pose_sdf()
        self._base_verts = np.ascontiguousarray(verts, dtype=np.float32)
        self._base_faces = np.ascontiguousarray(faces)
        self._last_mesh_result = None
        self._mesh_rot_center = 0.5 * (
            self._base_verts.min(axis=0) + self._base_verts.max(axis=0))
        self._mesh_rotation = (0.0, 0.0, 0.0)

    def _on_sdf_blowup_changed(self, thickness_fraction: float) -> None:
        """Keep both previews on the same local-thickness-relative request."""
        requested = float(thickness_fraction)
        if requested != 0.0 and self._last_mesh_result is not None:
            grid_capacity = float(getattr(
                self._last_mesh_result,
                "_sdf_blowup_capacity_fraction",
                0.0,
            ))
            if abs(requested) > grid_capacity + 1.0e-7:
                # One recompute reserves the full slider range, avoiding a
                # second expensive SDF pass while the user keeps dragging.
                self._pending_blowup_capacity_fraction = max(
                    self._pending_blowup_capacity_fraction,
                    MAX_UI_THICKNESS_FRACTION,
                )
                self._viewer.set_sdf_blowup(requested)
                self._mesh_sdf_panel.set_sdf_blowup(requested)
                self._status.showMessage(
                    "Expanding the SDF grid for thickness-relative blowup …")
                if not (self._sdf_worker is not None
                        and self._sdf_worker.isRunning()):
                    QtCore.QTimer.singleShot(
                        0,
                        lambda: MainWindow._restart_sdf_if_current(self, None),
                    )
                return
            try:
                carrier = self._ensure_blowup_thickness(
                    thickness_fraction=requested,
                    refresh_views=False)
                if carrier is None:
                    raise RuntimeError(
                        "the current SDF has no local-thickness field")
            except Exception as exc:
                # Never leave the label/slider ahead of the actual previews.
                self._mesh_settings.set_blowup_fraction(0.0)
                self._viewer.set_sdf_blowup(0.0)
                self._mesh_sdf_panel.set_sdf_blowup(0.0)
                self._status.showMessage(
                    f"SDF blowup unavailable: {exc}")
                return
        elif requested == 0.0:
            self._pending_blowup_capacity_fraction = 0.0
        self._viewer.set_sdf_blowup(requested)
        self._mesh_sdf_panel.set_sdf_blowup(requested)

    def _ensure_blowup_thickness(
        self,
        mesh_result: SdfResult | None = None,
        *,
        thickness_fraction: float | None = None,
        update_views: bool = True,
        refresh_views: bool = True,
    ) -> np.ndarray | None:
        """Build the large exterior carrier only when adaptive blowup is used."""
        result = mesh_result or self._last_mesh_result
        if result is None:
            return None
        fraction = (
            self._mesh_settings.blowup_fraction()
            if thickness_fraction is None
            else float(thickness_fraction)
        )
        raw_thickness = getattr(result, "thickness", None)
        if raw_thickness is None:
            return None
        grid_capacity = float(getattr(
            result, "_sdf_blowup_capacity_fraction", 0.0))
        support_fraction = max(abs(fraction), grid_capacity)
        cached = getattr(result, "blowup_thickness", None)
        cached_capacity = getattr(
            result, "blowup_thickness_capacity_fraction", None)
        try:
            cached_capacity = float(cached_capacity)
        except (TypeError, ValueError):
            cached_capacity = -1.0
        cache_covers_request = (
            cached is not None
            and np.isfinite(cached_capacity)
            and cached_capacity >= 0.0
            and cached_capacity + 1.0e-7 >= support_fraction
        )
        # This fast path is important for a 512^3 field: dragging the slider
        # must not re-scan all 134 million thickness values on every tick.
        if cache_covers_request:
            required_extent_vox = float(getattr(
                result, "blowup_thickness_extent_vox", 0.0))
        else:
            required_extent_vox = (
                relative_blowup_extent_voxels(
                    support_fraction, raw_thickness, float(result.dx))
                + BLOWUP_CARRIER_MARGIN_VOXELS
            )
        cached_extent_vox = float(getattr(
            result, "blowup_thickness_extent_vox", 0.0))
        if (not cache_covers_request
                and (cached is None
                     or cached_extent_vox + 1.0e-6 < required_extent_vox)):
            self._status.showMessage(
                "Preparing local-thickness SDF blowup field …")
            cached = build_surface_carried_thickness(
                result.grid,
                raw_thickness,
                float(result.dx),
                max_exterior_vox=required_extent_vox,
                thickness_stride_vox=float(getattr(
                    result, "thickness_stride_vox", 1.0)),
                device=self._device,
            )
            result.blowup_thickness = cached
            result.blowup_thickness_extent_vox = required_extent_vox
        if not cache_covers_request:
            # Also upgrades legacy/in-memory results whose existing carrier was
            # already wide enough but did not yet have explicit capacity data.
            result.blowup_thickness_capacity_fraction = support_fraction
        if update_views and result is self._last_mesh_result:
            # During chunked GUI finalization ``_last_mesh_result`` is stored a
            # moment before the two views receive the new volume.  Only attach
            # the carrier to a view that already owns this exact grid; the
            # pending finalization step will otherwise attach it shortly.
            if getattr(
                    self._mesh_sdf_panel, "_sdf_grid", None) is result.grid:
                self._mesh_sdf_panel.set_blowup_thickness(
                    cached, update=refresh_views)
            if getattr(self._viewer, "_sdf_grid", None) is result.grid:
                self._viewer.set_blowup_thickness(
                    cached, update=refresh_views)
        return cached

    def _apply_rotation(self, points: np.ndarray) -> np.ndarray:
        """Apply the current global mesh rotation about the fixed pivot."""
        rx, ry, rz = self._mesh_rotation
        if rx == 0.0 and ry == 0.0 and rz == 0.0:
            return np.asarray(points, dtype=np.float32)
        return rotate_mesh(points, rx, ry, rz, center=self._mesh_rot_center)

    # ── Rig-mode: one-click auto pipeline ───────────────────────────

    def _on_auto_pipeline_clicked(self):
        """One-click: train pose-corrective layers from the current base fit."""
        if not self._rig_panel.is_active:
            return
        if self._api_job_id is not None:
            self._status.showMessage("Finish or stop the active Unity API job before starting a native pose fit.")
            return
        rm = self._rig_panel.rigged_mesh
        if rm is None:
            self._status.showMessage("No rigged mesh loaded.")
            return

        self.stop_optimization()
        self._stop_pose_corrective_fit()
        if self._rig_panel.bone_local is None and self._ellipsoids is None:
            if self._last_mesh_result is None:
                self._status.showMessage(
                    "Compute the base-pose SDF first, then train pose correctives.")
                return
            self._pending_pose_corrective_after_base_fit = True
            self._rig_panel.set_auto_pipeline_running(True)
            self._status.showMessage(
                "Pose correctives: fitting the base pose first...")
            self._start_base_pose_optimization()
            return
        if not self._ensure_pose_corrective_base():
            return
        MainWindow._start_morph_stage(self)

    def _start_morph_stage(self) -> None:
        """Step 2 of the native workflow: direct joint functions or per-pose morph keys."""
        if (self._api_job_id is None
                and getattr(self._rig_panel, "morph_method", "keys") == "direct"):
            MainWindow._start_direct_function_fit(self)
        else:
            self._on_pose_corrective_fit_clicked(force_full_window=True)

    def _start_base_pose_optimization(self) -> None:
        num, max_count = MainWindow._plan_detail_zones(self)
        self.start_optimization(
            num_ellipsoids=num,
            max_ellipsoids=max_count,
            bone_aware=(MainWindow._is_rig_ui(self)
                        and self._chk_bone_aware.isChecked()
                        and self._bone_centers is not None),
            bone_centers=self._bone_centers,
            bone_expected_counts=self._bone_expected_counts,
            **self._gather_fit_kwargs(),
        )

    def _ensure_pose_corrective_base(self) -> bool:
        """Ensure a base BoneLocalEllipsoids set exists for corrective fitting."""
        if not self._rig_panel.is_active:
            return False
        rm = self._rig_panel.rigged_mesh
        mapper = self._rig_panel.mapper
        if rm is None or mapper is None:
            self._status.showMessage("Pose correctives need a loaded rig.")
            return False
        if self._rig_panel.bone_local is not None:
            return True

        if self._ellipsoids is not None:
            self._status.showMessage("Pose correctives: assigning current base fit to bones...")
            QtWidgets.QApplication.processEvents()
            base_pose = MainWindow._native_base_assignment_pose(self, rm)
            assignment_vertices = MainWindow._assignment_mesh(rm, base_pose)
            if self._api_job_id is not None and self._api_base_pose is not None:
                base_pose = self._api_base_pose
                if (self._base_verts is not None
                        and len(self._base_verts) == len(rm.vertices)):
                    assignment_vertices = np.asarray(self._base_verts, dtype=np.float32)
            try:
                primitive_type, shape_exponents = (
                    self._current_fitted_primitive_state(
                        self._ellipsoids.count))
            except ValueError as exc:
                self._status.showMessage(f"Pose correctives unavailable: {exc}")
                return False
            rig_centers, rig_rotations = MainWindow._fitted_parameters_in_rig_space(self)
            bone_local = mapper.assign_to_bones(
                world_centers=rig_centers,
                world_radii=self._ellipsoids.radii,
                world_rotations=rig_rotations,
                mesh_vertices=assignment_vertices,
                skin_joints=rm.skin_joints,
                skin_weights=rm.skin_weights,
                pose=base_pose,
                primitive_type=primitive_type,
                shape_exponents=shape_exponents,
            )
        else:
            self._status.showMessage(
                "Fit the base pose first, then train pose correctives."
            )
            return False

        self._rig_panel.set_bone_local(bone_local)
        self._pose_correctives = None
        MainWindow._sync_morph_curves(self)
        return True

    # ── Rig-mode: pose-corrective training ───────────────────────────

    def _on_pose_corrective_fit_clicked(self, force_full_window: bool = False):
        """Train one relative corrective layer per active pose."""
        if not self._rig_panel.is_active:
            return
        if not self._rig_panel.shape_fitting_enabled:
            self._status.showMessage(
                "Shape Fitting is off — using bone-driven base ellipsoids only.")
            return
        rm = self._rig_panel.rigged_mesh
        bl = self._rig_panel.bone_local
        mapper = self._rig_panel.mapper
        if rm is None or bl is None or mapper is None:
            self._status.showMessage("Fit a base pose and assign ellipsoids to bones first.")
            return

        api_corrective_start = (
            self._api_job_id is not None
            and self._api_stage == "correctives"
        )
        self._morph_preview_timer.stop()
        self._morph_driver = None
        if not api_corrective_start:
            self.stop_optimization()
        else:
            self._cancel_pending_pose_sdf()
        self._stop_pose_corrective_fit()
        self._suppress_pose_sdf_recompute = True
        try:
            self._rig_panel.reset_pose_to_start(emit=True)
        finally:
            self._suppress_pose_sdf_recompute = False
            self._cancel_pending_pose_sdf()

        grid_n = self._mesh_sdf_panel.requested_n
        requested_margin = self._slider_margin.value() / 100.0
        blowup_fraction = self._mesh_settings.blowup_fraction()
        margin = required_relative_sdf_margin(
            requested_margin, blowup_fraction, int(grid_n))
        training_poses = [self._rig_panel.pose_at_frame(float(i))
                          for i in range(len(self._rig_panel.active_poses))]
        source_label = self._rig_panel.current_source_label
        if not training_poses:
            self._status.showMessage("No poses selected for corrective training.")
            return
        target_vertices = (getattr(rm, "_unity_pose_vertices", None)
                           if self._rig_panel.current_source == self._rig_panel.NATIVE
                           else None)
        if target_vertices is not None:
            target_vertices = list(target_vertices)
            if len(target_vertices) != len(training_poses):
                self._status.showMessage(
                    "Unity pose target count does not match pose count.")
                if self._api_job_id is not None and self._api_stage == "correctives":
                    self._api_fail(
                        self._api_job_id,
                        "Unity pose target count does not match pose count")
                return
            source_label = f"Unity sampled frames ({len(training_poses)} frames)"

        fit_kwargs = self._pose_corrective_fit_kwargs()
        morph_settings = self._rig_panel.morph_settings()
        self._pose_corrective_cancel_requested = False
        self._pose_corrective_cancel_message = None
        self._pose_corrective_last_error = None
        self._pose_corrective_worker = PoseCorrectiveWorker(
            rigged_mesh=rm,
            mapper=mapper,
            base=bl,
            poses=training_poses,
            grid_n=grid_n,
            margin=margin,
            fit_kwargs=fit_kwargs,
            base_pose=(
                self._api_base_pose
                if self._api_job_id is not None and self._api_base_pose is not None
                else Pose.t_pose()
            ),
            # Seeds compare against the pose the native base was fitted in.
            base_fit_pose=(None if self._api_job_id is not None
                           else self._native_base_assignment_pose(rm)),
            reuse_base_pose=(
                self._api_job_id is None
                and self._rig_panel.current_source == self._rig_panel.SYSTEMATIC
                and not self._native_base_assignment_pose(rm).bone_locals),
            target_vertices=target_vertices,
            sdf_blowup_fraction=self._mesh_settings.blowup_fraction(),
            thickness_max_resolution=int(
                self._settings.get("thickness_max_resolution", 128)),
            context_depth=morph_settings.context_depth,
            context_falloff=morph_settings.context_falloff,
            device=self._device,
            # Detail zones of the base fit (fingers, toes) are refitted per
            # pose on their own grid; ignored when the base changed since.
            detail_zones=(getattr(self, "_detail_zone_record", None)
                          if self._api_job_id is None
                          and bool(self._settings.get("detail_zone_morph_poses", True))
                          else None),
            seam_stitch_steps=detail_zone_stage.seam_settings(self._settings)["morph_stitch_steps"],
            reuse_unchanged_zones=bool(self._settings.get("detail_zone_reuse_unchanged", True)),
            neutral_reference=bool(self._settings.get("pose_fit_neutral_reference", True)),
            parent=self,
        )

        self._pose_corrective_worker.pose_started.connect(
            self._on_corrective_pose_started)
        self._pose_corrective_worker.pose_target_visual.connect(
            self._on_corrective_target_visual)
        self._pose_corrective_worker.pose_sdf_progress.connect(
            self._on_corrective_sdf_progress)
        self._pose_corrective_worker.pose_fit_progress.connect(
            self._on_pose_corrective_step_visual)
        self._pose_corrective_worker.pose_finished.connect(
            self._on_corrective_pose_finished)
        self._pose_corrective_worker.failed.connect(
            self._on_pose_corrective_worker_failed)
        self._pose_corrective_worker.finished.connect(
            self._on_pose_corrective_worker_finished)

        self._opt_total_steps = max(1, int(fit_kwargs["num_steps"]))
        # Own run: per-pose steps restart at 0, so writing them into the last
        # fit's curve drew lines back to the start.
        self._pose_corrective_run = self._run_tracker.begin_run(
            mesh_name=self._current_mesh_name,
            method="pose-corrective",
            num_ellipsoids=len(bl.local_centers),
            grid_n=int(grid_n),
        )
        self._pending_pose_visual = None
        self._viewer.clear_ellipsoid_metrics()
        self._pose_visual_timer.start()
        self._pose_corrective_worker.start()
        self._btn_fit.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._progress_begin("Pose correctives …")
        self._rig_panel.set_auto_pipeline_running(True)
        self._morph_preview_timer.stop()
        self._status.showMessage(
            f"Pose correctives: training {len(training_poses)} pose key(s) "
            f"from {source_label}…")

    def _stop_pose_corrective_fit(self):
        self._pose_visual_timer.stop()
        self._pending_pose_visual = None
        worker = self._pose_corrective_worker
        # Retire before joining: any already queued callbacks must not update
        # a subsequent model or training run.
        self._pose_corrective_worker = None
        if worker is not None and worker.isRunning():
            self._pose_corrective_cancel_requested = True
            worker.request_stop(
                "MainWindow._stop_pose_corrective_fit")
            worker.wait()
        if worker is not None:
            self._rig_panel.set_auto_pipeline_running(False)
            self._rig_panel.set_fit_live_text("")
            MainWindow._finish_pose_corrective_run(self)

    def _finish_pose_corrective_run(self):
        run = getattr(self, "_pose_corrective_run", None)
        self._pose_corrective_run = None
        if run is not None:
            self._run_tracker.finish_run(run)

    def _pose_corrective_event_is_current(self):
        sender = getattr(self, "sender", lambda: None)()
        return not isinstance(sender, PoseCorrectiveWorker) or sender is self._pose_corrective_worker

    # ── Rig-mode: direct joint-function fit (morph method "direct") ──────
    #
    # The worker occupies the ``_pose_corrective_worker`` slot, so Stop, model
    # changes and every "is a fit running" guard treat it like the key fit.

    def _direct_fit_settings(self) -> DirectFitSettings:
        """Panel values plus the persisted pose-refit locks and radius trust.

        Centres have their own switch (``direct_fit_position``): the pose-refit
        position lock exists because free centres made independent per-pose
        key fits noisy, which does not apply to the shared direct-fit function.
        """
        flags = MainWindow._api_pose_fit_transform_flags(self._settings, None)
        values = self._rig_panel.direct_fit_values()
        return DirectFitSettings(
            poses=values["poses"], steps=values["steps"], coverage=values["coverage"],
            hidden=values.get("hidden", 0), auto_stop=values.get("auto_stop", True),
            split=values.get("split", 0),
            base_method=values.get("base_method", "bind"),
            ignore_buried=bool(self._settings.get("direct_fit_ignore_buried", True)),
            fast=bool(self._settings.get("direct_fit_fast", True)),
            optimize_centers=bool(self._settings.get("direct_fit_position", True)),
            optimize_radii=flags["optimize_radii"],
            optimize_rotations=flags["optimize_rotations"],
            optimize_exponents=flags["optimize_shape_exponents"],
            radii_trust=float(self._settings.get("parameter_radii_trust_factor", 6.0)),
            motion=float(self._settings.get("direct_fit_motion", 3.0)) * 1e-4,
            mirror_weight=float(self._settings.get("direct_fit_mirror", 1.0)),
            exponent_trust=float(self._settings.get("direct_fit_exponent_trust", 1.25)),
            tip_weight=float(self._settings.get("direct_fit_tip_weight", 1.0)))

    def _start_direct_function_fit(self) -> None:
        """Fit the base's joint functions directly on random poses (no morph keys)."""
        panel = self._rig_panel
        if not panel.is_active:
            return
        if not getattr(panel, "shape_fitting_enabled", True):
            self._status.showMessage(
                "Shape Fitting is off — using bone-driven base primitives only.")
            return
        rm, base = panel.rigged_mesh, panel.bone_local
        if rm is None or base is None:
            self._status.showMessage("Fit a base pose and assign the primitives to bones first.")
            return
        try:
            settings = MainWindow._direct_fit_settings(self)
        except (ValueError, TypeError) as exc:
            self._status.showMessage(f"Joint functions unavailable: {exc}")
            return
        self._morph_preview_timer.stop()
        self.stop_optimization()
        self._stop_pose_corrective_fit()
        # A base that a motion split made is refitted from its unsplit source, so
        # repeated fits do not keep adding primitives.
        source = getattr(base, "motion_split_source", None) or base
        library = self._pose_correctives
        if library is not None and library.base is not source:
            library = None
        worker = DirectFunctionWorker(
            rigged_mesh=rm, base=source,
            base_pose=library.base_pose if library is not None else Pose.t_pose(),
            settings=settings, library=library, device=self._device, parent=self)
        worker.started_from = base
        worker.progress.connect(self._on_direct_fit_progress)
        worker.metrics.connect(self._on_direct_fit_metrics)
        worker.failed.connect(self._on_direct_fit_failed)
        worker.finished.connect(self._on_direct_fit_finished)
        self._pose_corrective_worker = worker
        self._pose_corrective_cancel_requested = False
        self._pose_corrective_cancel_message = None
        self._pose_corrective_last_error = None
        # Shares the key fit's run slot, so Stop finishes it the same way.
        self._pose_corrective_run = self._run_tracker.begin_run(
            mesh_name=self._current_mesh_name, method="joint functions (direct)",
            num_ellipsoids=int(base.num_ellipsoids), grid_n=0,
            label="joint functions · surface error % of height")
        self._btn_fit.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._progress_begin("Joint functions …")
        panel.set_auto_pipeline_running(True)
        panel.set_progress(0, DirectFunctionWorker.TOTAL)
        panel.set_fit_live_text("Sampling the skinned mesh in the training and validation poses…")
        worker.start()
        self._status.showMessage(
            f"Joint functions: direct fit on {settings.poses} random poses "
            f"({settings.steps:,} steps)…")

    def _direct_fit_event_is_current(self) -> bool:
        sender = getattr(self, "sender", lambda: None)()
        return sender is None or sender is self._pose_corrective_worker

    def _on_direct_fit_progress(self, done: int, total: int, message: str) -> None:
        if not MainWindow._direct_fit_event_is_current(self):
            return
        self._rig_panel.set_progress(min(int(done), int(total) - 1), int(total))
        self._progress_set(100.0 * done / max(1, total), message)
        self._status.showMessage(message)

    def _on_direct_fit_metrics(self, report) -> None:
        """Live errors of the direct fit: Analysis curves, rig-panel readout and status line.

        Curves are the surface error in % of the body height: training poses
        (solid, mean since the last report), validation poses (dashed) and the
        error without morph (dotted reference).
        """
        if not MainWindow._direct_fit_event_is_current(self):
            return
        tracker = self._run_tracker
        if report.validated:
            if report.step == 0:
                tracker.set_reference(report.percent(report.start.mean), "no morph")
            tracker.record_validation(report.step, report.percent(report.latest.mean))
        if report.train_surface is not None and np.isfinite(report.train_surface):
            tracker.record_step(report.step, report.percent(report.train_surface))
        self._rig_panel.set_fit_live_text(report.live_text())
        self._status.showMessage(report.text())

    def _on_direct_fit_failed(self, message: str) -> None:
        if not MainWindow._direct_fit_event_is_current(self):
            return
        self._pose_corrective_last_error = str(message or "unknown error")

    def _on_direct_fit_finished(self) -> None:
        """Install the fitted joint functions, show them and save the primitive set."""
        if not MainWindow._direct_fit_event_is_current(self):
            return
        worker = self._pose_corrective_worker
        self._pose_corrective_worker = None
        panel = self._rig_panel
        canceled = self._pose_corrective_cancel_requested
        self._pose_corrective_cancel_requested = False
        error, self._pose_corrective_last_error = self._pose_corrective_last_error, None
        message, self._pose_corrective_cancel_message = self._pose_corrective_cancel_message, None
        panel.set_auto_pipeline_running(False)
        panel.set_fit_live_text("")
        MainWindow._finish_pose_corrective_run(self)
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)
        self._progress_end()
        panel.set_progress(100, 100)
        model = getattr(worker, "result", None)
        if canceled or error or model is None:
            MainWindow._restore_rig_preview(self)
            self._status.showMessage(f"Joint-function fit failed: {error}" if error
                                     else message or "Joint-function fit stopped.")
            return
        library = worker.library
        if panel.bone_local is not getattr(worker, "started_from", library.base):
            self._status.showMessage("The base changed during the joint-function fit; result discarded.")
            return
        if library.base is not panel.bone_local:
            # Motion split (or a rerun from the unsplit source): the fit made a new base.
            panel.set_bone_local(library.base)
        # Keys of the same base stay for comparison (Show: Morph keys, Pose Error);
        # the cached joint functions are the direct fit, not a regression on them.
        self._pose_correctives = library
        self._joint_function = (library, len(library.keys), model)
        self._morph_driver = None
        panel.set_morph_library_count(len(library.keys))
        panel.set_morph_model("function")
        summary = worker.summary()
        panel.set_function_summary(f"Joint functions: {summary}")
        path = MainWindow._autosave_direct_fit(self, library, model)
        panel.set_function_fit_info(
            f"Joint functions fitted directly ({worker.pose_count} poses)"
            + (f" · {len(library.keys)} morph keys kept for comparison" if library.keys else ""), path)
        MainWindow._sync_morph_curves(self)
        MainWindow._restore_rig_preview(self)
        self._status.showMessage(
            f"Joint functions fitted: {summary}"
            + (f" · saved to {path}" if path is not None else ""))

    def _autosave_direct_fit(self, library, model):
        """Save base + joint functions as ``<mesh>_joint_functions.json`` (not the user's own set)."""
        rm = self._rig_panel.rigged_mesh
        default = primitive_set_io.default_primitive_set_path(self._current_mesh_name or rm.mesh_name)
        path = default.with_name(default.name.replace("_primitive_set.json", "_joint_functions.json"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            out = primitive_set_io.save_primitive_set(
                path, rm, library.base, base_pose=library.base_pose, curves=model)
        except (OSError, ValueError, np.linalg.LinAlgError) as exc:
            self._status.showMessage(f"Joint functions fitted, but could not be saved: {exc}")
            return None
        self._primitive_set_path = out
        return out

    def _pose_corrective_fit_kwargs(self) -> dict:
        """Optimizer settings for fixed-ID per-pose corrective fits."""
        fk = self._gather_fit_kwargs()
        base = self._rig_panel.bone_local
        primitive_type = self._api_canonical_primitive_type(
            getattr(base, "primitive_type", "ellipsoid"))
        advanced = self._optimizer_settings(dict(self._settings))
        advanced.update(fk)
        for key in (
            "superfit", "superfit_every", "densify_start_frac",
            "densify_until_frac", "local_fit", "local_fit_every",
            "local_fit_start_frac", "local_fit_end_frac",
            "symmetry", "spawn_enabled", "split_enabled", "prune_enabled",
            "merge_enabled",
        ):
            advanced.pop(key, None)
        # GUI morph-pose fits have their own step budget; API jobs keep the
        # per-request budget from ``_gather_fit_kwargs``.
        num_steps = (int(fk["num_steps"]) if self._api_job_id is not None
                     else int(self._rig_panel.morph_steps))
        advanced.update({
            "method": "adam",
            "num_steps": num_steps,
            "report_every": int(self._report_every),
            "lr_init": float(self._spin_lr_init.value()),
            "lr_final": float(self._spin_lr_final.value()),
            "maintenance_every": 0,
            "superfit": False,
            "local_fit": False,
            "soft_union": bool(fk.get("soft_union", False)),
            "primitive_shape": primitive_type,
        })
        advanced.update(MainWindow._api_pose_fit_transform_flags(
            self._settings,
            self._api_options if self._api_job_id is not None else None))
        return self._optimizer_settings(advanced)

    def _on_corrective_pose_started(self, index: int, total: int, pose_name: str):
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        self._rig_panel.set_progress(index, max(1, total))
        # Each pose is a fresh fit; don't connect its curve to the previous one.
        self._run_tracker.begin_segment()
        self._status.showMessage(
            f"Pose corrective {index + 1}/{total}: preparing {pose_name}…")

    def _on_corrective_target_visual(
        self,
        index: int,
        pose_name: str,
        vertices: np.ndarray,
        faces: np.ndarray,
        centers: np.ndarray,
        radii: np.ndarray,
        rotations: np.ndarray,
        shape_exponents: np.ndarray,
        pose,
    ):
        """Show the exact mesh/ellipsoid state this corrective is about to fit."""
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        # A queued target for the next pose supersedes any pending old frame.
        self._pending_pose_visual = None
        sync_pose = getattr(self._rig_panel, "show_training_pose", None)
        if sync_pose is not None:
            sync_pose(index, pose_name)
        self._viewer.set_pose_fit_reference(
            self._rig_panel.bone_local.local_radii)
        self._viewer.show_mesh(self._apply_rotation(vertices), faces)
        rm = self._rig_panel.rigged_mesh
        if rm is not None:
            self._show_skeleton_for_pose(rm, pose)
        primitive_type = getattr(
            self._rig_panel.bone_local, "primitive_type", "ellipsoid")
        render_shape = self._shapes_by_id.get(primitive_type, self._shape)
        preview_centers, preview_rotations = MainWindow._pose_preview_parameters(self, centers, rotations)
        render_shape.render(
            self._viewer, preview_centers, radii, preview_rotations, shape_exponents)
        total = max(1, len(self._rig_panel.active_poses))
        if (self._api_job_id is not None
                and self._api_stage == "correctives"
                and self._api_server is not None):
            try:
                preview = self._api_build_world_preview_payload(
                    centers, radii, rotations, shape_exponents,
                    primitive_type=primitive_type)
                self._api_server.registry.update(
                    self._api_job_id,
                    state="running",
                    preview=preview,
                    step=int(index) * max(1, self._opt_total_steps),
                    total=total * max(1, self._opt_total_steps),
                    count=int(len(centers)),
                    error=None,
                )
            except Exception as e:
                print(f"[API] corrective target preview skipped: {e}")
        self._status.showMessage(
            f"Pose corrective {index + 1}/{total}: target {pose_name}")

    def _on_corrective_sdf_progress(self, index: int, frac: float, label: str):
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        total = max(1, len(self._rig_panel.active_poses))
        pose_base = float(index) / float(total)
        pct = (pose_base + 0.35 * float(np.clip(frac, 0.0, 1.0)) / total) * 100.0
        self._progress_set(pct, f"Correctives · SDF {index + 1}/{total}")
        self._status.showMessage(f"Pose corrective SDF: {label}")

    def _on_pose_corrective_step_visual(
        self, pose_index: int, step: int, loss: float,
        centers: np.ndarray, radii: np.ndarray, rotations: np.ndarray,
        shape_exponents: np.ndarray,
    ):
        # Bound rendering cost even when small poses emit many frames per second.
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        self._pending_pose_visual = (
            pose_index, step, loss, centers, radii, rotations, shape_exponents)

    def _flush_pose_corrective_visual(self, force: bool = False):
        pending = self._pending_pose_visual
        if pending is None:
            return
        self._pending_pose_visual = None
        pose_index, step, loss, centers, radii, rotations, shape_exponents = pending
        primitive_type = getattr(
            self._rig_panel.bone_local, "primitive_type", "ellipsoid")
        render_shape = self._shapes_by_id.get(primitive_type, self._shape)
        if force or self._settings.get("pose_fit_live_preview", True):
            preview_centers, preview_rotations = MainWindow._pose_preview_parameters(self, centers, rotations)
            render_shape.render(
                self._viewer, preview_centers, radii, preview_rotations, shape_exponents)
        total = getattr(self, "_opt_total_steps", 0)
        pose_total = max(1, len(self._rig_panel.active_poses))
        pose_index = max(0, min(pose_total - 1, int(pose_index)))
        opt_step = int(step)
        opt_loss = float(loss)
        if (self._api_job_id is not None
                and self._api_stage == "correctives"
                and self._api_server is not None):
            total_steps = max(1, int(getattr(self, "_opt_total_steps", 0)))
            api_step = pose_index * total_steps + opt_step
            fields = {
                "step": int(api_step),
                "total": int(pose_total * total_steps),
                "loss": opt_loss,
                "count": int(len(centers)),
            }
            if self._api_live_preview_due(api_step):
                try:
                    fields["preview"] = self._api_build_world_preview_payload(
                        centers, radii, rotations, shape_exponents,
                        primitive_type=primitive_type)
                except Exception as e:
                    print(f"[API] corrective live preview skipped: {e}")
            self._api_server.registry.update(self._api_job_id, **fields)
        if total > 0:
            pct = (
                (float(pose_index) + 0.35 + 0.65 * min(1.0, (opt_step + 1) / max(1, total)))
                / float(pose_total)
                * 100.0
            )
            self._progress_set(pct, f"Correctives · step {opt_step}/{total}")
        self._status.showMessage(
            f"Pose corrective — step {opt_step}/{total}  loss={opt_loss:.6f}"
        )
        # Poses share one run; offset each pose so the step axis keeps advancing.
        self._run_tracker.record_step(
            pose_index * max(1, total) + opt_step, opt_loss)

    def _on_corrective_pose_finished(self, index: int, pose_name: str, loss: float):
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        self._flush_pose_corrective_visual(force=True)
        total = max(1, len(self._rig_panel.active_poses))
        self._rig_panel.set_progress(index + 1, total)
        self._status.showMessage(
            f"Pose corrective {index + 1}/{total} done: {pose_name} loss={loss:.6f}")

    def _on_pose_corrective_worker_failed(self, msg: str) -> None:
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        self._pose_corrective_last_error = str(msg or "unknown error")
        self._status.showMessage(
            f"Pose correctives failed: {self._pose_corrective_last_error}")

    def _restore_rig_preview(self):
        """Restore the selected pose without scheduling another SDF job."""
        previous = getattr(self, "_suppress_pose_sdf_recompute", False)
        self._suppress_pose_sdf_recompute = True
        try:
            self._on_rig_pose_changed(self._rig_panel.current_pose_index)
        finally:
            self._suppress_pose_sdf_recompute = previous

    def _on_pose_corrective_worker_finished(self):
        if not MainWindow._pose_corrective_event_is_current(self):
            return
        self._pose_visual_timer.stop()
        self._flush_pose_corrective_visual(force=True)
        MainWindow._finish_pose_corrective_run(self)
        canceled = (
            self._pose_corrective_cancel_requested
            or self._api_stage == "canceled"
        )
        self._pose_corrective_cancel_requested = False
        self._rig_panel.set_auto_pipeline_running(False)
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)
        self._progress_end()
        self._rig_panel.set_progress(100, 100)

        if canceled:
            self._pose_corrective_worker = None
            self._pose_corrective_last_error = None
            MainWindow._restore_rig_preview(self)
            msg = (
                self._pose_corrective_cancel_message
                or "Pose corrective training stopped."
            )
            self._pose_corrective_cancel_message = None
            self._status.showMessage(msg)
            return

        worker_error = self._pose_corrective_last_error
        self._pose_corrective_last_error = None
        if worker_error:
            self._pose_corrective_worker = None
            MainWindow._restore_rig_preview(self)
            msg = f"Pose correctives failed: {worker_error}"
            self._status.showMessage(msg)
            if (self._api_job_id is not None
                    and self._api_stage == "correctives"):
                self._api_fail(self._api_job_id, msg)
            return

        if self._pose_corrective_worker is not None:
            self._pose_correctives = self._pose_corrective_worker.result

        n_keys = len(self._pose_correctives.keys) if self._pose_correctives else 0
        self._morph_driver = None
        self._rig_panel.set_morph_library_count(n_keys)
        self._pose_corrective_worker = None
        self._status.showMessage(
            f"Pose corrective training finished — {n_keys} pose key(s).")
        if self._api_job_id is None and n_keys:
            MainWindow._autosave_morph_fit(self)

        if (self._api_job_id is not None
                and self._api_stage == "correctives"
                and self._api_server is not None):
            job_id = self._api_job_id
            try:
                if self._pose_correctives is None or not self._pose_correctives.keys:
                    raise RuntimeError(
                        "pose corrective training produced 0 keys "
                        f"(source='{self._rig_panel.current_source_label}', "
                        f"frames={len(self._rig_panel.active_poses)})")
                result = dict(self._api_pending_base_result or {})
                result["pose_correctives"] = self._api_pose_correctives_payload()
                result["corrective_count"] = n_keys
                self._api_server.registry.update(
                    job_id,
                    state="done",
                    result=result,
                    preview=result,
                    count=int(result.get("count", 0)),
                    error=None,
                )
                self._status.showMessage(
                    f"API fit {job_id[:8]} done — {result.get('count', 0)} "
                    f"ellipsoids, {n_keys} corrective key(s)")
            except Exception as e:
                self._api_server.registry.update(
                    job_id, state="error", error=str(e))
                self._status.showMessage(
                    f"API bone correctives {job_id[:8]} failed: {e}")
            finally:
                self._api_reset()

        self._on_rig_pose_changed(self._rig_panel.current_pose_index)

    # ── Unity export ─────────────────────────────────────────────────────────

    def _on_export_unity_clicked(self):
        """Export bone-local ellipsoids to JSON for Unity."""
        if not self._rig_panel.is_active:
            return
        bl = self._rig_panel.bone_local
        rm = self._rig_panel.rigged_mesh
        if bl is None or rm is None:
            self._status.showMessage("No fitted ellipsoids to export. Run the pipeline first.")
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Ellipsoids for Unity",
            str(Path(self._current_mesh_name).stem) + "_ellipsoids.json"
            if self._current_mesh_name else "ellipsoids.json",
            "JSON files (*.json)",
        )
        if not path:
            return

        from ellipsoid_exporter import export_ellipsoids
        n = export_ellipsoids(bl, rm.skeleton, path)
        msg = f"Exported {n} base ellipsoids -> {path}"
        if self._pose_correctives is not None and self._pose_correctives.keys:
            corr_path = Path(path)
            corr_path = corr_path.with_name(
                f"{corr_path.stem}_pose_correctives{corr_path.suffix}")
            self._pose_correctives.save_json(rm.skeleton, corr_path)
            msg += f" and {len(self._pose_correctives.keys)} corrective key(s) -> {corr_path}"
        self._status.showMessage(msg)

    # ── Original methods (unchanged below) ────────────────────────────────

    def _next_worker_generation(self) -> int:
        self._worker_generation += 1
        return self._worker_generation

    def _sdf_worker_event_is_current(
        self,
        worker: SdfWorker,
        generation: int,
        api_job_id: str | None,
    ) -> bool:
        if (self._sdf_worker is not worker
                or self._sdf_worker_generation != generation):
            return False
        if api_job_id is not None:
            return (self._api_job_id == api_job_id
                    and self._api_stage == "sdf")
        return self._api_job_id is None

    def _on_sdf_worker_progress(
        self,
        worker: SdfWorker,
        generation: int,
        api_job_id: str | None,
        frac: float,
        msg: str,
    ) -> None:
        if self._sdf_worker_event_is_current(
                worker, generation, api_job_id):
            self._on_sdf_progress(frac, msg)

    def _on_sdf_worker_done(
        self,
        worker: SdfWorker,
        generation: int,
        api_job_id: str | None,
        result,
    ) -> None:
        if not self._sdf_worker_event_is_current(
                worker, generation, api_job_id):
            return
        try:
            context = getattr(worker, "_native_fit_context", None)
            if context is not None:
                result._native_fit_context = context
            self._on_sdf_done(result, api_job_id)
        except Exception as exc:
            message = f"SDF result handling failed: {exc}"
            if (api_job_id is not None
                    and self._api_job_id == api_job_id
                    and self._api_stage == "sdf"):
                self._api_fail(api_job_id, message)
            elif api_job_id is None and self._api_job_id is None:
                self._on_sdf_failed(message)

    def _on_sdf_worker_failed(
        self,
        worker: SdfWorker,
        generation: int,
        api_job_id: str | None,
        msg: str,
    ) -> None:
        if self._sdf_worker_event_is_current(
                worker, generation, api_job_id):
            self._on_sdf_failed(msg)

    def _on_compute_all(self, n: int | None = None):
        api_job_id = (
            self._api_job_id if self._api_stage == "sdf" else None)
        if not self._sdf.is_ready:
            if api_job_id is not None:
                self._api_fail(api_job_id, "SDF worker start failed: no mesh loaded")
            else:
                self._status.showMessage("Load a mesh first.")
            return
        if self._sdf_worker is not None and self._sdf_worker.isRunning():
            if api_job_id is None:
                self._status.showMessage("SDF computation already running …")
            return

        if n is None:
            n = self._mesh_sdf_panel.requested_n

        requested_margin = self._slider_margin.value() / 100.0
        blowup_fraction = self._mesh_settings.blowup_fraction()
        capacity_fraction = max(
            abs(blowup_fraction),
            float(self._pending_blowup_capacity_fraction),
        )
        self._pending_blowup_capacity_fraction = 0.0
        margin = required_relative_sdf_margin(
            requested_margin, capacity_fraction, int(n))
        carrier_capacity_fraction = capacity_fraction
        if blowup_fraction != 0.0:
            # If the existing fractional margin already leaves room for more,
            # build that full slider-supported carrier once in the worker.  A
            # later slider drag then becomes a cheap metadata check only.
            carrier_capacity_fraction = max(
                carrier_capacity_fraction,
                min(MAX_UI_THICKNESS_FRACTION, 0.5 * margin),
            )
        if not self._api_batch_pipeline:
            self._status.showMessage(
                f"Computing mesh SDF (n={n}, margin={margin:.2f}) "
                f"on {self._device} …")

            # Don't let a fit start against a stale/absent grid while computing.
            self._btn_fit.setEnabled(False)
            self._btn_stop.setEnabled(True)
        self._sdf_cancel_message = None
        if not self._api_batch_pipeline:
            self._progress_begin("Computing mesh SDF …")

        # When symmetry fitting is on, let the SDF computer exploit it too:
        # detect the mirror plane and evaluate only half the grid at full res.
        worker = None
        prepare_sparse_samples = bool(
            api_job_id is not None
            and self._api_batch_pipeline
            and self._api_fit_existing
            and self._settings.get("use_sparse_sdf", True)
        )
        reuse_pose_thickness = bool(
            api_job_id is not None
            and self._api_batch_pipeline
            and self._api_fit_existing
        )
        transported_face_corner_thickness = (
            self._api_reusable_pose_face_corner_thickness(
                n=int(n), blowup_fraction=float(blowup_fraction))
            if reuse_pose_thickness else None
        )
        if transported_face_corner_thickness is not None:
            source_pose = None
            if self._api_pose_thickness_cache is not None:
                source_pose = self._api_pose_thickness_cache.get(
                    "source_pose_index")
            source_text = (
                f" from pose {int(source_pose) + 1}"
                if source_pose is not None else "")
            MainWindow._api_publish_progress(
                self,
                "sdf",
                f"Reusing feature thickness{source_text}",
                0.0,
            )
        try:
            worker = SdfWorker(
                self._sdf, n, margin, parent=self,
                symmetry=self._effective_symmetry_enabled(),
                thickness_max_resolution=int(
                    self._settings.get("thickness_max_resolution", 128)),
                compute_thickness=(
                    transported_face_corner_thickness is None),
                compute_blowup_thickness=(
                    blowup_fraction != 0.0),
                compute_sparse_samples=prepare_sparse_samples,
                thickness_sampling_power=float(self._settings.get(
                    "thickness_sampling_power", 1.0)),
                transported_face_corner_thickness=(
                    transported_face_corner_thickness),
                cache_face_corner_vertices=(
                    self._base_verts
                    if (reuse_pose_thickness
                        and transported_face_corner_thickness is None)
                    else None),
                cache_face_corner_faces=(
                    self._base_faces
                    if (reuse_pose_thickness
                        and transported_face_corner_thickness is None)
                    else None),
                # Keep the whole-mesh grid raw; only reserve/build enough support
                # for the live transform that preview and fitting apply later.
                sdf_blowup_fraction=(
                    blowup_fraction if prepare_sparse_samples else 0.0),
                sdf_blowup_capacity_fraction=capacity_fraction,
                sdf_blowup_carrier_fraction=carrier_capacity_fraction,
                sdf_guard_voxels_per_side=int(
                    BLOWUP_CARRIER_MARGIN_VOXELS),
            )
            generation = self._next_worker_generation()
            worker._native_fit_context = (getattr(self, "_native_sdf_context", None)
                                          if api_job_id is None else None)
            self._sdf_worker = worker
            self._sdf_worker_generation = generation
            worker.progress.connect(
                lambda frac, msg, w=worker, g=generation, j=api_job_id:
                self._on_sdf_worker_progress(w, g, j, frac, msg))
            worker.done.connect(
                lambda result, w=worker, g=generation, j=api_job_id:
                self._on_sdf_worker_done(w, g, j, result))
            worker.failed.connect(
                lambda msg, w=worker, g=generation, j=api_job_id:
                self._on_sdf_worker_failed(w, g, j, msg))
            worker.start()
        except Exception as exc:
            if self._sdf_worker is worker:
                self._sdf_worker = None
                self._sdf_worker_generation = self._next_worker_generation()
            message = f"SDF worker start failed: {exc}"
            if api_job_id is not None:
                self._api_fail(api_job_id, message)
            else:
                self._on_sdf_failed(message)

    def _on_sdf_progress(self, frac: float, msg: str) -> None:
        if self._api_batch_pipeline:
            # The batch skips viewport finalization, not local user feedback.
            # _api_publish_progress updates this lightweight bar and the API.
            MainWindow._api_publish_progress(
                self, "sdf", msg, frac)
            return
        # Keep the final few percent for GUI-side finalization after the worker
        # is done (panel update, GPU volume upload, thickness heatmap).  Those
        # steps can be visibly expensive on large grids, so don't let the bar
        # reach 100% before they run.
        pct = min(float(frac), 1.0) * 92.0
        self._progress_set(pct, f"Mesh SDF · {msg}")
        self._status.showMessage(f"Mesh SDF: {msg}  ({int(pct)} %)")

    def _on_sdf_done(
        self,
        mesh_result,
        api_job_id: str | None = None,
    ) -> None:
        # Direct/manual callers do not pass a token; worker callbacks always do.
        # Capture the current API identity for compatibility without ever
        # replacing an explicitly supplied old token with a newer job.
        if api_job_id is None and self._api_stage == "sdf":
            api_job_id = self._api_job_id
        self._sdf_worker = None
        if not self._api_batch_pipeline:
            self._progress_set(92.0, "Mesh SDF · Finalizing result")
        current_blowup = self._mesh_settings.blowup_fraction()
        result_capacity = float(getattr(
            mesh_result, "_sdf_blowup_capacity_fraction", 0.0))
        needed_capacity = max(
            abs(current_blowup),
            float(self._pending_blowup_capacity_fraction),
        )
        if needed_capacity > result_capacity + 1.0e-7:
            # The slider moved beyond the worker's frozen layout while it was
            # running.  Discard that undersized result and compute once more
            # with capacity for the complete slider range.
            self._pending_blowup_capacity_fraction = max(
                needed_capacity, MAX_UI_THICKNESS_FRACTION)
            self._status.showMessage(
                "SDF blowup changed — expanding the grid once …")
            QtCore.QTimer.singleShot(
                0,
                lambda j=api_job_id:
                MainWindow._restart_sdf_if_current(self, j),
            )
            return
        if current_blowup == 0.0:
            # The slider may have returned to zero while the worker was still
            # building the carrier.  Do not retain/upload that large idle field.
            mesh_result.blowup_thickness = None
            mesh_result.blowup_thickness_extent_vox = 0.0
            mesh_result.blowup_thickness_capacity_fraction = None
        else:
            # Also checks/expands a carrier built for an earlier slider value
            # while this worker was running.
            self._ensure_blowup_thickness(
                mesh_result,
                thickness_fraction=current_blowup,
                update_views=False)

        # The first successful pose of an explicit Unity batch bakes three
        # feature values per topology-stable face.  Later poses transport them
        # without mixing hard-edge neighbours or repeating the voxel pass.
        self._api_seed_pose_thickness_cache(mesh_result)

        # Queued synthetic-pose jobs do not consume any of the expensive viewer
        # products below.  Keep the numerical result identical and hand it to
        # the optimizer immediately on the next event-loop turn.  This also
        # removes the 15-ms UI slices between SDF completion and GPU fitting.
        if (self._api_job_id is not None
                and self._api_stage == "sdf"
                and self._api_batch_pipeline):
            self._last_mesh_result = mesh_result
            MainWindow._api_publish_progress(
                self, "fit_setup", "Preparing fit parameters", 0.0)
            QtCore.QTimer.singleShot(
                0,
                lambda j=api_job_id:
                MainWindow._api_start_fit_if_current(self, j),
            )
            return

        steps = [
            (93.0, "Storing result",
             lambda: setattr(self, "_last_mesh_result", mesh_result)),
            (95.0, "Updating 2-D slice panel",
             lambda: self._mesh_sdf_panel.set_sdf(
                 mesh_result.grid,
                 mesh_result.dx,
                 mesh_result.origin,
                 getattr(mesh_result, "blowup_thickness", None))),
            (98.0, "Uploading 3-D SDF volume",
             lambda: self._viewer.set_sdf_volume(
                 mesh_result.grid,
                 mesh_result.origin,
                 mesh_result.dx,
                 getattr(mesh_result, "blowup_thickness", None))),
            (99.0, "Updating thickness heatmap",
             lambda: self._show_thickness(mesh_result)),
        ]
        finalize_generation = self._next_worker_generation()
        self._sdf_finalize_generation = finalize_generation
        self._sdf_finalize_active = True
        self._run_sdf_finalize_steps(
            mesh_result,
            steps,
            api_job_id=api_job_id,
            finalize_generation=finalize_generation,
        )

    def _restart_sdf_if_current(self, api_job_id: str | None) -> None:
        if api_job_id is None:
            if self._api_job_id is None:
                self._on_compute_all()
            return
        if self._api_job_id == api_job_id and self._api_stage == "sdf":
            self._on_compute_all()

    def _api_start_fit_if_current(self, api_job_id: str | None) -> None:
        if (api_job_id is not None
                and self._api_job_id == api_job_id
                and self._api_stage == "sdf"):
            self._api_start_fit()

    def _run_sdf_finalize_steps(
        self,
        mesh_result,
        steps,
        index: int = 0,
        api_job_id: str | None = None,
        finalize_generation: int | None = None,
    ) -> None:
        """Run GUI-side SDF finalization in small event-loop slices."""
        if finalize_generation is None:
            finalize_generation = self._sdf_finalize_generation
        if (not self._sdf_finalize_active
                or self._sdf_finalize_generation != finalize_generation):
            return
        api_identity_current = (
            (api_job_id is None and self._api_job_id is None)
            or (api_job_id is not None
                and self._api_job_id == api_job_id
                and self._api_stage == "sdf")
        )
        if not api_identity_current:
            if self._sdf_finalize_generation != finalize_generation:
                return
            self._sdf_finalize_active = False
            return
        if index >= len(steps):
            self._btn_fit.setEnabled(True)
            self._progress_set(100.0, "Mesh SDF · Ready")
            self._status.showMessage(
                f"Mesh SDF done — min={float(np.min(mesh_result.grid)):.4f} "
                f"max={float(np.max(mesh_result.grid)):.4f}  |  "
                f"Ready to fit ellipsoids."
            )
            if self._sdf_finalize_generation != finalize_generation:
                return
            self._sdf_finalize_active = False
            if api_job_id is None and getattr(self, "_zone_preview", None) is not None:
                self._zone_preview_timer.start()
            # Chain into the fit when an API job is waiting for its SDF grid.
            if api_job_id is not None:
                self._progress_end()
                QtCore.QTimer.singleShot(
                    0,
                    lambda j=api_job_id:
                    MainWindow._api_start_fit_if_current(self, j),
                )
            elif getattr(self, "_pending_systematic_after_sdf", None) is not None:
                QtCore.QTimer.singleShot(0, self._start_systematic_after_sdf)
            elif getattr(self, "_pending_full_fit_after_sdf", None) is not None:
                QtCore.QTimer.singleShot(0, self._start_full_fit_after_sdf)
            else:
                QtCore.QTimer.singleShot(
                    250,
                    lambda g=finalize_generation:
                    MainWindow._end_sdf_progress_if_current(self, g),
                )
            return

        pct, msg, fn = steps[index]
        self._progress_set(pct, f"Mesh SDF · {msg}")
        self._status.showMessage(f"Mesh SDF: {msg}  ({int(pct)} %)")

        def _execute_step() -> None:
            if (not self._sdf_finalize_active
                    or self._sdf_finalize_generation != finalize_generation):
                return
            api_identity_current = (
                (api_job_id is None and self._api_job_id is None)
                or (api_job_id is not None
                    and self._api_job_id == api_job_id
                    and self._api_stage == "sdf")
            )
            if not api_identity_current:
                self._sdf_finalize_active = False
                return
            try:
                fn()
            except Exception as e:
                if self._sdf_finalize_generation != finalize_generation:
                    return
                self._sdf_finalize_active = False
                failure = f"finalization failed during {msg}: {e}"
                if (api_job_id is not None
                        and self._api_job_id == api_job_id
                        and self._api_stage == "sdf"):
                    self._api_fail(api_job_id, failure)
                elif self._api_job_id is None:
                    self._on_sdf_failed(failure)
                return
            QtCore.QTimer.singleShot(
                15,
                lambda: self._run_sdf_finalize_steps(
                    mesh_result,
                    steps,
                    index + 1,
                    api_job_id,
                    finalize_generation,
                ),
            )

        QtCore.QTimer.singleShot(15, _execute_step)

    def _end_sdf_progress_if_current(
        self,
        finalize_generation: int,
    ) -> None:
        if (self._sdf_finalize_generation != finalize_generation
                or self._sdf_finalize_active
                or self._api_job_id is not None):
            return
        if any(getattr(self, name, None) is not None for name in (
                "_sdf_worker", "_opt_worker", "_pose_corrective_worker",
                "_region_sdf_worker", "_region_fit_worker", "_batched_worker",
                "_detail_zone_stage")):
            return
        self._progress_end()

    def _on_sdf_failed(self, msg: str) -> None:
        self._pending_full_fit_after_sdf = None
        if getattr(self, "_pending_systematic_after_sdf", None) is not None:
            self._pending_systematic_after_sdf = None
            self._rig_panel.set_auto_pipeline_running(False)
        canceled = str(msg).strip().lower() == SDF_CANCELED
        self._sdf_worker = None
        self._sdf_finalize_active = False
        self._sdf_finalize_generation = self._next_worker_generation()
        self._progress_end()
        current_blowup = abs(self._mesh_settings.blowup_fraction())
        old_capacity = float(getattr(
            self._last_mesh_result,
            "_sdf_blowup_capacity_fraction",
            0.0,
        )) if self._last_mesh_result is not None else 0.0
        old_result_is_safe = (
            self._last_mesh_result is not None
            and current_blowup <= old_capacity + 1.0e-7
        )
        self._btn_fit.setEnabled(old_result_is_safe)
        if self._last_mesh_result is not None and not old_result_is_safe:
            # Keep the requested slider value visible, but never allow fitting
            # it against the undersized previous grid after a failed expansion.
            self._pending_blowup_capacity_fraction = max(
                self._pending_blowup_capacity_fraction,
                MAX_UI_THICKNESS_FRACTION,
            )
        self._btn_stop.setEnabled(False)
        if canceled:
            msg = self._sdf_cancel_message or "Mesh SDF stopped."
            self._sdf_cancel_message = None
            self._status.showMessage(msg)
            if self._api_job_id is not None and self._api_stage == "sdf":
                self._api_fail(self._api_job_id, "canceled by user")
            return
        self._status.showMessage(f"Mesh SDF failed: {msg}")
        if self._api_job_id is not None and self._api_stage == "sdf":
            self._api_fail(self._api_job_id, f"SDF compute failed: {msg}")

    def _ensure_sdf_idle(self) -> None:
        """Block until any in-flight SDF worker finishes.

        Call before mutating the shared ``SdfComputer`` (e.g. ``set_mesh``) so the
        worker never reads a mesh that's being swapped out from under it.
        """
        w = self._sdf_worker
        if w is not None and w.isRunning():
            w.wait()

    def closeEvent(self, event) -> None:
        # Persist the latest options-panel state before shutting down.
        self._save_panel_settings()
        self._save_workspace_layout()
        self._morph_preview_timer.stop()
        self._cancel_active_work(api_job_id=self._api_job_id, api_reason="Window closed")
        # Don't let a running SDF worker be destroyed mid-flight (crash risk).
        self._ensure_sdf_idle()
        super().closeEvent(event)

    def update_ellipsoids(self, ellipsoid_set: EllipsoidSet) -> None:
        # Refreshing the unified viewport also refreshes an active error slice.
        self._ellipsoids = ellipsoid_set
        self._viewer.show_ellipsoids(self._ellipsoids)

    # ── fit / stop ────────────────────────────────────────────────────────

    def _gather_fit_kwargs(self) -> dict:
        """Build the ``start_optimization`` kwargs from the live option widgets.

        Excludes ``num_ellipsoids`` / ``max_ellipsoids`` (the caller sets those,
        which lets Bone Separation override the count per bone) and the
        bone-awareness penalty (caller-specific).  Used by both the full-object
        fit and the per-bone fits so they share one source of settings.
        """
        shape_kwargs = self._shape.fit_kwargs()
        kwargs = dict(
            method="adam",
            num_steps=self._spin_max_steps.value(),
            report_every=self._report_every,
            maintenance_every=0,
            symmetry=self._effective_symmetry_enabled(),
            lr_init=self._spin_lr_init.value(),
            lr_final=self._spin_lr_final.value(),
            lr_decay_k=self._spin_lr_decay.value(),
            advanced=self._settings,
            **shape_kwargs,   # sdf_mode, superfit*, local_fit*, soft_union, merge/spawn/split
        )
        # Shape selection in an API request is part of the wire contract, not a
        # hint.  Freeze it over the live GUI selection for the whole job.
        if (getattr(self, "_api_job_id", None) is not None
                and getattr(self, "_api_shape_fit_kwargs", None)):
            kwargs.update(self._api_shape_fit_kwargs)
        # The Unity client may choose a different budget for each queued fit.
        # Keep it per job instead of changing the persistent GUI spin box.
        if getattr(self, "_api_job_id", None) is not None:
            api_options = getattr(self, "_api_options", None) or {}
            if "num_steps" in api_options:
                kwargs["num_steps"] = api_options["num_steps"]
        return kwargs

    def _on_fit_clicked(self):
        if self._last_mesh_result is None:
            self._status.showMessage("Compute mesh SDF first (press G or Compute).")
            return
        # Bone Separation: train each bone on its own SDF, one at a time.
        if (self._cmb_fit_scope.currentData() == "bone"
                and self._has_skin_for_bonesep()):
            self._start_bone_separation_manual()
            return
        # Rig mode: the base is fitted in the pose shown in the preview (an
        # animation frame never updates the mesh SDF on its own).
        rig = self._rig_panel.rigged_mesh if self._rig_panel.is_active else None
        if rig is not None and self._api_job_id is None:
            self._rig_panel.pause_animation()
            pose = MainWindow._preview_pose(self)
            if not MainWindow._pose_sdf_ready(self, rig, pose):
                self._cancel_pending_pose_sdf()
                self._pending_full_fit_after_sdf = rig
                self._status.showMessage(f"Computing the SDF of the preview pose ({pose.name}) …")
                MainWindow._compute_rig_pose_sdf(self, rig, pose)
                return
        self._start_full_object_fit()

    def _start_full_fit_after_sdf(self) -> None:
        rig = getattr(self, "_pending_full_fit_after_sdf", None)
        self._pending_full_fit_after_sdf = None
        if (rig is self._rig_panel.rigged_mesh and self._api_job_id is None
                and self._last_mesh_result is not None):
            self._start_full_object_fit()

    def _start_full_object_fit(self) -> None:
        """Start the normal whole-mesh optimizer with the live fit settings."""
        num, max_count = MainWindow._plan_detail_zones(self)
        self.start_optimization(
            num_ellipsoids=num,
            max_ellipsoids=max_count,
            bone_aware=(MainWindow._is_rig_ui(self)
                        and self._chk_bone_aware.isChecked()
                        and self._bone_centers is not None),
            bone_centers=self._bone_centers,
            bone_expected_counts=self._bone_expected_counts,
            **self._gather_fit_kwargs(),
        )

    def _plan_detail_zones(self) -> tuple[int, int]:
        """Budget of the next full-object fit after reserving detail zones."""
        total_num, total_max = MainWindow._primitive_budget(self)
        self._detail_zone_plan_pending = None
        preview = getattr(self, "_zone_preview", None)
        if preview is not None and preview.active:
            preview.button.setChecked(False)     # the fit draws its own primitives
        try:
            num, max_count, plan = detail_zone_stage.plan_full_fit(self, total_num, total_max)
        except Exception as exc:          # zones are an optional refinement
            print(f"[DetailZones] planning failed: {exc}")
            return total_num, total_max
        self._detail_zone_plan_pending = plan
        return num, max_count

    def _primitive_budget(self) -> tuple[int, int]:
        """``(initial count, maximum)`` of the next fit; Max is the hard ceiling."""
        max_count = max(1, int(self._spin_max_ellipsoids.value()))
        return min(int(self._spin_num_ellipsoids.value()), max_count), max_count

    def _effective_symmetry_enabled(self) -> bool:
        """Return the UI setting, unless an active API base fit overrides it."""
        if self._api_job_id is not None and self._api_fit_existing:
            # Pose targets are generally asymmetric.  Their SDF must never be
            # half-evaluated/mirrored even though fixed-population fitting later
            # disables optimizer symmetry as well.
            return False
        if (self._api_job_id is not None
                and self._api_options is not None):
            if "symmetry" in self._api_options:
                return bool(self._api_options["symmetry"])
            if "symmetryEnabled" in self._api_options:
                return bool(self._api_options["symmetryEnabled"])
        return self._chk_symmetry.isChecked()

    def _on_stop_clicked(self):
        self._cancel_active_work(
            api_job_id=self._api_job_id,
            api_reason="canceled by user",
        )

    def _cancel_active_work(
        self,
        *,
        api_job_id: str | None,
        api_reason: str,
    ) -> None:
        """Cooperatively stop every worker that can belong to the active fit.

        API cancellation is two-phase: the registry remains ``canceling`` (and
        therefore busy) while this method joins the workers.  Only after all
        worker threads have stopped is the job published as ``canceled``.
        """
        api_server = self._api_server
        self._sdf_finalize_active = False
        self._sdf_finalize_generation = self._next_worker_generation()
        if api_job_id is not None:
            self._api_stage = "canceled"
        self._opt_cancel_message = (
            "API job canceled." if api_job_id is not None else "Stopped."
        )
        self._opt_cancel_requested = True
        self._pending_pose_corrective_after_base_fit = False
        self._pending_base_assign_after_fit = False
        self._pending_systematic_after_sdf = None
        self._pending_full_fit_after_sdf = None
        self._pose_corrective_cancel_message = (
            "API job canceled." if api_job_id is not None else "Stopped."
        )
        self._sdf_cancel_message = (
            "API job canceled." if api_job_id is not None else "Stopped."
        )
        self._cancel_pending_pose_sdf()
        self._rig_panel.set_auto_pipeline_running(False)
        # Detail zones: stop the zone stage and keep the global result.
        self._detail_zone_plan_pending = None
        self._detail_zone_plan = None
        stage = getattr(self, "_detail_zone_stage", None)
        self._detail_zone_stage = None
        if stage is not None:
            stage.cancel()
        # Cancel the bone-separation pipeline (controller + workers).
        if self._bonesep_ctl is not None:
            self._bonesep_ctl.cancel()
        if (self._sdf_worker is not None
                and self._sdf_worker.isRunning()):
            self._sdf_worker_generation = self._next_worker_generation()
            self._sdf_worker.request_stop()
            self._sdf_worker.wait()
        if (self._region_sdf_worker is not None
                and self._region_sdf_worker.isRunning()):
            self._region_sdf_worker.request_stop()
            self._region_sdf_worker.wait()
        if (self._batched_worker is not None
                and self._batched_worker.isRunning()):
            self._visual_timer.stop()
            self._batched_worker.request_stop()
            self._batched_worker.wait()
        # Sequential per-bone fit: stop the current bone's OptimizationWorker.
        if (self._region_fit_worker is not None
                and self._region_fit_worker.isRunning()):
            self._visual_timer.stop()
            self._region_fit_worker.request_stop()
            self._region_fit_worker.wait()
        self._region_fit_worker = None
        self._region_fit_active = False
        self._batched_worker = None
        self._bonesep_ctl = None
        self._overall_end()             # hide the overall bone-separation bar
        self.stop_optimization()
        if self._opt_worker is not None:
            # The thread may already have stopped while its ``finished`` event
            # is still queued.  Retire it explicitly so it cannot block the next
            # dispatch or clear/finalize that next worker later.
            self._opt_worker_generation = self._next_worker_generation()
            self._opt_worker = None
        self._stop_pose_corrective_fit()
        self._sdf_worker = None
        self._region_sdf_worker = None
        self._region_sdf_active = False
        self._progress_end()
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)
        if self._rig_panel.is_active:
            MainWindow._restore_rig_preview(self)
        if api_job_id is not None:
            if api_server is not None:
                api_server.registry.complete_cancel(api_job_id, api_reason)
            self._api_reset()
            self._status.showMessage("API job canceled.")
        else:
            self._status.showMessage("Stopped.")

    # ── Bone Separation: sequential per-bone fitting ─────────────────────
    #
    # The skinned mesh is carved into one compact submesh per bone
    # (``partition_mesh_by_bone``).  Each bone is then handled on its own,
    # one after another, orchestrated by :class:`BoneSeparationController`:
    #
    #   for each fit-bone:
    #     1. compute its isolated region SDF (``compute_region_sdf``), then
    #     2. fit it with the single-bone ``OptimizationWorker`` against THAT
    #        SDF (``run_region_fit``) — so every bone gets the full maintenance /
    #        densify / local-fit / symmetry treatment, never seeing any other
    #        bone's SDF.
    #
    # (This replaces an earlier GPU-batched all-bones-in-one-Adam-loop engine,
    # ``batched_fit.BatchedFitWorker``, which converged poorly; that module is
    # left in the tree but is no longer used by this pipeline.)
    #
    # Symmetry is handled by the controller: paired (left/right) bones are
    # mirrored from their fitted source; on-plane (centre) bones are fitted with
    # the single-bone optimizer's own symmetry enforcement.
    #
    # This MainWindow is the controller's *host* (see ``BoneSepHost``): it owns
    # the async SDF + per-bone fit workers and calls back into the controller's
    # ``on_sdf_ready`` / ``on_sdf_failed`` / ``fit_progress`` /
    # ``on_region_fit_finished`` on the GUI thread.  ``accum`` handed to the
    # completion callback is
    # ``(world_centers, world_radii, world_rotations, bone_indices)``.

    def _has_skin_for_bonesep(self) -> bool:
        """True when a rigged mesh with usable skinning + mapper is loaded."""
        rm = self._rig_panel.rigged_mesh
        return bool(
            self._rig_panel.is_active and rm is not None
            and getattr(rm, "skin_joints", None) is not None
            and getattr(rm, "skin_weights", None) is not None
            and self._rig_panel.mapper is not None)

    def _start_bone_separation_manual(self) -> None:
        """GUI entry point: bone-separate the loaded rigged mesh, then fit."""
        rm = self._rig_panel.rigged_mesh
        if rm is None:
            self._status.showMessage("Load a rigged mesh first.")
            return
        self.stop_optimization()
        self._stop_pose_corrective_fit()
        self._begin_bone_separation(
            rm.vertices, rm.faces, rm.skin_joints, rm.skin_weights,
            on_complete=lambda accum: self._bonesep_complete_gui(accum, rm),
            base_kwargs=self._gather_fit_kwargs(),
            is_api=False,
        )

    def _begin_bone_separation(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        skin_joints: np.ndarray,
        skin_weights: np.ndarray,
        on_complete,
        base_kwargs: dict,
        *,
        is_api: bool = False,
    ) -> None:
        """Partition the mesh and launch the parallel (batched) fit pipeline."""
        try:
            parts = partition_mesh_by_bone(
                verts, faces, skin_joints, skin_weights,
                total_budget=MainWindow._primitive_budget(self)[0],
                total_max=MainWindow._primitive_budget(self)[1],
            )
        except Exception as e:
            if is_api and self._api_job_id is not None:
                self._api_fail(self._api_job_id, f"bone partition failed: {e}")
            else:
                self._status.showMessage(f"Bone Separation failed: {e}")
            return

        if not parts:
            if is_api and self._api_job_id is not None:
                self._api_fail(self._api_job_id,
                               "no bone produced a usable region")
            else:
                self._status.showMessage(
                    "Bone Separation: no bone produced a usable region.")
            return

        # Stash the completion routing for ``bonesep_complete`` / ``bonesep_failed``.
        self._bonesep_on_complete = on_complete
        self._bonesep_is_api = bool(is_api)
        self._bonesep_fit_kwargs = dict(base_kwargs)
        self._bonesep_sdf_blowup_fraction = (
            self._mesh_settings.blowup_fraction())
        # Reset the growing-union display accumulator for this run.
        self._bonesep_done_c = []
        self._bonesep_done_r = []
        self._bonesep_done_q = []
        self._bonesep_last_ui_update = 0.0

        self._btn_fit.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._overall_begin("Gesamt · Bone Separation")
        self._progress_begin("Bone Separation …")

        # The controller is GUI-free; this window is its host (see BoneSepHost).
        self._bonesep_ctl = BoneSeparationController(
            self, parts, base_kwargs,
            symmetry=bool(base_kwargs.get("symmetry")),
            mesh_vertices=verts,
        )
        self._bonesep_ctl.begin()

    # ── BoneSepHost interface (called by the controller on the GUI thread) ──

    def compute_region_sdf(self, vertices: np.ndarray, faces: np.ndarray,
                           symmetry: bool) -> None:
        """Start one isolated region-SDF compute on a dedicated worker.

        Uses a private ``SdfComputer`` so the per-bone grid never clobbers the
        loaded mesh's grid / slice view / viewport volume.  The result is routed
        back to the controller via ``on_sdf_ready`` / ``on_sdf_failed``.
        """
        if self._region_sdf is None:
            self._region_sdf = SdfComputer(device=self._device)
        if (self._region_sdf_worker is not None
                and self._region_sdf_worker.isRunning()):
            self._region_sdf_worker.wait()
        self._region_sdf.set_mesh(vertices, faces)
        n = self._mesh_sdf_panel.requested_n
        requested_margin = self._slider_margin.value() / 100.0
        blowup_fraction = float(self._bonesep_sdf_blowup_fraction)
        margin = required_relative_sdf_margin(
            requested_margin, blowup_fraction, int(n))
        self._region_sdf_active = True
        w = SdfWorker(
            self._region_sdf, n, margin, parent=self,
            # Per-bone submeshes are often open/overlapped; the separate fit
            # stage handles symmetry for centre bones.  Skipping SDF symmetry
            # also avoids the coarse "Probing interior depth" pass per region.
            symmetry=False,
            thickness_max_resolution=int(
                self._settings.get("thickness_max_resolution", 128)),
            compute_thickness=blowup_fraction != 0.0,
            compute_blowup_thickness=blowup_fraction != 0.0,
            compute_sparse_samples=bool(
                self._settings.get("use_sparse_sdf", True)
                and not symmetry),
            thickness_sampling_power=float(self._settings.get(
                "thickness_sampling_power", 1.0)),
            max_dist=float("inf"),
            sdf_blowup_fraction=blowup_fraction,
        )
        self._region_sdf_worker = w
        w.progress.connect(self._on_region_sdf_progress)
        w.done.connect(self._on_region_sdf_done)
        w.failed.connect(self._on_region_sdf_failed)
        w.start()

    def _on_region_sdf_progress(self, frac: float, msg: str) -> None:
        self._progress_set(float(frac) * 100.0, f"Region-SDF · {msg}")

    def _on_region_sdf_done(self, result) -> None:
        worker = self._region_sdf_worker
        self._region_sdf_worker = None
        self._region_sdf_active = False
        if worker is not None:
            worker.wait()
        if self._bonesep_ctl is not None:
            self._bonesep_ctl.on_sdf_ready(result)

    def _on_region_sdf_failed(self, msg: str) -> None:
        worker = self._region_sdf_worker
        self._region_sdf_worker = None
        self._region_sdf_active = False
        if worker is not None:
            worker.wait()
        if self._bonesep_ctl is not None:
            self._bonesep_ctl.on_sdf_failed(msg)

    def run_region_fit(self, result, part, symmetry) -> None:
        """Fit ONE bone on its own region SDF with the single-bone optimizer.

        This is the reverted *sequential* path: each bone gets the full
        single-bone ``OptimizationWorker`` treatment (maintenance / densify /
        local fit / symmetry) against its isolated region SDF, one bone at a
        time.  ``self._region_sdf`` (the computer that produced ``result``) is
        reused as the worker's ``sdf_computer`` so the local fit can decode the
        region grid.  On completion the fitted ellipsoids are handed back to the
        controller via ``on_region_fit_finished``.
        """
        # Hard guarantee: never run two optimizer threads at once.  Warp's
        # autodiff tape is process-global, so an overlap raises "entering a tape
        # while one is already active".  If the previous bone's worker has not
        # been joined yet, join it here before starting this one.
        prev = self._region_fit_worker
        if prev is not None:
            if prev.isRunning():
                prev.wait()
            self._region_fit_worker = None

        fk = dict(self._bonesep_fit_kwargs)
        # Map the gathered fit kwargs to OptimizationWorker kwargs.  All keys
        # already match except the two renames handled below; ``symmetry`` and
        # ``advanced`` are popped (replaced / merged explicitly).
        advanced = dict(fk.pop("advanced", None) or {})
        advanced.pop("use_sparse_sdf", None)
        advanced.pop("thickness_max_resolution", None)
        fk.pop("symmetry", None)
        # Bone Separation is intentionally a per-region single-pose workflow:
        # one region SDF, one OptimizationWorker, then union the fitted
        # ellipsoids.  The MultiFit window belongs only to the rig-template
        # path and must never leak into the per-bone worker kwargs.
        spawn = fk.pop("spawn_enabled", True)

        sparse_samples = getattr(result, "_sparse_samples", None)
        if sparse_samples is not None:
            print(
                f"[BoneSep SparseSDF] bone {part.bone_index}: "
                f"{sparse_samples.size:,} samples "
                f"(dense voxels: {int(np.prod(result.grid.shape)):,})"
            )

        worker_kwargs = dict(fk)
        worker_kwargs.update(
            sdf_target_np=np.asarray(result.grid, dtype=np.float32),
            sdf_samples=sparse_samples,
            origin=result.origin,
            dx=result.dx,
            n=result.n,
            thickness_np=getattr(result, "thickness", None),
            sdf_blowup_fraction=float(
                getattr(result, "_sdf_blowup_fraction", 0.0)),
            sdf_computer=self._region_sdf,
            num_ellipsoids=int(part.budget),
            max_ellipsoids=int(part.max_budget),
            spawn_underrep=bool(spawn),
            symmetry_enabled=bool(symmetry is not None),
            parent=self,
        )
        if advanced:
            worker_kwargs.update(self._optimizer_settings(advanced))
        worker_kwargs = self._optimizer_settings(worker_kwargs)

        worker = OptimizationWorker(**worker_kwargs)
        worker.set_live_metric(getattr(self, "_active_ellipsoid_metric", "default"))
        self._region_fit_worker = worker
        self._region_fit_active = True
        self._region_last_params = None
        self._pending_visual = None
        self._visual_timer.start()          # decouple GUI refresh from step rate
        worker.step_visual.connect(self._on_region_fit_step)
        worker.ellipsoid_metrics.connect(self._on_opt_ellipsoid_metrics)
        worker.prep_progress.connect(self._on_region_fit_prep)
        worker.finished.connect(self._on_region_fit_finished)
        worker.start()

    def report_overall(self, frac: float, msg: str) -> None:
        self._overall_set(float(np.clip(frac, 0.0, 1.0)) * 100.0, msg)

    def report_current(self, frac: float, msg: str) -> None:
        self._progress_set(float(np.clip(frac, 0.0, 1.0)) * 100.0, msg)

    def set_status(self, msg: str) -> None:
        self._status.showMessage(msg)

    def bonesep_complete(self, accum: tuple) -> None:
        """Controller finished: tear down state, then run the completion cb."""
        on_complete = self._bonesep_on_complete
        self._bonesep_ctl = None
        self._batched_worker = None
        self._region_fit_worker = None
        self._region_fit_active = False
        self._bonesep_on_complete = None
        self._bonesep_sdf_blowup_fraction = 0.0
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)
        self._overall_end()
        self._progress_end()
        if on_complete is not None:
            on_complete(accum)

    def bonesep_failed(self, msg: str) -> None:
        """Controller aborted: tear down state and report the failure."""
        is_api = self._bonesep_is_api
        self._bonesep_ctl = None
        self._batched_worker = None
        self._region_fit_worker = None
        self._region_fit_active = False
        self._bonesep_on_complete = None
        self._bonesep_sdf_blowup_fraction = 0.0
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)
        self._overall_end()
        self._progress_end()
        if is_api and self._api_job_id is not None:
            self._api_fail(self._api_job_id, msg)
        else:
            self._status.showMessage(f"Bone Separation: {msg}")

    # ── sequential per-bone fit worker handlers ──────────────────────────

    def _on_region_fit_step(self, step: int, loss: float,
                            centers: np.ndarray, radii: np.ndarray,
                            rotations: np.ndarray,
                            eps: np.ndarray | None = None) -> None:
        """Hot path: stash the latest frame + record it as this bone's result.

        The CURRENT bone's params alone are kept in ``_region_last_params`` (that
        is what gets handed back to the controller).  The DISPLAYED frame, though,
        is the union of all already-fitted bones plus this bone in progress, so
        the viewport shows the skeleton filling in rather than resetting to a
        single bone each time.
        """
        self._region_last_params = (centers, radii, rotations)
        disp_c, disp_r, disp_q = centers, radii, rotations
        # Prepend finished bones (ellipsoid mode only — superquadric eps arrays
        # can't be unioned without their own eps, which we don't retain).
        if eps is None and self._bonesep_done_c:
            disp_c = np.vstack([*self._bonesep_done_c, centers])
            disp_r = np.vstack([*self._bonesep_done_r, radii])
            disp_q = np.vstack([*self._bonesep_done_q, rotations])
        self._pending_visual = (int(step), float(loss),
                                disp_c, disp_r, disp_q, eps)
        if self._bonesep_ctl is not None:
            total = max(1, int(self._bonesep_fit_kwargs.get("num_steps", 1)))
            now = time.perf_counter()
            if (step <= 0 or step >= total
                    or now - getattr(self, "_bonesep_last_ui_update", 0.0) > 0.125):
                self._bonesep_last_ui_update = now
                self._bonesep_ctl.fit_progress(step / total)

    def _on_region_fit_prep(self, frac: float, label: str) -> None:
        self._progress_set(float(frac) * 100.0, f"Bone-Fit · {label}")

    def _on_region_fit_finished(self) -> None:
        """One bone done: flush its final frame, hand its ellipsoids back."""
        self._visual_timer.stop()
        # Fully join the finished worker BEFORE advancing.  Warp's autodiff tape
        # is process-global, so the next bone's worker must not enter its tape
        # while this one's thread is still tearing down — otherwise Warp raises
        # "entering a tape while one is already active".
        worker = self._region_fit_worker
        self._region_fit_worker = None
        if worker is not None:
            worker.wait()
        worker_error = getattr(worker, "error_message", None)
        self._flush_visual()
        self._pending_visual = None     # drop any stray frame a late timer tick
        self._region_fit_active = False
        if worker_error:
            self._region_last_params = None
            if self._bonesep_ctl is not None:
                self._bonesep_ctl.on_region_fit_failed(worker_error)
            else:
                self._status.showMessage(
                    f"Bone Separation: region fit failed: {worker_error}")
            return
        params = self._region_last_params
        if params is None:
            c = np.zeros((0, 3), np.float32)
            r = np.zeros((0, 3), np.float32)
            q = np.zeros((0, 4), np.float32)
        else:
            c, r, q = params
        self._region_last_params = None
        # Keep this bone on screen while later bones fit (growing-union display).
        if len(c):
            self._bonesep_done_c.append(np.asarray(c, np.float32).reshape(-1, 3))
            self._bonesep_done_r.append(np.asarray(r, np.float32).reshape(-1, 3))
            self._bonesep_done_q.append(np.asarray(q, np.float32).reshape(-1, 4))
        if self._bonesep_ctl is not None:
            self._bonesep_ctl.on_region_fit_finished(c, r, q)

    def _bonesep_complete_gui(self, accum, rm) -> None:
        """GUI completion: show the assembled ellipsoids + bone-local mapping."""
        centers, radii, rotations, bone_idx = accum
        self._ellipsoids = EllipsoidSet(device=self._device)
        self._ellipsoids.set_parameters(centers, radii, rotations)
        self._viewer.show_ellipsoids(self._ellipsoids)
        self._lbl_ell_count.setText(f"Count: {len(centers)}")

        mapper = self._rig_panel.mapper
        if mapper is not None:
            try:
                bl = mapper.world_to_local(
                    centers, radii, rotations, bone_idx, pose=None)
                self._rig_panel.set_bone_local(bl)
            except Exception as e:
                self._status.showMessage(
                    f"Bone Separation: local mapping failed: {e}")
                return
        self._status.showMessage(
            f"Bone Separation done — {len(centers)} ellipsoids across "
            f"{len(np.unique(bone_idx))} bone(s).")

    def _api_bonesep_complete(self, accum) -> None:
        """API completion: denormalize, map to bone-local, publish v4 result."""
        job_id = self._api_job_id
        if job_id is None or self._api_server is None:
            self._api_reset()
            return
        try:
            centers, radii, rotations, bone_idx = accum
            t = self._api_norm
            centers_o = np.array([t.to_original_point(c) for c in centers],
                                 dtype=np.float64)
            radii_o = np.array([t.to_original_length(r) for r in radii],
                               dtype=np.float64)
            shape_exponents = np.ones((len(centers_o), 2), dtype=np.float32)
            entries = world_to_bone_local_entries(
                centers_o, radii_o, rotations, bone_idx, self._api_rig,
                primitive_type="ellipsoid",
                shape_exponents=shape_exponents)
            result = {
                "version": 4,
                "primitive_type": "ellipsoid",
                "coordinate_system": "unity_world",
                "quaternion_convention": "xyzw",
                "rigged": True,
                "count": len(entries),
                "ellipsoids": entries,
            }
            self._api_server.registry.update(
                job_id, state="done", result=result, count=len(entries))
            self._status.showMessage(
                f"API fit {job_id[:8]} done — {len(entries)} ellipsoids "
                f"(bone-separation)")
        except Exception as e:
            self._api_server.registry.update(
                job_id, state="error", error=str(e))
            self._status.showMessage(f"API fit {job_id[:8]} failed: {e}")
        finally:
            self._api_reset()

    # ── Mesh Blowup: exploded per-bone region preview ────────────────────
    #
    # A verification view for the Bone-Separation carving: partition the loaded
    # rigged mesh into the same per-bone submeshes that Bone-Separation fits, and
    # push each region radially outward from the shared centroid so the regions
    # (and their seam overlap) can be inspected.  The spread is a pure
    # translation, so dragging the slider is cheap.

    @staticmethod
    def _region_palette(n: int) -> np.ndarray:
        """Distinct, stable RGBA colour per bone (golden-ratio hue spacing)."""
        import colorsys
        cols = np.ones((max(1, n), 4), dtype=np.float32)
        for i in range(n):
            h = (i * 0.61803398875) % 1.0
            r, g, b = colorsys.hsv_to_rgb(h, 0.62, 1.0)
            cols[i] = (r, g, b, 1.0)
        return cols

    def _clear_region_preview_state(self) -> None:
        """Drop the cached preview geometry and remove the viewport item."""
        self._region_parts = None
        self._region_centroids = None
        self._region_global_center = None
        self._region_colors = None
        self._viewer.clear_region_preview()

    def _on_region_preview_toggled(self, on: bool) -> None:
        """Build (or tear down) the exploded per-bone region preview."""
        if not on:
            self._clear_region_preview_state()
            self._status.showMessage("Mesh Blowup preview off.")
            return
        if not self._has_skin_for_bonesep():
            self._mesh_settings.set_region_available(False)
            self._status.showMessage(
                "Mesh Blowup needs a rigged mesh with skin weights.")
            return
        rm = self._rig_panel.rigged_mesh
        try:
            parts = partition_mesh_by_bone(
                rm.vertices, rm.faces, rm.skin_joints, rm.skin_weights,
                total_budget=MainWindow._primitive_budget(self)[0],
                total_max=MainWindow._primitive_budget(self)[1],
            )
        except Exception as e:
            self._status.showMessage(f"Mesh Blowup: partition failed: {e}")
            return
        if not parts:
            self._status.showMessage(
                "Mesh Blowup: no bone produced a usable region.")
            return
        self._region_parts = parts
        self._region_centroids = np.array(
            [p.vertices.mean(axis=0) for p in parts], dtype=np.float32)
        self._region_global_center = self._region_centroids.mean(axis=0)
        self._region_colors = self._region_palette(len(parts))
        self._refresh_region_preview()
        self._status.showMessage(
            f"Mesh Blowup preview: {len(parts)} bone region(s).")

    def _on_region_blowup_changed(self, factor: float) -> None:
        """Live-update the explosion distance (translation only)."""
        if self._region_parts is not None:
            self._refresh_region_preview()

    def _refresh_region_preview(self) -> None:
        """Rebuild the exploded, per-bone-coloured combined mesh and show it."""
        parts = self._region_parts
        if not parts:
            return
        factor = self._mesh_settings.region_blowup()
        all_v: list[np.ndarray] = []
        all_f: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        voff = 0
        for i, p in enumerate(parts):
            disp = (self._region_centroids[i]
                    - self._region_global_center) * factor
            v = (p.vertices + disp).astype(np.float32)
            all_v.append(v)
            all_f.append(p.faces.astype(np.int64) + voff)
            voff += len(v)
            col = self._region_colors[i % len(self._region_colors)]
            all_c.append(np.tile(col, (len(v), 1)))
        verts = np.vstack(all_v)
        faces = np.vstack(all_f)
        colors = np.vstack(all_c).astype(np.float32)
        # Keep the preview aligned with the rest of the scene (skeleton etc.),
        # which is drawn under the current global mesh rotation.
        verts = self._apply_rotation(verts)
        self._viewer.show_region_preview(verts, faces, colors)

    # ── thickness heatmap on the mesh view ──────────────────────────────

    def _show_thickness(self, mesh_result) -> None:
        """Colour the mesh view (top-left) as a local-thickness heatmap."""
        if getattr(mesh_result, "thickness", None) is None:
            return
        rng = self._viewer.show_thickness(
            mesh_result.thickness, mesh_result.origin,
            mesh_result.dx, mesh_result.n,
            sample_stride_vox=getattr(
                mesh_result, "thickness_stride_vox", 1.0),
            sdf_grid=mesh_result.grid,
        )
        if rng is not None:
            self._status.showMessage(
                f"Mesh thickness: blue={rng[0]:.3f} → red={rng[1]:.3f} (world units)"
            )

    @staticmethod
    def _optimizer_settings(settings: dict | None) -> dict:
        """Return only Settings keys accepted by OptimizationWorker."""
        src = dict(settings or {})
        allowed = set(inspect.signature(OptimizationWorker.__init__).parameters)
        allowed.discard("self")
        # These settings are consumed by MainWindow while constructing the SDF
        # target and are intentionally not OptimizationWorker arguments.
        window_settings = {
            "use_sparse_sdf", "thickness_max_resolution",
            "size_region_budget_enabled", "size_region_target_capacity",
            "size_region_min_capacity", "size_region_area_power",
            "pose_fit_position", "pose_fit_rotation", "pose_fit_scale", "pose_fit_exponents",
            "pose_fit_live_preview", "pose_fit_color_changes",
            "pose_fit_size_tolerance_pct", "pose_fit_color_span_pct", "pose_fit_growth_color",
            "pose_fit_shrink_color", "pose_fit_neutral_color",
            "pose_fit_neutral_reference", "bone_motion_poses", "direct_fit_position",
            "direct_fit_ignore_buried", "direct_fit_fast", "direct_fit_motion",
            "direct_fit_mirror", "direct_fit_exponent_trust", "direct_fit_tip_weight",
            *detail_zone_stage.SETTING_KEYS,
        }
        ignored = sorted(
            key for key in src
            if key not in allowed and key not in window_settings
        )
        if ignored:
            print(
                "[Settings] Optimizer ignoring non-worker setting(s): "
                + ", ".join(ignored)
            )
        return {k: v for k, v in src.items() if k in allowed}

    # ── async optimization ────────────────────────────────────────────────

    def _opt_worker_event_is_current(
        self,
        worker: OptimizationWorker,
        generation: int,
        api_job_id: str | None,
    ) -> bool:
        if (self._opt_worker is not worker
                or self._opt_worker_generation != generation):
            return False
        if api_job_id is not None:
            return (self._api_job_id == api_job_id
                    and self._api_stage == "fit")
        return self._api_job_id is None

    def _dispatch_opt_worker_signal(
        self,
        worker: OptimizationWorker,
        generation: int,
        api_job_id: str | None,
        slot,
        *args,
    ) -> None:
        if self._opt_worker_event_is_current(
                worker, generation, api_job_id):
            slot(*args)

    def _connect_opt_worker_signal(
        self,
        signal,
        slot,
        worker: OptimizationWorker,
        generation: int,
        api_job_id: str | None,
    ) -> None:
        signal.connect(
            lambda *args, w=worker, g=generation, j=api_job_id, s=slot:
            self._dispatch_opt_worker_signal(w, g, j, s, *args))

    def start_optimization(
        self,
        num_ellipsoids: int = 10,
        method: str = "adam",
        num_steps: int = 2000,
        report_every: int = 20,
        sdf_mode: int = SDF_QUILEZ,
        maintenance_every: int = 200,
        superfit: bool = False,
        superfit_every: int = 150,
        densify_start_frac: float = 0.0,
        densify_until_frac: float = 0.75,
        soft_union: bool = False,
        max_ellipsoids: int = 60,
        local_fit: bool = True,
        local_fit_start_frac: float = 0.25,
        local_fit_end_frac: float = 1.0,
        local_fit_every: int = 150,
        use_best_validation_result: bool = True,
        symmetry: bool = False,
        merge_enabled: bool = True,
        spawn_enabled: bool = True,
        split_enabled: bool = True,
        prune_enabled: bool = True,
        lr_init: float = 0.01,
        lr_final: float = 0.0002,
        lr_decay_k: float = 7.0,
        containment_weight: float = 6.0,
        bone_aware: bool = False,
        bone_centers: np.ndarray | None = None,
        bone_expected_counts: np.ndarray | None = None,
        advanced: dict | None = None,
        primitive_shape: str = "ellipsoid",
        sq_eps1: float = 1.0,
        sq_eps2: float = 1.0,
        sq_eps_mode: str = "per_primitive",
        sq_unlock_frac: float = 0.05,
        sq_bend_unlock_frac: float = 0.40,
        initial_centers: np.ndarray | None = None,
        initial_radii: np.ndarray | None = None,
        initial_rotations: np.ndarray | None = None,
        initial_eps: np.ndarray | None = None,
        initial_bend: np.ndarray | None = None,
        fixed_population: bool = False,
        parameter_options: dict | None = None,
    ) -> None:
        if self._last_mesh_result is None:
            self._status.showMessage("No mesh SDF available. Load a mesh and compute SDF first.")
            return

        self.stop_optimization()
        previous_stage = getattr(self, "_detail_zone_stage", None)
        self._detail_zone_stage = None
        if previous_stage is not None:
            previous_stage.cancel()
        # Only the fit that was planned right before this call owns the plan.
        self._detail_zone_plan = getattr(self, "_detail_zone_plan_pending", None)
        self._detail_zone_plan_pending = None
        self._current_sdf_mode = sdf_mode
        self._fitted_primitive_rotation = (self._mesh_rotation if self._api_job_id is None
                                           else (0.0, 0.0, 0.0))
        self._fitted_primitive_context = getattr(self._last_mesh_result, "_native_fit_context", None)
        if self._api_job_id is None and self._fitted_primitive_context is not None:
            self._fitted_primitive_rotation = self._fitted_primitive_context[2]
        if not (self._api_job_id is not None and self._api_fit_existing):
            self._viewer.set_pose_fit_reference(None)

        advanced_settings = dict(advanced or {})
        use_sparse_sdf = bool(advanced_settings.pop("use_sparse_sdf", True))
        region_budget_enabled = bool(
            advanced_settings.pop("size_region_budget_enabled", True))
        region_target_capacity = int(
            advanced_settings.pop("size_region_target_capacity", 6))
        region_min_capacity = int(
            advanced_settings.pop("size_region_min_capacity", 2))
        region_area_power = float(
            advanced_settings.pop("size_region_area_power", 0.65))
        bone_motion_poses = int(advanced_settings.pop("bone_motion_poses", 24))
        bone_motion_data = None
        if bone_aware:
            bone_motion_data = MainWindow._bone_motion_data(self, bone_motion_poses)
            if (bone_motion_data is not None and bone_centers is not None
                    and len(bone_motion_data.bone_centers) == len(bone_centers)):
                # Same segment order, but in the frame and pose of this fit.
                bone_centers = bone_motion_data.bone_centers
        # The detail-zone fits started with this fit reuse it in their own frames.
        self._last_bone_motion_data = bone_motion_data

        region_budget = None
        if (region_budget_enabled and not fixed_population
                and not self._api_batch_pipeline):
            geometry = self._viewer.mesh_geometry()
            if geometry is not None:
                try:
                    self._status.showMessage("Preparing regional ellipsoid budget …")
                    region_budget = build_mesh_region_budget(
                        geometry[0], geometry[1], max_ellipsoids,
                        target_capacity=region_target_capacity,
                        minimum_capacity=region_min_capacity,
                        area_power=region_area_power,
                    )
                except Exception as exc:
                    print(f"[RegionBudget] disabled for this fit: {exc}")
        if region_budget is None:
            self._viewer.clear_region_budget()
        else:
            self._viewer.set_region_budget(
                region_budget.face_colors,
                region_budget.centers,
                region_budget.capacities,
                region_budget.region_colors,
                activate=True,
            )

        r = self._last_mesh_result
        # SDF blowup is a dimensionless share of each region's own feature
        # diameter.  It therefore remains identical across grid resolutions,
        # mesh scales, and separately normalized animation poses.
        blowup_fraction = self._mesh_settings.blowup_fraction()
        if blowup_fraction != 0.0:
            self._ensure_blowup_thickness(
                r, update_views=not self._api_batch_pipeline)
        blowup_thickness = getattr(r, "blowup_thickness", None)
        if blowup_thickness is None:
            blowup_thickness = r.thickness
        worker_blowup = float(getattr(
            r, "_sdf_blowup_applied_fraction", 0.0))
        blowup_already_applied = bool(
            blowup_fraction != 0.0
            and np.isclose(worker_blowup, blowup_fraction, atol=1.0e-8))
        target_grid = (
            r.grid if blowup_already_applied
            else apply_thickness_relative_blowup(
                r.grid, blowup_fraction, blowup_thickness)
            if blowup_fraction != 0.0 else r.grid
        )
        max_blowup_vox = relative_blowup_extent_voxels(
            blowup_fraction, blowup_thickness, float(r.dx))
        sparse_prepared = bool(getattr(
            r, "_sparse_samples_computed", False))
        cached_sampling_power = getattr(
            r, "_sparse_thickness_sampling_power", None)
        cached_blowup_fraction = getattr(
            r, "_sparse_blowup_fraction", None)
        requested_sampling_power = float(self._settings.get(
            "thickness_sampling_power", 1.0))
        cache_parameters_match = bool(
            cached_sampling_power is not None
            and cached_blowup_fraction is not None
            and np.isclose(
                float(cached_sampling_power), requested_sampling_power,
                atol=1.0e-12)
            and np.isclose(
                float(cached_blowup_fraction), blowup_fraction,
                atol=1.0e-12)
        )
        if sparse_prepared and not cache_parameters_match:
            sparse_prepared = False
        sparse_samples = (
            getattr(r, "_sparse_samples", None)
            if use_sparse_sdf and sparse_prepared else None)
        if (use_sparse_sdf and not sparse_prepared
                and self._sdf is not None and self._sdf.is_ready):
            try:
                self._status.showMessage("Building sparse SDF training samples ...")
                sparse_samples = self._sdf.compute_sparse_samples(
                    n=int(r.n),
                    margin=self._slider_margin.value() / 100.0,
                    thickness_result=r,
                    offsets_vox=sparse_band_offsets(max_blowup_vox),
                    thickness_sampling_power=requested_sampling_power,
                )
                if blowup_fraction != 0.0:
                    adjusted_normals = sample_sdf_grid_normals(
                        target_grid,
                        r.origin,
                        float(r.dx),
                        sparse_samples.points,
                    )
                    sparse_samples = (
                        sparse_samples.with_thickness_relative_offset(
                            blowup_fraction,
                            normals=adjusted_normals,
                        )
                    )
                setattr(r, "_sparse_samples", sparse_samples)
                setattr(r, "_sparse_samples_computed", True)
                setattr(
                    r,
                    "_sparse_thickness_sampling_power",
                    requested_sampling_power,
                )
                setattr(r, "_sparse_blowup_fraction", blowup_fraction)
                print(
                    f"[SparseSDF] training samples: {sparse_samples.size:,} "
                    f"(dense voxels: {int(np.prod(r.grid.shape)):,})"
                )
                if not self._api_batch_pipeline:
                    self._mesh_sdf_panel.set_sparse_samples(sparse_samples)
                    self._viewer.set_sparse_samples(sparse_samples)
            except Exception as e:
                setattr(r, "_sparse_samples", None)
                setattr(r, "_sparse_samples_computed", False)
                setattr(r, "_sparse_thin_surface_fraction", None)
                setattr(r, "_sparse_thickness_sampling_power", None)
                setattr(r, "_sparse_blowup_fraction", None)
                print(f"[SparseSDF] Falling back to dense-grid training: {e}")
                if not self._api_batch_pipeline:
                    self._mesh_sdf_panel.set_sparse_samples(None)
                    self._viewer.set_sparse_samples(None)
        elif use_sparse_sdf and sparse_prepared:
            if sparse_samples is None:
                print("[SparseSDF] worker selected dense-grid training")
            else:
                print(
                    f"[SparseSDF] worker-prepared training samples: "
                    f"{sparse_samples.size:,} "
                    f"(dense voxels: {int(np.prod(r.grid.shape)):,})"
                )
                if not self._api_batch_pipeline:
                    self._mesh_sdf_panel.set_sparse_samples(sparse_samples)
                    self._viewer.set_sparse_samples(sparse_samples)
        elif not use_sparse_sdf:
            print("[SparseSDF] disabled by settings; using dense-grid training")
            if not self._api_batch_pipeline:
                self._mesh_sdf_panel.set_sparse_samples(None)
                self._viewer.set_sparse_samples(None)
        zone_plan = getattr(self, "_detail_zone_plan", None)
        if zone_plan is not None:
            try:
                target_grid, sparse_samples = detail_zone_stage.carve_global_target(
                    zone_plan, target_grid, r.origin, float(r.dx), sparse_samples,
                    joints=MainWindow._seam_joint_positions(self, bone_motion_data))
            except Exception as exc:          # fall back to a plain fit
                print(f"[DetailZones] disabled for this fit: {exc}")
                zone_plan = None
                self._detail_zone_plan = None
        worker_kwargs = dict(
            sdf_target_np=target_grid,
            sdf_samples=sparse_samples,
            origin=r.origin,
            dx=r.dx,
            n=r.n,
            num_ellipsoids=num_ellipsoids,
            method=method,
            num_steps=num_steps,
            report_every=report_every,
            sdf_mode=sdf_mode,
            maintenance_every=maintenance_every,
            superfit=superfit,
            superfit_every=superfit_every,
            densify_start_frac=densify_start_frac,
            densify_until_frac=densify_until_frac,
            soft_union=soft_union,
            max_ellipsoids=max_ellipsoids,
            thickness_np=(
                blowup_thickness if blowup_fraction != 0.0 else r.thickness),
            sdf_blowup_fraction=float(blowup_fraction),
            sdf_computer=self._sdf,
            local_fit=local_fit,
            local_fit_start_frac=local_fit_start_frac,
            local_fit_end_frac=local_fit_end_frac,
            local_fit_every=local_fit_every,
            use_best_validation_result=bool(use_best_validation_result),
            symmetry_enabled=symmetry,
            merge_enabled=merge_enabled,
            spawn_underrep=spawn_enabled,
            split_enabled=split_enabled,
            prune_enabled=prune_enabled,
            lr_init=lr_init,
            lr_final=lr_final,
            lr_decay_k=lr_decay_k,
            containment_weight=containment_weight,
            bone_aware=bone_aware,
            bone_centers_np=bone_centers,
            bone_expected_counts_np=bone_expected_counts,
            bone_motion_data=bone_motion_data,
            spatial_budget_centers_np=(
                None if region_budget is None else region_budget.centers),
            spatial_budget_caps_np=(
                None if region_budget is None else region_budget.capacities),
            primitive_shape=primitive_shape,
            sq_eps1=sq_eps1,
            sq_eps2=sq_eps2,
            sq_eps_mode=sq_eps_mode,
            sq_unlock_frac=sq_unlock_frac,
            sq_bend_unlock_frac=sq_bend_unlock_frac,
            initial_eps=initial_eps,
            initial_bend=initial_bend,
            parent=self,
        )
        # Advanced settings from the Settings dialog override the defaults above.
        if advanced_settings:
            worker_kwargs.update(self._optimizer_settings(advanced_settings))
        if zone_plan is not None:
            # The main fit stays out of the zone cores beyond the free seam band.
            worker_kwargs["zone_cores"] = detail_zone_stage.main_zone_cores(zone_plan)
        if initial_centers is not None:
            init_c = np.asarray(initial_centers, dtype=np.float32).reshape(-1, 3)
            init_r = np.asarray(initial_radii, dtype=np.float32).reshape(len(init_c), 3)
            init_q = np.asarray(initial_rotations, dtype=np.float32).reshape(len(init_c), 4)
            worker_kwargs.update({
                "num_ellipsoids": int(len(init_c)),
                "max_ellipsoids": int(len(init_c)),
                "initial_centers": init_c,
                "initial_radii": init_r,
                "initial_rotations": init_q,
            })
            if fixed_population:
                worker_kwargs.update({
                    "maintenance_every": 0,
                    "superfit": False,
                    "local_fit": False,
                    "spawn_underrep": False,
                    "split_enabled": False,
                    "merge_enabled": False,
                    "prune_enabled": False,
                    "symmetry_enabled": False,
                })
        if parameter_options:
            worker_kwargs.update(self._optimizer_settings(parameter_options))
        # Advanced/parameter dictionaries are allowed to override ordinary UI
        # settings, but never the primitive contract of an active API request.
        if (self._api_job_id is not None
                and self._api_stage == "fit"
                and self._api_shape_fit_kwargs):
            worker_kwargs.update(self._api_shape_fit_kwargs)
        if self._api_job_id is not None and self._api_stage == "fit":
            api_options = self._api_options or {}
            if "num_steps" in api_options:
                # Advanced Settings can override GUI defaults, but not the
                # explicit iteration budget of this API request.
                worker_kwargs["num_steps"] = api_options["num_steps"]
        effective_num_steps = int(worker_kwargs["num_steps"])
        self._opt_cancel_requested = False
        self._opt_cancel_message = None
        worker = None
        try:
            worker = OptimizationWorker(**worker_kwargs)
            generation = self._next_worker_generation()
            api_job_id = (
                self._api_job_id if self._api_stage == "fit" else None)
            self._opt_worker = worker
            self._opt_worker_generation = generation
            worker.set_live_metric(
                getattr(self, "_active_ellipsoid_metric", "default"))
            self._opt_phase = "global"
            self._pending_visual = None
            if (not self._api_batch_pipeline
                    or MainWindow._api_pose_live_preview_enabled(self)):
                self._visual_timer.start()  # decouple GUI refresh from step rate
            for signal, slot in (
                (worker.step_status, self._on_opt_step_status),
                (worker.step_visual, self._on_opt_step_visual),
                (worker.step_sdf, self._on_opt_step_sdf),
                (worker.maintenance_done, self._on_opt_maintenance_done),
                (worker.phase_changed, self._on_opt_phase_changed),
                (worker.local_progress, self._on_opt_local_progress),
                (worker.region_changed, self._on_opt_region_changed),
                (worker.prep_progress, self._on_opt_prep_progress),
                (worker.op_events, self._on_opt_op_events),
                (worker.analysis_regions, self._on_opt_analysis_regions),
                (worker.ellipsoid_metrics, self._on_opt_ellipsoid_metrics),
                (worker.finished, self._on_opt_finished),
            ):
                self._connect_opt_worker_signal(
                    signal, slot, worker, generation, api_job_id)
            self._viewer.clear_op_gizmos()
            self._viewer.clear_analysis_regions()
            self._viewer.clear_ellipsoid_metrics()

            sdf_name = SDF_METHOD_NAMES.get(sdf_mode, "?")
            self._run_tracker.begin_run(
                mesh_name=self._current_mesh_name,
                method=method,
                num_ellipsoids=num_ellipsoids,
                grid_n=r.n,
            )
            self._dashboard.begin(
                effective_num_steps, self._current_mesh_name, num_ellipsoids)
            MainWindow._show_analysis(self, "dashboard")

            self._btn_fit.setEnabled(False)
            self._btn_stop.setEnabled(True)
            self._opt_total_steps = max(1, effective_num_steps)
            if not self._api_batch_pipeline:
                self._progress_begin("Preparing …")
            self._status.showMessage(
                f"Optimization started ({method}, {num_ellipsoids} "
                f"ellipsoids, SDF: {sdf_name}) …"
            )
            # Start only after all callbacks and UI bookkeeping succeeded.  Any
            # synchronous exception before this line owns no live QThread.
            worker.start()
            zone_plan = getattr(self, "_detail_zone_plan", None)
            self._detail_zone_plan = None
            if zone_plan is not None:
                stage = detail_zone_stage.DetailZoneRun(self, zone_plan)
                stage.finished.connect(
                    lambda _merged: MainWindow._on_detail_zones_finished(self))
                self._detail_zone_stage = stage
                stage.start()
        except Exception:
            self._visual_timer.stop()
            if worker is not None and worker.isRunning():
                worker.request_stop()
                worker.wait()
            if self._opt_worker is worker:
                self._opt_worker = None
                self._opt_worker_generation = self._next_worker_generation()
            raise

    def stop_optimization(self) -> None:
        self._cancel_pending_pose_sdf()
        if self._opt_worker is not None and self._opt_worker.isRunning():
            self._opt_worker_generation = self._next_worker_generation()
            self._opt_cancel_requested = True
            if self._opt_cancel_message is None:
                self._opt_cancel_message = "Optimization stopped."
            self._visual_timer.stop()
            self._opt_worker.request_stop()
            self._opt_worker.wait()
            self._opt_worker = None
            self._run_tracker.finish_run()
            self._progress_end()
            self._btn_fit.setEnabled(self._last_mesh_result is not None)
            self._btn_stop.setEnabled(False)

    def _on_opt_step_visual(
            self,
            step: int,
            loss: float,
            centers: np.ndarray,
            radii: np.ndarray,
            rotations: np.ndarray,
            eps: np.ndarray | None = None,
    ) -> None:
        # Hot path — runs once per emitted step (can be ~40×/s at 800 steps/s).
        # Keep it cheap: only record state needed for correctness if the run ends
        # before the next timer tick, then stash the frame.  All heavy GUI work
        # happens in ``_flush_visual`` on the render timer.  (Bone Separation no
        # longer routes through here — it uses ``_on_batched_step``.)
        if self._api_job_id is not None and self._api_stage == "fit":
            primitive_type = getattr(self, "_api_primitive_type", "ellipsoid")
            try:
                output_eps = MainWindow._api_shape_exponents_array(
                    eps,
                    len(centers),
                    primitive_type=primitive_type,
                    allow_missing_ellipsoid=True,
                )
            except ValueError:
                # Preserve the bad/missing state so result construction fails
                # explicitly instead of publishing a silently rounded SQ.
                output_eps = None
            self._api_last = (centers, radii, rotations, output_eps)
            if (self._api_batch_pipeline
                    and not getattr(self, "_api_fit_existing", False)):
                # Base batch jobs retain their existing scalar-only path.
                return
        self._pending_visual = (int(step), float(loss),
                                centers, radii, rotations, eps)

    def _on_opt_step_status(self, step: int, loss: float) -> None:
        """Publish cheap scalar progress without copying GPU primitive arrays."""
        if not (self._api_job_id and self._api_stage == "fit"
                and self._api_batch_pipeline):
            return
        total = max(1, int(getattr(self, "_opt_total_steps", 0)))
        MainWindow._api_publish_progress(
            self, "fit", f"GPU fit {step + 1}/{total}",
            min(1.0, float(step + 1) / total),
            step=int(step + 1), total=total, loss=float(loss))

    def _flush_visual(self) -> None:
        """Render the latest stashed optimizer frame (driven by a GUI timer).

        Decouples the GUI refresh rate from the optimizer's step rate so a fast
        fit can't flood the event queue.  Also called once on finish to guarantee
        the final frame is shown.
        """
        pv = self._pending_visual
        if pv is None:
            return
        self._pending_visual = None
        step, loss, centers, radii, rotations, eps = pv

        # Route rendering through the active shape plugin (superquadrics use the
        # per-primitive eps array for the deformed mesh).
        primitive_type = getattr(self._shape, "id", "ellipsoid")
        render_shape = self._shape
        if (self._api_job_id is not None
                and self._api_stage in ("fit", "bonesep")):
            primitive_type = getattr(self, "_api_primitive_type", "ellipsoid")
            render_shape = self._shapes_by_id.get(primitive_type, self._shape)
        stage = getattr(self, "_detail_zone_stage", None)
        if stage is not None and stage.active:
            shown = stage.preview((centers, radii, rotations, eps))
            render_shape.render(self._viewer, *shown)
        else:
            render_shape.render(self._viewer, centers, radii, rotations, eps)
        self._viewer.tick_op_gizmos(step)
        self._lbl_ell_count.setText(f"Count: {len(centers)}")

        # Keep ellipsoids reference for rig assignment.
        self._ellipsoids = EllipsoidSet(device=self._device)
        self._ellipsoids.set_parameters(centers, radii, rotations)
        self._last_visual_shape = (
            None if eps is None else np.asarray(eps, dtype=np.float32).copy())
        if (self._api_job_id is None and self._rig_panel.bone_local is not None
                and not self._region_fit_active and self._bonesep_ctl is None
                and self._batched_worker is None):
            # A new population replaces its old bone assignments and morphs.
            self._rig_panel.set_bone_local(None)
            self._pose_correctives = None
            self._morph_driver = None
            self._morph_preview_timer.stop()
            MainWindow._sync_morph_curves(self)
        if primitive_type in ("ellipsoid", "superquadric"):
            self._fitted_primitive_type = primitive_type
            try:
                self._fitted_shape_exponents = self._api_shape_exponents_array(
                    eps,
                    len(centers),
                    primitive_type=primitive_type,
                    allow_missing_ellipsoid=True,
                )
            except ValueError:
                self._fitted_shape_exponents = None

        # Bone Separation (batched): the worker emits already-combined world
        # ellipsoids for ALL bones, and the controller drives both progress bars
        # + the status line.  So here we only render — skip the optimizer-specific
        # progress/status/API/dashboard bookkeeping below.
        if self._batched_worker is not None:
            if (self._bonesep_is_api and self._api_server is not None
                    and self._api_job_id is not None):
                self._api_server.registry.update(
                    self._api_job_id, step=step,
                    total=int(getattr(self, "_batched_total_steps", 0)),
                    loss=loss, count=int(len(centers)))
            return

        # Sequential Bone Separation: the per-bone OptimizationWorker drives the
        # render above; the controller owns the progress bars + status line, so
        # skip the global-fit progress/dashboard bookkeeping below (the dashboard
        # is never begin()-ed for bone separation → would divide by zero).  Guard
        # on the controller being live so the gaps BETWEEN bones (when no region
        # worker is active) are covered too, not just ``_region_fit_active``.
        if self._region_fit_active or self._bonesep_ctl is not None:
            if (self._bonesep_is_api and self._api_server is not None
                    and self._api_job_id is not None):
                self._api_server.registry.update(
                    self._api_job_id, step=step, loss=loss,
                    count=int(len(centers)))
            return

        # Training progress in the status-bar progress bar (step / total).
        phase = getattr(self, "_opt_phase", "global")
        total = getattr(self, "_opt_total_steps", 0)
        if total > 0:
            self._progress_set(min(1.0, step / total) * 100,
                               f"Optimizing [{phase.upper()}] · step {step}/{total}")

        if phase != "local":
            self._status.showMessage(
                f"Optimizing [{phase.upper()}] … step {step}/{total}  loss={loss:.6f}")

        # Mirror live progress into the active API job (Debug-mode polling).
        if (self._api_job_id is not None and self._api_stage == "fit"
                and self._api_server is not None):
            fields = {
                "step": step,
                "total": total,
                "loss": loss,
                "count": int(len(centers)),
            }
            if self._api_live_preview_due(step):
                try:
                    fields["preview"] = self._api_build_world_preview_payload(
                        centers, radii, rotations, eps)
                except Exception as e:
                    print(f"[API] live preview skipped: {e}")
            self._api_server.registry.update(self._api_job_id, **fields)

        # Feed loss to the run tracker + dashboard only during the global phase:
        # local-fit emits all carry the same global step number and would pollute
        # the curve.  Local loss is tracked in its own dashboard card instead.
        if phase == "local":
            self._dashboard.record_local_loss(loss)
        else:
            self._run_tracker.record_step(step, loss)
            self._dashboard.record(step, loss, len(centers), radii)

    def _on_opt_local_progress(self, current: int, total: int) -> None:
        """Live feedback during an isolated local fit (SuperFit child fitting)."""
        self._dashboard.record_local_progress(current, total)
        if self._progress_label.isVisible():
            self._progress_msg = f"Optimizing [LOCAL] · fit {current}/{total}"
            self._update_progress_label(self._sdf_progress.value())
        self._status.showMessage(
            f"Optimizing [LOCAL] … local fit {current}/{total}")

    def _on_opt_prep_progress(self, frac: float, label: str) -> None:
        """Show pre-training setup (symmetry/thickness/buffers/sampler) on the bar.

        For large SDFs this host-side preprocessing runs for a while before the
        first optimisation step; map it onto the bar so it is not dead time.
        """
        if self._api_job_id and self._api_batch_pipeline:
            MainWindow._api_publish_progress(
                self, "fit_setup", label, frac)
        else:
            self._progress_set(float(frac) * 100.0, f"Preparing · {label}")

    def _on_opt_phase_changed(self, phase: str) -> None:
        """Track whether a global (Adam) or local (SuperFit) fit is running."""
        self._opt_phase = phase
        self._dashboard.set_phase(phase)
        self._status.showMessage(
            f"Optimizing [{phase.upper()}] … "
            + ("isolated local fit of new ellipsoids"
               if phase == "local" else "global optimisation"))

    def _on_opt_maintenance_done(
            self, step: int, n_before: int, changed: int, appended: int) -> None:
        """Show the latest SuperFit/maintenance action on the dashboard."""
        self._dashboard.record_maintenance(step, changed, appended)

    def _on_opt_op_events(self, step: int, events) -> None:
        """Mark where SuperFit just acted (merge/split/spawn/fuse/delete).

        Each marker is a colour-coded box in the 3-D view that fades over the
        next 50 steps; toggle the whole layer with the "Operations" checkbox.
        """
        self._viewer.add_op_gizmos(step, events)

    def _on_opt_analysis_regions(self, step: int, regions) -> None:
        """Show the current densify analysis (over/under/bridging) as
        transparent spheres; toggle with the "Analysis" checkbox."""
        self._viewer.set_analysis_regions(regions)

    def _on_opt_ellipsoid_metrics(self, step: int, metrics) -> None:
        """Color source for the viewport's per-ellipsoid metric heatmaps."""
        self._viewer.set_ellipsoid_metrics(metrics)

    def _on_view_ellipsoid_metric_changed(self, metric: str) -> None:
        """Tell the active optimizer which heatmap metric needs fresh values."""
        self._active_ellipsoid_metric = metric or "default"
        for worker in (self._opt_worker, self._region_fit_worker):
            if worker is not None:
                try:
                    worker.set_live_metric(self._active_ellipsoid_metric)
                except Exception:
                    pass
        # Switching to Default should immediately restore the normal material.
        if self._active_ellipsoid_metric == "default":
            self._viewer.clear_ellipsoid_metrics()

    def _on_opt_region_changed(self, box) -> None:
        """Mark (or clear) the high-res region boxes currently being optimised.

        ``box`` is None (clear), a list of ``(aabb_min, aabb_max)`` boxes (the
        combined local fit emits one small box per optimised region), or a single
        ``(aabb_min, aabb_max)`` pair (legacy single-region path).
        """
        if box is None:
            self._viewer.clear_region_box()
            self._dashboard.record_local_regions(0)
        elif isinstance(box, list):
            self._viewer.show_region_boxes(box)
            self._dashboard.record_local_regions(len(box))
        else:
            aabb_min, aabb_max = box
            self._viewer.show_region_box(aabb_min, aabb_max)
            self._dashboard.record_local_regions(1)

    def _on_opt_step_sdf(
            self,
            step: int,
            loss: float,
            ell_grid: np.ndarray,
            ur_points: np.ndarray,
            ur_values: np.ndarray,
    ) -> None:
        # The old per-step ellipsoid grid is no longer displayed; the Slice
        # panel computes its color-coded fit error from the live primitives.
        return

    def _on_opt_finished(self) -> None:
        worker = self._opt_worker
        worker_error = getattr(worker, "error_message", None)
        canceled = (
            self._opt_cancel_requested
            or self._api_stage == "canceled"
        )
        self._opt_cancel_requested = False
        # Stop the GUI refresh timer and flush the last pending frame so the
        # finished result is always shown at full fidelity (the timer may have
        # skipped the final step).
        self._visual_timer.stop()
        self._flush_visual()
        if canceled:
            msg = self._opt_cancel_message or "Optimization stopped."
            self._opt_cancel_message = None
            self._status.showMessage(msg)
        else:
            self._status.showMessage("Optimization finished.")
        if (self._api_job_id is not None and self._api_stage == "fit"
                and worker is not None
                and worker.optimized_parameter_result is not None):
            self._api_local_last = tuple(
                np.asarray(value, dtype=np.float32).copy()
                for value in worker.optimized_parameter_result
            )
        if (self._api_job_id is not None and self._api_stage == "fit"
                and not self._api_fit_existing
                and worker is not None):
            self._api_symmetry = worker.symmetry_metadata()
        self._run_tracker.finish_run()
        self._dashboard.finish()
        self._opt_worker = None
        self._viewer.clear_region_box()
        self._viewer.clear_op_gizmos()
        self._viewer.clear_analysis_regions()
        if not self._api_batch_pipeline:
            self._progress_end()
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)

        if canceled:
            stage = getattr(self, "_detail_zone_stage", None)
            self._detail_zone_stage = None
            if stage is not None:
                stage.cancel()
            if (self._pending_pose_corrective_after_base_fit
                    or getattr(self, "_pending_base_assign_after_fit", False)):
                self._pending_pose_corrective_after_base_fit = False
                self._pending_base_assign_after_fit = False
                self._rig_panel.set_auto_pipeline_running(False)
            return

        if worker_error:
            stage = getattr(self, "_detail_zone_stage", None)
            self._detail_zone_stage = None
            if stage is not None:
                stage.cancel()
            if (self._pending_pose_corrective_after_base_fit
                    or getattr(self, "_pending_base_assign_after_fit", False)):
                self._pending_pose_corrective_after_base_fit = False
                self._pending_base_assign_after_fit = False
                self._rig_panel.set_auto_pipeline_running(False)
            message = f"Optimization failed: {worker_error}"
            if self._api_job_id is not None and self._api_stage == "fit":
                self._api_fail(self._api_job_id, message)
            else:
                self._status.showMessage(message)
            return

        stage = getattr(self, "_detail_zone_stage", None)
        if stage is not None and self._api_job_id is None:
            # Zones were fitted in parallel; merge once all of them are done.
            stage.on_global_finished()
            return
        MainWindow._finish_full_fit_followups(self)

    def _on_detail_zones_finished(self) -> None:
        """Zones merged (or skipped): continue exactly like a finished fit."""
        self._detail_zone_stage = None
        self._btn_fit.setEnabled(self._last_mesh_result is not None)
        self._btn_stop.setEnabled(False)
        MainWindow._finish_full_fit_followups(self)

    def _finish_full_fit_followups(self) -> None:
        """Bone assignment / morph fitting / API publishing after a full fit."""
        assign_base = getattr(self, "_pending_base_assign_after_fit", False)
        self._pending_base_assign_after_fit = False
        if self._pending_pose_corrective_after_base_fit:
            self._pending_pose_corrective_after_base_fit = False
            self._rig_panel.set_auto_pipeline_running(False)
            if self._api_job_id is None and self._ensure_pose_corrective_base():
                MainWindow._start_morph_stage(self)
                return
        elif assign_base:
            self._rig_panel.set_auto_pipeline_running(False)
            if self._api_job_id is None and self._ensure_pose_corrective_base():
                step = ("2 · Fit Joint Functions"
                        if getattr(self._rig_panel, "morph_method", "keys") == "direct"
                        else "2 · Fit Morph Poses")
                self._status.showMessage(
                    f"Base pose fitted: {self._rig_panel.bone_local.num_ellipsoids} "
                    f"primitives assigned to bones. Next: {step}.")

        # (Bone Separation no longer runs through the OptimizationWorker, so there
        # is nothing to bank here — it finishes via ``_on_batched_finished``.)

        # If this fit was driven over the API, assemble and publish the result.
        if self._api_job_id is not None and self._api_stage == "fit":
            self._api_finish_fit()

    # ── Unity / HTTP API ───────────────────────────────────────────────────

    def start_api_server(self, host: str = "127.0.0.1",
                         port: int = 8765) -> None:
        """Start the embedded HTTP API and route fit requests to this window.

        Fit requests arrive on a background HTTP thread and are delivered here
        via a queued signal, so the orchestration below runs on the GUI thread
        and the fit renders in the normal viewport.
        """
        if self._api_server is not None:
            return
        self._api_server = ApiServer(host=host, port=port)
        self._api_server.bridge.fit_requested.connect(
            self._api_on_fit_requested, QtCore.Qt.QueuedConnection)
        self._api_server.bridge.cancel_requested.connect(
            self._api_on_cancel_requested, QtCore.Qt.QueuedConnection)
        try:
            self._api_server.start()
        except OSError as e:
            self._api_server = None
            self._status.showMessage(
                f"Unity/API server not started on {host}:{port}: {e}")
            print(f"[API] failed to start on http://{host}:{port}: {e}")
            return
        self._status.showMessage(
            f"Unity/API server listening on http://{host}:{port}")

    def _api_reset(self) -> None:
        """Clear all per-job API state so the next request starts clean."""
        if self._api_batch_pipeline:
            self._progress_end()
        self._api_job_id = None
        self._api_stage = None
        self._api_options = None
        self._api_last = None
        self._api_local_last = None
        self._api_symmetry = None
        self._api_fit_existing = False
        self._api_initial_ellipsoids = None
        self._api_initial_ellipsoid_meta = None
        self._api_primitive_type = "ellipsoid"
        self._api_shape_fit_kwargs = {"primitive_shape": "ellipsoid"}
        self._api_train_correctives = False
        self._api_pose_corrective_source = None
        self._api_pending_base_result = None
        self._api_batch_pipeline = False
        self._api_batch_id = None
        self._api_pose_index = None
        self._api_preview_last_step = -1
        self._api_preview_last_time = 0.0
        self._api_progress_last_time = 0.0
        self._api_progress_stage = None
        self._api_verts = None
        self._api_rig = None
        self._api_rig_validation = None
        self._api_base_pose = None
        self._api_unity_pose_frames = False

    def _api_fail(self, job_id: str, msg: str) -> None:
        owns_gui_job = self._api_job_id in (None, job_id)
        if self._api_server is not None:
            registry = self._api_server.registry
            if registry.is_cancel_requested(job_id):
                registry.complete_cancel(job_id)
            else:
                registry.update(job_id, state="error", error=msg)
        if not owns_gui_job:
            return
        self._sdf_finalize_active = False
        self._sdf_finalize_generation = self._next_worker_generation()
        self._status.showMessage(f"API job failed: {msg}")
        if self._bonesep_ctl is not None:
            self._bonesep_ctl.cancel()
        self._bonesep_ctl = None
        self._batched_worker = None
        self._api_reset()

    def _api_on_cancel_requested(self, job_id: str) -> None:
        """GUI-thread slot that turns an HTTP cancel request into a real stop."""
        if self._api_server is None:
            return
        status = self._api_server.registry.status_dict(job_id)
        if status is None or status.get("state") != "canceling":
            return

        # The cancel may win the race before ``fit_requested`` is delivered, or
        # after a natural completion callback has already reset the GUI state.
        # In either case this job owns no worker and can complete immediately.
        if self._api_job_id != job_id:
            self._api_server.registry.complete_cancel(job_id)
            self._status.showMessage(f"API job {job_id[:8]} canceled.")
            return

        self._cancel_active_work(
            api_job_id=job_id,
            api_reason="canceled by API client",
        )

    @staticmethod
    def _normalize_quat_np(q) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float64).reshape(4)
        n = float(np.linalg.norm(arr))
        if not np.isfinite(n) or n <= 1.0e-12:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return (arr / n).astype(np.float32)

    @staticmethod
    def _api_canonical_primitive_type(
        value,
        *,
        default: str | None = "ellipsoid",
        field: str = "primitive_type",
    ) -> str | None:
        """Validate the two primitive kinds supported by the Unity protocol."""
        if value is None:
            return default
        kind = str(value).strip().lower()
        if kind not in ("ellipsoid", "superquadric"):
            if kind == "bent_superquadric":
                raise ValueError(
                    f"{field}='bent_superquadric' is not supported by the "
                    "Unity API; only ellipsoid and superquadric are available")
            raise ValueError(
                f"{field} must be 'ellipsoid' or 'superquadric', got {value!r}")
        return kind

    @staticmethod
    def _api_shape_exponents_array(
        value,
        count: int,
        *,
        primitive_type: str,
        field: str = "shape_exponents",
        allow_missing_ellipsoid: bool = True,
    ) -> np.ndarray:
        """Return a finite protocol ``(N,2)`` epsilon array."""
        n = int(count)
        kind = MainWindow._api_canonical_primitive_type(
            primitive_type, field="primitive_type")
        if value is None:
            if kind == "superquadric" or not allow_missing_ellipsoid:
                raise ValueError(f"{field} is required for superquadric primitives")
            return np.ones((n, 2), dtype=np.float32)
        arr = np.asarray(value, dtype=np.float32)
        if n == 1 and arr.shape == (2,):
            arr = arr.reshape(1, 2)
        if arr.shape != (n, 2):
            raise ValueError(f"{field} must have shape ({n}, 2), got {arr.shape}")
        if (not np.isfinite(arr).all()
                or np.any(arr < 0.1) or np.any(arr > 2.0)):
            raise ValueError(f"{field} values must be finite and inside [0.1, 2.0]")
        if kind == "ellipsoid":
            if not np.allclose(arr, 1.0, rtol=0.0, atol=1.0e-6):
                raise ValueError("ellipsoid shape_exponents must be [1, 1]")
            return np.ones((n, 2), dtype=np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _api_fit_steps_from_options(options: dict) -> int | None:
        """Validate an optional, per-request optimizer iteration budget."""
        present = [key for key in ("num_steps", "numSteps") if key in options]
        if not present:
            return None
        values = [options[key] for key in present]
        if any(type(value) is not int or not 1 <= value <= 1_000_000
               for value in values):
            raise ValueError(
                "options.num_steps must be an integer inside [1, 1000000]")
        if len(values) == 2 and values[0] != values[1]:
            raise ValueError("options.num_steps and options.numSteps disagree")
        return values[0]

    @staticmethod
    def _pose_fit_trust_options(settings: dict | None) -> dict[str, float]:
        """Trust-region factors for pose refits, from the Settings dialog.

        Native pose correctives receive these keys through
        ``_optimizer_settings``; /fit-pose builds its parameter options by hand
        and uses this helper so both paths honour the same settings.
        """
        settings = settings or {}
        defaults = app_settings.defaults()
        out = {}
        for key in ("parameter_center_trust_radius_factor",
                    "parameter_radii_trust_factor"):
            value = float(settings.get(key, defaults[key]))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"settings.{key} must be a finite number >= 0")
            out[key] = value
        return out

    @staticmethod
    def _api_pose_fit_transform_flags(
        settings: dict | None,
        options: dict | None,
    ) -> dict[str, bool]:
        """Resolve which primitive parameters a pose refit may optimize.

        Persisted Settings supply the defaults.  Optional per-request values
        override them so a Unity batch can freeze its own choices for a run.
        These flags apply to native pose correctives and fixed-population
        ``/fit-pose`` jobs; the initial base fit remains unrestricted.
        """
        settings = settings or {}
        options = options or {}
        mapping = (
            ("pose_fit_position", "optimize_centers"),
            ("pose_fit_rotation", "optimize_rotations"),
            ("pose_fit_scale", "optimize_radii"),
            ("pose_fit_exponents", "optimize_shape_exponents"),
        )
        resolved = {}
        for option_name, worker_name in mapping:
            from_request = option_name in options
            value = (options[option_name] if from_request
                     else settings.get(option_name, True))
            if type(value) is not bool:
                source = "options" if from_request else "settings"
                raise ValueError(f"{source}.{option_name} must be a boolean")
            resolved[worker_name] = value
        return resolved

    @staticmethod
    def _api_resolve_primitive_request(
        payload: dict,
        options: dict,
    ) -> tuple[str, dict]:
        """Resolve and freeze API shape options independently of the GUI."""
        top_raw = payload.get("primitive_type", payload.get("primitiveType"))
        option_raw = options.get("primitive_shape", options.get("primitiveShape"))
        top_kind = MainWindow._api_canonical_primitive_type(
            top_raw, default=None, field="primitive_type")
        option_kind = MainWindow._api_canonical_primitive_type(
            option_raw, default=None, field="options.primitive_shape")
        if top_kind is not None and option_kind is not None \
                and top_kind != option_kind:
            raise ValueError(
                "primitive_type and options.primitive_shape disagree "
                f"({top_kind!r} != {option_kind!r})")
        kind = top_kind or option_kind or "ellipsoid"

        def _number(name: str, camel: str, default: float, lo: float, hi: float):
            raw = options.get(name, options.get(camel, default))
            try:
                number = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"options.{name} must be a number") from exc
            if not np.isfinite(number) or number < lo or number > hi:
                raise ValueError(
                    f"options.{name} must be finite and inside [{lo}, {hi}]")
            return number

        kwargs: dict = {"primitive_shape": kind}
        if kind == "superquadric":
            mode = str(options.get(
                "sq_eps_mode", options.get("sqEpsMode", "per_primitive")
            )).strip().lower()
            if mode not in ("fixed", "shared", "per_primitive"):
                raise ValueError(
                    "options.sq_eps_mode must be 'fixed', 'shared' or "
                    "'per_primitive'")
            kwargs.update({
                "sq_eps1": _number("sq_eps1", "sqEps1", 1.0, 0.1, 2.0),
                "sq_eps2": _number("sq_eps2", "sqEps2", 1.0, 0.1, 2.0),
                "sq_eps_mode": mode,
                "sq_unlock_frac": _number(
                    "sq_unlock_frac", "sqUnlockFrac", 0.05, 0.0, 1.0),
            })
        return kind, kwargs

    def _current_fitted_primitive_state(
        self,
        count: int,
    ) -> tuple[str, np.ndarray]:
        """Shape metadata accompanying the current center/radius/rotation set."""
        if self._api_job_id is not None:
            kind = getattr(self, "_api_primitive_type", "ellipsoid")
            eps = None
            api_last = getattr(self, "_api_last", None)
            if api_last is not None and len(api_last) >= 4:
                eps = api_last[3]
        else:
            kind = getattr(self, "_fitted_primitive_type", "ellipsoid")
            eps = getattr(self, "_fitted_shape_exponents", None)
        kind = self._api_canonical_primitive_type(kind)
        eps = self._api_shape_exponents_array(
            eps,
            count,
            primitive_type=kind,
            allow_missing_ellipsoid=True,
        )
        return kind, eps

    def _api_parse_initial_ellipsoids(self, payload: dict, transform):
        """Parse Unity-posted primitives and map them into normalized mesh space."""
        entries = list(payload.get("ellipsoids") or [])
        if not entries:
            raise ValueError("fit-pose requires at least one ellipsoid")
        expected_type = self._api_canonical_primitive_type(
            getattr(self, "_api_primitive_type", "ellipsoid"))

        rig = payload.get("rig") or {}
        rig_bones = list(rig.get("bones") or [])
        bone_name_to_index = {
            str(b.get("name") or ""): int(i)
            for i, b in enumerate(rig_bones)
            if str(b.get("name") or "")
        }
        bone_world: dict[str, np.ndarray] = {}
        bone_rot: dict[str, np.ndarray] = {}
        for b in rig_bones:
            name = str(b.get("name") or "")
            raw = b.get("currentMatrix") or b.get("matrix")
            if not name or raw is None:
                continue
            try:
                m = np.asarray(raw, dtype=np.float64).reshape(4, 4)
                bone_world[name] = m
                bone_rot[name] = quat_from_matrix(m)
            except Exception:
                continue

        centers: list[np.ndarray] = []
        radii: list[np.ndarray] = []
        rotations: list[np.ndarray] = []
        shape_exponents: list[np.ndarray] = []
        metadata: list[dict] = []
        seen_ids: set[int] = set()
        scale = float(transform.scale)
        center_offset = np.asarray(transform.center, dtype=np.float64)

        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"ellipsoids[{i}] must be an object")
            raw_id = entry.get("id", i)
            if isinstance(raw_id, bool):
                raise ValueError(f"ellipsoids[{i}].id must be a non-negative integer")
            try:
                entry_id = int(raw_id)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"ellipsoids[{i}].id must be a non-negative integer") from exc
            if (isinstance(raw_id, (float, np.floating))
                    and (not np.isfinite(raw_id) or float(raw_id) != entry_id)):
                raise ValueError(f"ellipsoids[{i}].id must be a non-negative integer")
            if entry_id < 0:
                raise ValueError(f"ellipsoids[{i}].id must be a non-negative integer")
            if entry_id in seen_ids:
                raise ValueError(f"duplicate primitive id {entry_id}")
            seen_ids.add(entry_id)

            # Missing per-entry metadata is the v1-v3 ellipsoid contract.  An
            # SQ request therefore has to opt in both at the top level and for
            # every fixed-ID entry; this prevents an accidental shape fallback.
            entry_type = self._api_canonical_primitive_type(
                entry.get("primitive_type", entry.get("primitiveType")),
                field=f"ellipsoids[{i}].primitive_type",
            )
            if entry_type != expected_type:
                raise ValueError(
                    f"ellipsoids[{i}].primitive_type {entry_type!r} does not "
                    f"match request primitive_type {expected_type!r}")
            raw_shape = entry.get("shape_exponents")
            raw_eps = entry.get("eps")
            if raw_shape is not None and raw_eps is not None:
                shape_value = self._api_shape_exponents_array(
                    raw_shape, 1, primitive_type=entry_type,
                    field=f"ellipsoids[{i}].shape_exponents")
                eps_value = self._api_shape_exponents_array(
                    raw_eps, 1, primitive_type=entry_type,
                    field=f"ellipsoids[{i}].eps")
                if not np.allclose(shape_value, eps_value, atol=1.0e-6):
                    raise ValueError(
                        f"ellipsoids[{i}].shape_exponents and eps disagree")
                entry_eps = shape_value[0]
            else:
                entry_eps = self._api_shape_exponents_array(
                    raw_shape if raw_shape is not None else raw_eps,
                    1,
                    primitive_type=entry_type,
                    field=f"ellipsoids[{i}].shape_exponents",
                    allow_missing_ellipsoid=True,
                )[0]
            entry_name = str(entry.get("name") or "")
            bone_name = str(entry.get("bone") or "")
            try:
                bone_index = int(
                    entry.get("bone_index", entry.get("boneIndex", -1)))
            except Exception:
                bone_index = -1
            if bone_index < 0 and bone_name in bone_name_to_index:
                bone_index = bone_name_to_index[bone_name]

            raw_local_center = (
                entry.get("local_center")
                or entry.get("localCenter")
            )
            raw_local_rotation = (
                entry.get("local_rotation")
                or entry.get("localRotation")
            )

            raw_center = (
                entry.get("center")
                or entry.get("world_center")
                or entry.get("worldCenter")
            )
            raw_rot = (
                entry.get("rotation")
                or entry.get("world_rotation")
                or entry.get("worldRotation")
            )
            if raw_center is None:
                if raw_local_center is None or bone_name not in bone_world:
                    raise ValueError(
                        f"ellipsoids[{i}] needs center or bone-local center with rig bone")
                local = np.asarray(raw_local_center, dtype=np.float64).reshape(3)
                raw_center = (
                    bone_world[bone_name]
                    @ np.array([local[0], local[1], local[2], 1.0], dtype=np.float64)
                )[:3]
                if raw_rot is None and raw_local_rotation is not None:
                    raw_rot = quat_multiply(
                        bone_rot[bone_name],
                        self._normalize_quat_np(raw_local_rotation),
                    )

            if raw_rot is None:
                raw_rot = [0.0, 0.0, 0.0, 1.0]

            raw_radii = entry.get("radii")
            if raw_radii is None:
                raise ValueError(f"ellipsoids[{i}] needs radii")

            c = np.asarray(raw_center, dtype=np.float64).reshape(3)
            r = np.asarray(raw_radii, dtype=np.float64).reshape(3)
            if not np.isfinite(c).all() or not np.isfinite(r).all():
                raise ValueError(f"ellipsoids[{i}] contains non-finite values")
            if np.any(r <= 0.0):
                raise ValueError(f"ellipsoids[{i}] radii must be positive")

            centers.append(((c - center_offset) * scale).astype(np.float32))
            radii.append((r * scale).astype(np.float32))
            rotations.append(self._normalize_quat_np(raw_rot))
            shape_exponents.append(entry_eps.astype(np.float32))
            attachment_indices = list(
                entry.get("attachment_bone_indices")
                or entry.get("attachmentBoneIndices")
                or [])
            attachment_names = list(
                entry.get("attachment_bones")
                or entry.get("attachmentBones")
                or [])
            attachment_weights = np.asarray(
                entry.get("attachment_weights")
                or entry.get("attachmentWeights")
                or [], dtype=np.float32).reshape(-1)
            attachment_count = max(
                len(attachment_indices), len(attachment_names),
                len(attachment_weights))
            if attachment_count <= 0:
                attachment_indices = [bone_index]
                attachment_names = [bone_name]
                attachment_weights = np.array([1.0], dtype=np.float32)
                attachment_count = 1
            resolved_indices: list[int] = []
            resolved_names: list[str] = []
            resolved_weights: list[float] = []
            for slot in range(attachment_count):
                try:
                    attachment_index = int(attachment_indices[slot]) \
                        if slot < len(attachment_indices) else -1
                except Exception:
                    attachment_index = -1
                attachment_name = str(attachment_names[slot]) \
                    if slot < len(attachment_names) else ""
                if attachment_index < 0 and attachment_name in bone_name_to_index:
                    attachment_index = bone_name_to_index[attachment_name]
                if (not attachment_name and 0 <= attachment_index < len(rig_bones)):
                    attachment_name = str(
                        rig_bones[attachment_index].get("name") or "")
                weight = float(attachment_weights[slot]) \
                    if slot < len(attachment_weights) else 0.0
                if attachment_index < 0 or attachment_index >= len(rig_bones) \
                        or not np.isfinite(weight) or weight <= 0.0:
                    continue
                resolved_indices.append(attachment_index)
                resolved_names.append(attachment_name)
                resolved_weights.append(weight)
            if not resolved_indices:
                if bone_index < 0 or bone_index >= len(rig_bones):
                    raise ValueError(
                        f"ellipsoids[{i}] has no valid attachment bone")
                resolved_indices = [bone_index]
                resolved_names = [bone_name]
                resolved_weights = [1.0]
            weight_array = np.asarray(resolved_weights, dtype=np.float32)
            weight_array /= max(float(np.sum(weight_array)), 1.0e-8)

            reference_positions = entry.get("attachment_reference_positions")
            reference_rotations = entry.get("attachment_reference_rotations")
            metadata.append({
                "id": entry_id,
                "name": entry_name,
                "bone": bone_name,
                "bone_index": bone_index,
                "local_center": None if raw_local_center is None else (
                    np.asarray(raw_local_center, dtype=np.float32).reshape(3) * scale),
                "local_rotation": None if raw_local_rotation is None else (
                    self._normalize_quat_np(raw_local_rotation)),
                "local_radii": (r * scale).astype(np.float32),
                "attachment_bone_indices": resolved_indices,
                "attachment_bones": resolved_names,
                "attachment_weights": weight_array,
                "attachment_reference_positions": reference_positions,
                "attachment_reference_rotations": reference_rotations,
                "primitive_type": entry_type,
                "shape_exponents": entry_eps.astype(np.float32),
            })

        return (
            np.ascontiguousarray(np.vstack(centers), dtype=np.float32),
            np.ascontiguousarray(np.vstack(radii), dtype=np.float32),
            np.ascontiguousarray(np.vstack(rotations), dtype=np.float32),
            np.ascontiguousarray(np.vstack(shape_exponents), dtype=np.float32),
            metadata,
        )

    def _api_existing_local_parameterization(self):
        """Build the fixed current-pose map for a fit-pose request."""
        meta = list(self._api_initial_ellipsoid_meta or [])
        rig = self._api_rig or {}
        bones = list(rig.get("bones") or [])
        if not meta or not bones or any(
                entry.get("local_center") is None
                or entry.get("local_rotation") is None
                for entry in meta):
            return None

        transform = self._api_norm
        scale = float(transform.scale)
        center_offset = np.asarray(transform.center, dtype=np.float64)
        bone_count = len(bones)
        reference_positions = np.zeros((bone_count, 3), dtype=np.float32)
        reference_rotations = np.zeros((bone_count, 4), dtype=np.float32)
        current_positions = np.zeros((bone_count, 3), dtype=np.float32)
        current_rotations = np.zeros((bone_count, 4), dtype=np.float32)
        reference_matrices = np.zeros((bone_count, 4, 4), dtype=np.float64)
        current_matrices = np.zeros((bone_count, 4, 4), dtype=np.float64)
        identity = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        for i, bone in enumerate(bones):
            raw_reference = bone.get("matrix") or bone.get("currentMatrix")
            raw_current = bone.get("currentMatrix") or raw_reference
            if raw_reference is None or raw_current is None:
                return None
            reference_matrix = np.asarray(
                raw_reference, dtype=np.float64).reshape(4, 4)
            current_matrix = np.asarray(raw_current, dtype=np.float64).reshape(4, 4)
            reference_positions[i] = (
                (reference_matrix[:3, 3] - center_offset) * scale)
            current_positions[i] = (
                (current_matrix[:3, 3] - center_offset) * scale)
            reference_rotations[i] = self._normalize_quat_np(
                quat_from_matrix(reference_matrix))
            current_rotations[i] = self._normalize_quat_np(
                quat_from_matrix(current_matrix))
            reference_matrices[i] = reference_matrix
            current_matrices[i] = current_matrix
            reference_matrices[i, :3, 3] = reference_positions[i]
            current_matrices[i, :3, 3] = current_positions[i]

        correction = np.asarray(
            (rig.get("_ellipsdf_space_correction") or {}).get(
                "translation", [0.0, 0.0, 0.0]),
            dtype=np.float64).reshape(3)
        max_attachments = max(
            len(entry.get("attachment_bone_indices") or [])
            for entry in meta)
        max_attachments = max(1, int(max_attachments))
        attachment_joints = np.full(
            (len(meta), max_attachments), -1, dtype=np.int32)
        attachment_weights = np.zeros(
            (len(meta), max_attachments), dtype=np.float32)
        assignments = np.zeros(len(meta), dtype=np.int32)

        for i, entry in enumerate(meta):
            primary = int(entry.get("bone_index", -1))
            if primary < 0 or primary >= bone_count:
                return None
            assignments[i] = primary
            indices = list(entry.get("attachment_bone_indices") or [primary])
            raw_weights = entry.get("attachment_weights")
            if raw_weights is None or len(raw_weights) == 0:
                raw_weights = [1.0]
            weights = np.asarray(
                raw_weights,
                dtype=np.float32).reshape(-1)
            count = min(len(indices), len(weights), max_attachments)
            attachment_joints[i, :count] = np.asarray(
                indices[:count], dtype=np.int32)
            attachment_weights[i, :count] = weights[:count]

            raw_positions = entry.get("attachment_reference_positions")
            raw_rotations = entry.get("attachment_reference_rotations")
            if raw_positions is None or raw_rotations is None:
                continue
            try:
                positions = np.asarray(raw_positions, dtype=np.float64).reshape(-1, 3)
                rotations = np.asarray(raw_rotations, dtype=np.float64).reshape(-1, 4)
            except Exception:
                continue
            for slot in range(min(count, len(positions), len(rotations))):
                joint = int(indices[slot])
                if joint < 0 or joint >= bone_count:
                    continue
                raw_q = np.asarray(rotations[slot], dtype=np.float64)
                if (not np.isfinite(positions[slot]).all()
                        or not np.isfinite(raw_q).all()
                        or np.linalg.norm(raw_q) < 0.5):
                    continue
                q = self._normalize_quat_np(raw_q)
                old_rotation_matrix = mat4_compose(
                    np.zeros(3),
                    reference_rotations[joint],
                    np.ones(3),
                )[:3, :3]
                preserved_stretch = (
                    old_rotation_matrix.T @ reference_matrices[joint, :3, :3]
                )
                new_rotation_matrix = mat4_compose(
                    np.zeros(3), q, np.ones(3),
                )[:3, :3]
                reference_positions[joint] = (
                    (positions[slot] + correction - center_offset) * scale)
                reference_rotations[joint] = q
                reference_matrices[joint, :3, :3] = (
                    new_rotation_matrix @ preserved_stretch)
                reference_matrices[joint, :3, 3] = reference_positions[joint]

        local = BoneLocalEllipsoids(
            local_centers=np.ascontiguousarray(np.vstack([
                entry["local_center"] for entry in meta
            ]), dtype=np.float32),
            local_radii=np.ascontiguousarray(np.vstack([
                entry["local_radii"] for entry in meta
            ]), dtype=np.float32),
            local_rotations=np.ascontiguousarray(np.vstack([
                entry.get("local_rotation", identity) for entry in meta
            ]), dtype=np.float32),
            bone_assignments=assignments,
            attachment_joints=attachment_joints,
            attachment_weights=attachment_weights,
            primitive_type=getattr(self, "_api_primitive_type", "ellipsoid"),
            shape_exponents=np.ascontiguousarray(np.vstack([
                entry.get("shape_exponents", [1.0, 1.0]) for entry in meta
            ]), dtype=np.float32),
        )
        linear, offset, rotation_prefix = attachment_parameter_transform(
            local,
            reference_positions,
            reference_rotations,
            current_positions,
            current_rotations,
            bind_transforms=reference_matrices,
            pose_transforms=current_matrices,
        )
        return local, linear, offset, rotation_prefix

    def _api_has_local_work_in_flight(self) -> bool:
        """Whether GUI-owned compute must finish before an API job may mutate it."""
        return any((
            self._sdf_worker is not None,
            getattr(self, "_sdf_finalize_active", False),
            getattr(self, "_pending_systematic_after_sdf", None) is not None,
            getattr(self, "_pending_pose_corrective_after_base_fit", False),
            getattr(self, "_pending_base_assign_after_fit", False),
            getattr(getattr(self, "_rig_panel", None), "_pose_training_running", False),
            self._opt_worker is not None,
            self._pose_corrective_worker is not None,
            self._region_sdf_worker is not None,
            self._region_fit_worker is not None,
            self._batched_worker is not None,
            self._bonesep_ctl is not None,
            self._region_fit_active,
            getattr(self, "_detail_zone_stage", None) is not None,
        ))

    def _api_on_fit_requested(self, job_id: str) -> None:
        """GUI-thread slot: ingest the posted mesh and kick off SDF compute.

        The fit itself is started in ``_on_sdf_done`` once the grid is ready;
        the result is assembled in ``_on_opt_finished``.
        """
        try:
            self._api_on_fit_requested_impl(job_id)
        except Exception as exc:
            if self._api_job_id in (None, job_id):
                self._api_fail(job_id, f"fit request start failed: {exc}")

    def _api_publish_progress(
        self, stage: str, detail: str, progress: float = 0.0, **fields
    ) -> None:
        """Forward phase progress to the HTTP job and the Python status line."""
        job_id = getattr(self, "_api_job_id", None)
        server = getattr(self, "_api_server", None)
        if not job_id or server is None:
            return
        now = time.monotonic()
        last = getattr(self, "_api_progress_last_time", 0.0)
        previous_stage = getattr(self, "_api_progress_stage", None)
        if stage == previous_stage and now - last < 0.2:
            return
        self._api_progress_last_time = now
        self._api_progress_stage = stage
        server.registry.update(
            job_id, stage=stage, detail=str(detail),
            stage_progress=max(0.0, min(1.0, float(progress))), **fields)
        if getattr(self, "_api_batch_pipeline", False):
            spans = {
                "ingest": (0.0, 8.0),
                "sdf": (8.0, 55.0),
                "fit_setup": (55.0, 65.0),
                "fit": (65.0, 95.0),
                "result": (95.0, 99.0),
            }
            if stage in spans:
                start, end = spans[stage]
                progress_set = getattr(self, "_progress_set", None)
                if callable(progress_set):
                    progress_set(
                        start + (end - start) * max(0.0, min(1.0, float(progress))),
                        f"Unity pose · {stage} · {detail}")
        status = getattr(self, "_status", None)
        if status is not None:
            status.showMessage(f"API fit {job_id[:8]} · {stage}: {detail}")

    def _api_prepare_mesh_arrays(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        reuse_topology: bool,
    ):
        """Repair a topology once, then reuse its oriented faces for poses."""
        raw_faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        cached_raw = getattr(self, "_api_cached_raw_faces", None)
        cached_oriented = getattr(self, "_api_cached_oriented_faces", None)
        if (reuse_topology and cached_raw is not None
                and cached_oriented is not None
                and getattr(self, "_api_cached_vertex_count", -1) == len(verts)
                and np.array_equal(raw_faces, cached_raw)):
            return load_and_prepare_arrays(
                verts, cached_oriented, target_scale=1.0,
                faces_already_oriented=True)

        mesh, transform = load_and_prepare_arrays(
            verts, raw_faces, target_scale=1.0)
        self._api_cached_raw_faces = raw_faces.copy()
        self._api_cached_oriented_faces = np.asarray(
            mesh.faces, dtype=np.int32).copy()
        self._api_cached_vertex_count = len(verts)
        return mesh, transform

    def _api_reusable_pose_face_corner_thickness(
        self,
        n: int,
        blowup_fraction: float,
    ) -> np.ndarray | None:
        """Return this batch's surface thickness in the current pose scale.

        The cache deliberately requires an explicit Unity batch id and stable
        topology.  Values are stored in original/Unity length units because
        each pose is normalized independently before fitting.
        """
        settings = getattr(self, "_settings", {}) or {}
        batch_id = getattr(self, "_api_batch_id", None)
        cache = getattr(self, "_api_pose_thickness_cache", None)
        verts = getattr(self, "_base_verts", None)
        faces = getattr(self, "_base_faces", None)
        norm = getattr(self, "_api_norm", None)
        if (not getattr(self, "_api_batch_pipeline", False)
                or not getattr(self, "_api_fit_existing", False)
                or not batch_id
                or cache is None
                or verts is None
                or faces is None
                or norm is None):
            return None

        try:
            scale = float(norm.scale)
            thickness_resolution = int(
                settings.get("thickness_max_resolution", 128))
            cached_values = np.asarray(
                cache["original_face_corner_thickness"],
                dtype=np.float32,
            ).reshape(-1, 3)
            cached_faces = np.asarray(cache["faces"], dtype=np.int32)
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        if (not np.isfinite(scale) or scale <= 0.0
                or str(cache.get("batch_id", "")) != str(batch_id)
                or int(cache.get("grid_n", -1)) != int(n)
                or int(cache.get("thickness_max_resolution", -1))
                != thickness_resolution
                or int(cache.get("vertex_count", -1)) != int(len(verts))
                or int(cache.get("face_count", -1)) != int(len(faces))
                or cached_values.size != 3 * int(len(faces))
                or cached_faces.shape != np.asarray(faces).shape
                or not np.array_equal(cached_faces, np.asarray(faces))
                or not np.isfinite(cached_values).all()
                or np.any(cached_values <= 0.0)):
            return None
        return np.ascontiguousarray(
            cached_values * np.float32(scale), dtype=np.float32)

    def _api_seed_pose_thickness_cache(self, mesh_result: SdfResult) -> None:
        """Store one successful pose's feature thickness per face corner."""
        settings = getattr(self, "_settings", {}) or {}
        batch_id = getattr(self, "_api_batch_id", None)
        verts = getattr(self, "_base_verts", None)
        faces = getattr(self, "_base_faces", None)
        norm = getattr(self, "_api_norm", None)
        mesh_settings = getattr(self, "_mesh_settings", None)
        blowup_fraction = (
            float(mesh_settings.blowup_fraction())
            if mesh_settings is not None else 0.0
        )
        if (not getattr(self, "_api_batch_pipeline", False)
                or not getattr(self, "_api_fit_existing", False)
                or not batch_id
                or verts is None
                or faces is None
                or norm is None
                or getattr(mesh_result, "thickness", None) is None):
            return

        # A transported dense field is only a current-pose rasterization of the
        # original surface data.  Never feed it back into the cache, otherwise
        # repeated interpolation could slowly blur/drift the reference values.
        if MainWindow._api_reusable_pose_face_corner_thickness(
                self,
                n=int(mesh_result.n),
                blowup_fraction=blowup_fraction) is not None:
            return

        try:
            scale = float(norm.scale)
            if not np.isfinite(scale) or scale <= 0.0:
                return
            sampled = getattr(
                mesh_result, "_pose_face_corner_thickness", None)
            if sampled is None:
                # Compatibility for direct callers/tests.  Production batch
                # workers prepare this value off the GUI thread.
                sampled = sample_thickness_at_face_corners(
                    mesh_result, verts, faces)
            sampled = np.asarray(sampled, dtype=np.float32).reshape(-1, 3)
        except (TypeError, ValueError, AttributeError):
            return
        if (sampled.size != 3 * int(len(faces))
                or not np.isfinite(sampled).all()
                or np.any(sampled < 0.0)):
            return
        positive = sampled > 0.0
        face_has_value = np.any(positive, axis=1)
        if not np.all(face_has_value):
            # A global resolved percentage can hide one completely missing
            # triangle.  Such a hole would disable thin-loss weighting and
            # relative blowup for that whole region, so keep the exact per-pose
            # path instead of accepting an incomplete cache.
            return
        if not np.all(positive):
            # Isolated zero corners are a voxel-sampling artifact.  Repair them
            # only from resolved siblings on the same face; never leak a value
            # across a hard edge or disconnected surface.
            positive_count = np.sum(positive, axis=1)
            face_replacement = (
                np.sum(np.where(positive, sampled, 0.0), axis=1)
                / positive_count
            ).astype(np.float32, copy=False)
            sampled = np.where(
                positive, sampled, face_replacement[:, None]).astype(
                    np.float32, copy=False)
        if not np.all(sampled > 0.0):
            return

        self._api_pose_thickness_cache = {
            "batch_id": str(batch_id),
            "source_pose_index": getattr(self, "_api_pose_index", None),
            "grid_n": int(mesh_result.n),
            "thickness_max_resolution": int(
                settings.get("thickness_max_resolution", 128)),
            "vertex_count": int(len(verts)),
            "face_count": int(len(faces)),
            "faces": np.ascontiguousarray(faces, dtype=np.int32).copy(),
            "original_face_corner_thickness": np.ascontiguousarray(
                sampled / np.float32(scale), dtype=np.float32),
        }

    def _api_on_fit_requested_impl(self, job_id: str) -> None:
        if self._api_server is None:
            return
        initial_status = self._api_server.registry.status_dict(job_id)
        if initial_status is None:
            return
        if initial_status.get("state") == "canceling":
            self._api_server.registry.complete_cancel(job_id)
            self._status.showMessage(f"API job {job_id[:8]} canceled before start.")
            return
        if initial_status.get("state") != "queued":
            return
        job = self._api_server.registry.get(job_id)
        if job is None:
            return
        if self._api_job_id is not None:
            # The bounded registry normally dispatches only one job.  Keep an
            # accidentally duplicated/late queued signal harmless instead of
            # destroying that queued job; registry completion will dispatch it
            # again once the active GPU job releases the consumer slot.
            return
        if self._api_has_local_work_in_flight():
            # The registry intentionally keeps this job as its one dispatched
            # consumer.  Retry only after the manual worker's completion slot
            # has cleared its object, preventing a stale ``finished`` callback
            # from finalizing or deleting the new API worker.
            self._status.showMessage(
                f"API fit {job_id[:8]} queued behind local work …")
            QtCore.QTimer.singleShot(
                100, lambda pending_id=job_id:
                self._api_on_fit_requested(pending_id))
            return
        try:
            payload = job.payload
            api_mode = str(payload.get("_api_mode") or payload.get("api_mode") or "")
            api_options = dict(payload.get("options") or {})
            batch_pose_request = (
                api_mode == "fit_pose" and bool(
                    api_options.get("batch_pipeline", False)
                    or api_options.get("batchPipeline", False)
                    or payload.get("batch_pipeline", False)
                    or payload.get("batchPipeline", False)))
            self._api_server.registry.update(
                job_id, stage="ingest", detail="Preparing mesh and rig",
                stage_progress=0.0)
            api_num_steps = MainWindow._api_fit_steps_from_options(api_options)
            if api_num_steps is not None:
                api_options["num_steps"] = api_num_steps
            api_primitive_type, api_shape_fit_kwargs = (
                self._api_resolve_primitive_request(payload, api_options))
            verts = np.asarray(payload["vertices"], dtype=np.float32).reshape(-1, 3)
            faces = np.asarray(payload["faces"], dtype=np.int64).reshape(-1, 3)
            rig_validation = validate_unity_rig_snapshot(payload.get("rig"), verts)
            if rig_validation["status"] == "mismatch":
                raise ValueError(rig_snapshot_error(rig_validation))
            mesh, transform = MainWindow._api_prepare_mesh_arrays(
                self, verts, faces, batch_pose_request)
            nverts = mesh.vertices.view(np.ndarray)
            nfaces = mesh.faces.view(np.ndarray)
            rig_payload, rig_delta, rig_space_reason = correct_unity_rig_space(
                payload.get("rig"), verts)
            if rig_payload is not payload.get("rig"):
                payload = dict(payload)
                payload["rig"] = rig_payload
        except Exception as e:                       # malformed payload
            self._api_fail(job_id, f"bad mesh payload: {e}")
            return

        self._api_job_id = job_id
        self._api_norm = transform
        self._api_options = api_options
        self._api_primitive_type = api_primitive_type
        self._api_shape_fit_kwargs = api_shape_fit_kwargs
        self._api_batch_pipeline = bool(
            self._api_options.get("batch_pipeline", False)
            or self._api_options.get("batchPipeline", False)
            or payload.get("batch_pipeline", False)
            or payload.get("batchPipeline", False)
        )
        raw_batch_id = (
            self._api_options.get("batch_id")
            or self._api_options.get("batchId")
            or payload.get("batch_id")
            or payload.get("batchId")
        )
        self._api_batch_id = (
            str(raw_batch_id).strip() if raw_batch_id is not None else None)
        if not self._api_batch_id:
            self._api_batch_id = None
        raw_pose_index = self._api_options.get(
            "pose_index", self._api_options.get("poseIndex"))
        if raw_pose_index is None:
            raw_pose_index = payload.get(
                "pose_index", payload.get("poseIndex"))
        try:
            self._api_pose_index = (
                int(raw_pose_index) if raw_pose_index is not None else None)
        except (TypeError, ValueError):
            self._api_pose_index = None
        if self._api_batch_pipeline:
            self._progress_begin("Preparing Unity pose fit …")
        self._api_fit_existing = api_mode == "fit_pose"
        self._api_initial_ellipsoids = None
        self._api_initial_ellipsoid_meta = None
        if self._api_fit_existing:
            try:
                parsed = self._api_parse_initial_ellipsoids(payload, transform)
                self._api_initial_ellipsoids = parsed[:4]
                self._api_initial_ellipsoid_meta = parsed[4]
            except Exception as e:
                self._api_fail(job_id, f"bad ellipsoid payload: {e}")
                return
        self._api_train_correctives = bool(
            self._api_options.get("train_bone_correctives", False)
            or self._api_options.get("trainBoneCorrectives", False)
        )
        self._api_pose_corrective_source = (
            self._api_options.get("pose_corrective_source")
            or self._api_options.get("poseCorrectiveSource")
            or self._api_options.get("pose_source")
            or self._api_options.get("poseSource")
        )
        if self._api_pose_corrective_source is not None:
            self._api_pose_corrective_source = str(
                self._api_pose_corrective_source).strip() or None
        self._api_rig = payload.get("rig")
        self._api_rig_validation = rig_validation
        checked = [r for r in rig_validation["snapshots"] if r["status"] == "ok"]
        max_error = max((r["maxError"] for r in checked), default=0.0)
        print(f"[UnityRig] snapshot validation: {rig_validation['status']}, "
              f"{len(checked)} checked, max error {max_error:.6g}")
        if rig_space_reason:
            delta_text = ", ".join(f"{float(v):.5g}" for v in rig_delta)
            print(f"[UnityRig] corrected rig/mesh space: {rig_space_reason}")
            self._status.showMessage(
                f"Unity rig space corrected by [{delta_text}] before fitting")
        self._api_unity_pose_frames = False
        self._api_verts = verts
        self._api_last = None
        self._api_local_last = None
        self._api_symmetry = None
        self._bone_centers = None
        self._bone_expected_counts = None
        self._current_mesh_name = "unity-api"

        # ``_set_base_mesh`` resets per-mesh controls (incl. SDF blowup) the way
        # a fresh file load does.  Over the Unity bridge the user dials the
        # blowup in once and expects it to persist across fits, so carry the
        # current value across the reset.
        blowup_fraction = self._mesh_settings.blowup_fraction()
        fast_pose_batch = self._api_batch_pipeline and self._api_fit_existing
        try:
            if fast_pose_batch:
                self._set_api_batch_mesh(nverts, nfaces)
                if MainWindow._api_pose_live_preview_enabled(self):
                    self._viewer.show_mesh(nverts, nfaces)
                    self._api_show_rig_bones(self._api_rig, transform)
            else:
                self._set_base_mesh(nverts, nfaces)
                # API jobs fit flat in the Python UI (the rig is only overlaid),
                # so the rigged-mesh-only Mesh-Blowup preview stays disabled.
                self._mesh_settings.set_region_available(False)
                if blowup_fraction != 0.0:
                    self._mesh_settings.set_blowup_fraction(blowup_fraction)
                    self._on_sdf_blowup_changed(blowup_fraction)
                self._viewer.show_mesh(nverts, nfaces)
            self._ensure_sdf_idle()
            self._sdf.set_mesh(nverts, nfaces)
        except Exception as exc:
            self._api_fail(job_id, f"mesh/SDF setup failed: {exc}")
            return

        # If Unity supplied rig + skinning, expose it through the normal Rig Mode
        # panel so saved pose-library clips deform the live Unity mesh itself.
        # Without skinning data we fall back to a skeleton-only overlay.
        rig_panel_ready = False
        if not fast_pose_batch:
            rig_panel_ready = self._activate_unity_rig_panel(
                nverts, nfaces, self._api_rig, transform)
        if (not self._api_fit_existing
                and self._api_train_correctives
                and rig_panel_ready
                and self._rig_panel.shape_fitting_enabled):
            if self._api_unity_pose_frames:
                target_vertices = getattr(
                    self._rig_panel.rigged_mesh, "_unity_pose_vertices", None)
                if target_vertices:
                    frame0 = np.asarray(
                        target_vertices[0], dtype=np.float32).reshape(-1, 3)
                    if len(frame0) == len(nverts):
                        nverts = np.ascontiguousarray(frame0, dtype=np.float32)
                        self._set_base_mesh(nverts, nfaces)
                        self._mesh_settings.set_region_available(False)
                        if blowup_fraction != 0.0:
                            self._mesh_settings.set_blowup_fraction(
                                blowup_fraction)
                            self._on_sdf_blowup_changed(blowup_fraction)
                        if not self._api_batch_pipeline:
                            self._viewer.show_mesh(nverts, nfaces)
                        try:
                            self._ensure_sdf_idle()
                            self._sdf.set_mesh(nverts, nfaces)
                        except Exception as exc:
                            self._api_fail(
                                job_id, f"mesh/SDF setup failed: {exc}")
                            return
        unity_frames_requested = bool(
            self._api_options.get("unity_pose_frames_requested", False)
            or self._api_options.get("unityPoseFramesRequested", False)
        )
        if (self._api_train_correctives
                and self._rig_panel.shape_fitting_enabled
                and unity_frames_requested
                and not self._api_unity_pose_frames):
            self._api_fail(
                job_id,
                "Unity requested pose-frame correctives, but the request did "
                "not contain at least 2 rig.poseFrames. Assign Unity Pose Clip "
                "on the EllipSDFConnector and try again.",
            )
            return
        if (self._api_train_correctives
                and self._rig_panel.shape_fitting_enabled
                and self._api_pose_corrective_source
                and not rig_panel_ready):
            self._api_fail(
                job_id,
                "pose-corrective source was provided, but Unity did not send "
                "a usable skinned rig",
            )
            return
        if (self._api_train_correctives
                and self._rig_panel.shape_fitting_enabled
                and self._api_pose_corrective_source
                and not self._api_unity_pose_frames
                and rig_panel_ready
                and not self._rig_panel.select_source(
                    self._api_pose_corrective_source)):
            self._api_fail(
                job_id,
                f"pose-corrective source '{self._api_pose_corrective_source}' "
                "was not found in the EllipSDF pose library",
            )
            return

        # Make the Unity-pushed mesh appear (and become selected) in the mesh
        # selector, so the user can switch away and come back to it like a file.
        if not self._api_batch_pipeline:
            self._register_unity_mesh_in_combo(
                nverts, nfaces, self._api_rig, transform)

        # Cancellation can be requested from an HTTP thread while this GUI slot
        # is ingesting a large mesh.  The guarded registry update is the final
        # atomic gate before a worker is started.
        if not self._api_server.registry.update(job_id, state="running"):
            if self._api_server.registry.is_cancel_requested(job_id):
                self._api_server.registry.complete_cancel(job_id)
                self._status.showMessage(
                    f"API job {job_id[:8]} canceled before SDF start.")
            self._api_reset()
            return
        self._api_stage = "sdf"
        MainWindow._api_publish_progress(
            self, "sdf", "Computing signed distance field", 0.0)
        self._status.showMessage(
            f"API fit {job_id[:8]} … computing SDF "
            f"(verts={len(nverts)} faces={len(nfaces)})")
        try:
            self._on_compute_all()
        except Exception as exc:
            if self._api_job_id == job_id:
                self._api_fail(job_id, f"SDF worker start failed: {exc}")

    def _api_show_rig_bones(self, rig: dict | None, transform) -> None:
        """Overlay the posted rig's current skeleton on the displayed mesh.

        The rig payload's bone positions are in the posted snapshot's original
        space (Unity world space for the Unity bridge); the viewport shows the
        normalized mesh, so the joints are mapped through the same forward
        normalization (``(p - center) * scale``) before being drawn.  No rig
        -> drop any previous skeleton.
        """
        if not (rig and rig.get("bones")):
            self._viewer.remove_skeleton()
            return
        try:
            skeleton = build_skeleton_from_bones(rig["bones"])
            world = skeleton.compute_world_transforms(None)
            positions = world[:, :3, 3]
            positions = transform.to_normalized_point(positions)
            positions = positions.astype(np.float32)
            # The skeleton itself is flat (each bone a root, by design — see
            # rig_ingest); use the payload's parent indices only to draw the
            # connecting bone segments.
            parent_indices = np.array(
                [int(b.get("parent", -1)) for b in rig["bones"]], dtype=np.int32)
            if all(b.get("matrix") is not None for b in rig["bones"]):
                reference_world = np.asarray([
                    b["matrix"] for b in rig["bones"]
                ], dtype=np.float64).reshape(-1, 4, 4)
                apply_humanoid_joint_limits(skeleton, reference_world=reference_world)
            self._viewer.show_bones(
                positions, parent_indices,
                joint_rotations=joint_rotation_frames(world),
                joint_names=[bone.name for bone in skeleton.bones],
                joint_dofs=[bone.joint_dof for bone in skeleton.bones])
        except Exception as e:                       # malformed rig → skip overlay
            self._viewer.remove_skeleton()
            self._status.showMessage(f"API rig overlay skipped: {e}")

    def _api_build_rigged_mesh(self, verts, faces, rig: dict | None, transform):
        """Build a RiggedMesh from the live Unity payload in normalized space.

        Unity posts the currently visible mesh snapshot in Unity world space and
        ``load_and_prepare_arrays`` normalizes it for the viewer/optimizer.
        The rig panel can only apply saved poses correctly if its skeleton and
        rest vertices live in that same normalized coordinate frame.  Convert
        each posted current-world bone transform into normalized world space,
        then derive local transforms from the posted parent hierarchy.
        """
        if not (rig and rig.get("bones")):
            return None
        try:
            joints = np.asarray(rig["boneIndices"]).reshape(len(verts), -1).astype(np.int32)
            weights = np.asarray(rig["boneWeights"], dtype=np.float32).reshape(len(verts), -1)
        except Exception as e:
            raise ValueError(f"bad Unity skinning arrays: {e}") from e
        if joints.shape != weights.shape:
            raise ValueError(
                f"boneIndices {joints.shape} and boneWeights {weights.shape} differ")

        src_bones = list(rig.get("bones") or [])
        if not src_bones:
            return None
        if int(joints.max(initial=0)) >= len(src_bones):
            raise ValueError("boneIndices reference a missing bone")

        rest_vertices = np.asarray(verts, dtype=np.float32)
        if rig.get("restVertices") is not None:
            try:
                rest_orig = np.asarray(
                    rig["restVertices"], dtype=np.float64).reshape(len(verts), 3)
                rest_vertices = transform.to_normalized_point(rest_orig).astype(np.float32)
            except Exception as e:
                raise ValueError(f"bad Unity restVertices: {e}") from e

        def _normalized_matrix(raw) -> np.ndarray:
            return transform.to_normalized_bone_matrix(raw)

        def _normalized_matrix_from_payload(b: dict, key: str) -> np.ndarray | None:
            raw = b.get(key)
            if raw is None:
                return None
            return _normalized_matrix(raw)

        world_norm: list[np.ndarray] = []
        current_norm: list[np.ndarray] = []
        parents: list[int] = []
        for i, b in enumerate(src_bones):
            parent = int(b.get("parent", -1))
            if parent < 0 or parent >= len(src_bones) or parent == i:
                # Legacy Unity exports could accidentally point a root at
                # itself. Deriving inv(world) @ world would erase its origin.
                parent = -1
            parents.append(parent)

            bind_world = _normalized_matrix_from_payload(b, "matrix")
            if bind_world is None:
                pos = np.asarray(b["position"], dtype=np.float64).reshape(3)
                rot = np.asarray(b["rotation"], dtype=np.float64).reshape(4)
                scale = np.asarray(
                    b.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64,
                ).reshape(3)
                pos_norm = transform.to_normalized_point(pos)
                bind_world = mat4_compose(pos_norm, rot, scale)
            world_norm.append(bind_world)

            current_world = _normalized_matrix_from_payload(b, "currentMatrix")
            current_norm.append(bind_world if current_world is None else current_world)

        bones: list[Bone] = []
        current_locals: dict[int, np.ndarray] = {}
        for i, b in enumerate(src_bones):
            parent = parents[i]
            world = world_norm[i]
            if parent >= 0:
                local = np.linalg.inv(world_norm[parent]) @ world
                current_local = np.linalg.inv(current_norm[parent]) @ current_norm[i]
            else:
                local = world
                current_local = current_norm[i]
            current_locals[i] = current_local.astype(np.float64)
            bones.append(Bone(
                name=str(b.get("name", f"Bone_{i}")),
                index=i,
                parent_index=parent,
                local_bind_transform=local.astype(np.float64),
                inverse_bind_matrix=np.linalg.inv(world).astype(np.float64),
            ))
        current_pose = Pose(name="Unity Current", bone_locals=current_locals)
        self._api_base_pose = current_pose

        def _pose_from_world_mats(name: str, mats_norm: list[np.ndarray]) -> Pose:
            locals_by_bone: dict[int, np.ndarray] = {}
            for bi, world in enumerate(mats_norm):
                parent = parents[bi]
                if parent >= 0:
                    local = np.linalg.inv(mats_norm[parent]) @ world
                else:
                    local = world
                locals_by_bone[bi] = local.astype(np.float64)
            return Pose(name=name, bone_locals=locals_by_bone)

        unity_poses: list[Pose] = []
        unity_pose_vertices: list[np.ndarray] = []
        pose_frames = list(rig.get("poseFrames") or [])
        for fi, frame in enumerate(pose_frames):
            if not isinstance(frame, dict):
                continue
            raw_mats = (
                frame.get("boneMatrices")
                or frame.get("currentMatrices")
                or frame.get("matrices")
            )
            raw_vertices = frame.get("vertices")
            if raw_mats is None or raw_vertices is None:
                continue
            mats = list(raw_mats)
            if len(mats) != len(src_bones):
                raise ValueError(
                    f"Unity poseFrames[{fi}] has {len(mats)} bone matrices, "
                    f"expected {len(src_bones)}")
            try:
                mats_norm = [_normalized_matrix(m) for m in mats]
                verts_orig = np.asarray(
                    raw_vertices, dtype=np.float64).reshape(len(verts), 3)
            except Exception as e:
                raise ValueError(f"bad Unity poseFrames[{fi}]: {e}") from e
            verts_norm = transform.to_normalized_point(verts_orig).astype(np.float32)
            pose_name = str(frame.get("name") or f"Unity Pose {fi:02d}")
            unity_poses.append(_pose_from_world_mats(pose_name, mats_norm))
            unity_pose_vertices.append(verts_norm)

        if unity_poses:
            # Pose-library frames are separate targets. The displayed mesh is
            # the current snapshot and must use bones[].currentMatrix.
            self._api_unity_pose_frames = True

        rigged = RiggedMesh(
            vertices=rest_vertices,
            faces=np.asarray(faces, dtype=np.int32),
            skeleton=Skeleton(bones),
            skin_weights=weights,
            skin_joints=joints,
            poses=unity_poses if unity_poses else [current_pose],
            mesh_name="Unity (live)",
        )
        if unity_pose_vertices:
            setattr(rigged, "_unity_pose_vertices", unity_pose_vertices)
        return rigged

    def _activate_unity_rig_panel(self, verts, faces, rig, transform) -> bool:
        """Expose Unity live rig to the rig panel so saved poses skin this mesh."""
        try:
            rigged = self._api_build_rigged_mesh(verts, faces, rig, transform)
        except Exception as e:
            self._status.showMessage(f"Unity rig panel skipped: {e}")
            rigged = None
        if rigged is None:
            self._rig_panel.setChecked(False)
            MainWindow._set_rig_ui(self, False)
            self._mesh_settings.set_region_available(False)
            self._bone_centers = None
            self._bone_expected_counts = None
            self._api_show_rig_bones(rig, transform)
            return False

        self._precomputed_meshes = {}
        self._cancel_pending_pose_sdf()
        self._rig_panel.setChecked(True)
        self._rig_panel.blockSignals(True)
        self._rig_panel.set_rigged_mesh(rigged)
        # The GUI always previews joint ranges; API jobs default to the mesh's
        # own (Unity) poses unless the request names another source.
        self._rig_panel.select_source("native")
        self._rig_panel.blockSignals(False)
        MainWindow._set_rig_ui(self, True)
        self._mesh_settings.set_region_available(True)
        self._bone_centers = self._compute_bone_centers(rigged)
        self._bone_expected_counts = self._compute_bone_expected_counts(rigged)
        # The Unity request contains the live pose in bones[].currentMatrix.
        # _api_build_rigged_mesh converts those world matrices into
        # _api_base_pose; drawing ``None`` here would discard that pose and
        # display the bind skeleton instead.
        self._show_skeleton_for_pose(rigged, self._api_base_pose)
        return True

    def _register_unity_mesh_in_combo(self, verts, faces, rig, transform) -> None:
        """Add (and select) the in-memory Unity mesh in the mesh selector.

        The mesh isn't a file, so it gets a fixed data key and a loader that
        re-displays the cached geometry/rig when the user picks it again.  Only
        the most recent Unity push is kept under this single entry.
        """
        key = "::unity-live::"
        label = "Unity (live)"
        self._unity_mesh_cache = {
            "verts": np.asarray(verts), "faces": np.asarray(faces),
            "rig": rig, "transform": transform,
        }
        self._special_mesh_loaders[key] = self._redisplay_unity_mesh
        self._special_mesh_labels[key] = label
        idx = self._mesh_combo.findData(key)
        self._mesh_combo.blockSignals(True)
        if idx < 0:
            self._mesh_combo.addItem(label, key)
            idx = self._mesh_combo.findData(key)
        self._mesh_combo.setCurrentIndex(idx if idx >= 1 else 0)
        self._mesh_combo.blockSignals(False)

    def _redisplay_unity_mesh(self) -> None:
        """Re-show the cached Unity mesh (no re-fit) when re-selected."""
        c = self._unity_mesh_cache
        if not c:
            return
        verts, faces = c["verts"], c["faces"]
        self._prepare_model_change()
        self._set_base_mesh(verts, faces)
        self._viewer.show_mesh(verts, faces)
        self._ensure_sdf_idle()
        self._sdf.set_mesh(verts, faces)
        self._current_mesh_name = "unity-api"
        self._activate_unity_rig_panel(verts, faces, c.get("rig"), c.get("transform"))
        self._on_compute_all()

    def _api_start_fit(self) -> None:
        """Begin the optimization for the active API job (post SDF compute).

        The fit normally uses the live EllipSDF controls.  The Synthetic Pose
        Batch may explicitly override symmetry, because its shared morph
        database must use the exact hard-mirror pairs produced by this base fit.
        """
        job_id = self._api_job_id
        if (self._api_server is None or job_id is None
                or self._api_stage != "sdf"):
            return
        try:
            self._api_start_fit_impl(job_id)
        except Exception as exc:
            if self._api_job_id == job_id:
                self._api_fail(job_id, f"fit worker start failed: {exc}")

    def _api_start_fit_impl(self, job_id: str) -> None:
        if self._api_server.registry.is_cancel_requested(job_id):
            self._api_on_cancel_requested(job_id)
            return

        if self._api_fit_existing:
            self._api_start_existing_ellipsoid_fit()
            return

        # Bone Separation over the API: train each bone of the posted rig on its
        # own region SDF, then assemble bone-local entries.  Driven directly here
        # (not via _on_fit_clicked, which keys off the rig *panel* that an API
        # job never activates).  The "bonesep" stage keeps the plain "fit"/"sdf"
        # API hooks dormant so only the bone-separation controller runs.
        rig = self._api_rig
        shape_correctives_requested = (
            self._api_train_correctives
            and self._rig_panel.shape_fitting_enabled
        )
        symmetric_base_fit_requested = bool(
            self._api_options
            and (self._api_options.get("symmetry", False)
                 or self._api_options.get("symmetryEnabled", False))
        )
        if (not shape_correctives_requested
                and not symmetric_base_fit_requested
                and self._api_primitive_type == "ellipsoid"
                and self._cmb_fit_scope.currentData() == "bone"
                and rig and rig.get("bones")
                and rig.get("boneIndices") is not None
                and rig.get("boneWeights") is not None
                and self._base_verts is not None
                and self._base_faces is not None):
            self._api_stage = "bonesep"
            try:
                verts = np.asarray(self._base_verts, dtype=np.float32).reshape(-1, 3)
                faces = np.asarray(self._base_faces).reshape(-1, 3)
                joints = np.asarray(rig["boneIndices"]).reshape(
                    len(verts), -1).astype(np.int64)
                weights = np.asarray(rig["boneWeights"], dtype=np.float64).reshape(
                    len(verts), -1)
            except Exception as e:
                self._api_fail(self._api_job_id, f"bad rig skin data: {e}")
                return
            self._begin_bone_separation(
                verts, faces, joints, weights,
                on_complete=self._api_bonesep_complete,
                base_kwargs=self._gather_fit_kwargs(),
                is_api=True,
            )
            return

        self._api_stage = "fit"
        # Bone Separation currently owns only center/radius/rotation buffers.
        # Route API superquadrics through the full-object optimizer until that
        # independent UI pipeline also has an epsilon population.
        if symmetric_base_fit_requested or self._api_primitive_type == "superquadric":
            self._start_full_object_fit()
        else:
            self._on_fit_clicked()

    def _api_pose_live_preview_enabled(self) -> bool:
        """Whether the current Unity pose fit should update the scene live."""
        return (bool(getattr(self, "_api_fit_existing", False))
                and bool((getattr(self, "_settings", {}) or {}).get(
                    "pose_fit_live_preview", True)))

    def _api_start_existing_ellipsoid_fit(self) -> None:
        """Fit the Unity-posted ellipsoid IDs to the current Unity pose mesh."""
        if self._api_initial_ellipsoids is None:
            self._api_fail(self._api_job_id, "fit-pose did not contain ellipsoids")
            return

        try:
            transform_flags = MainWindow._api_pose_fit_transform_flags(
                getattr(self, "_settings", None),
                getattr(self, "_api_options", None),
            )
        except ValueError as e:
            self._api_fail(self._api_job_id, str(e))
            return

        MainWindow._api_publish_progress(
            self, "fit_setup", "Building bone-local fit parameters", 0.0)

        centers, radii, rotations, shape_exponents = self._api_initial_ellipsoids
        fit_centers = centers
        fit_radii = radii
        fit_rotations = rotations
        parameter_options = None
        try:
            parameterization = self._api_existing_local_parameterization()
        except Exception as e:
            print(f"[API] bone-local fit-pose setup failed; using world fallback: {e}")
            parameterization = None
        if parameterization is not None:
            local, linear, offset, rotation_prefix = parameterization
            centers, rotations = apply_attachment_parameter_transform(
                local.local_centers,
                local.local_rotations,
                linear,
                offset,
                rotation_prefix,
            )
            radii = local.local_radii.copy()
            fit_centers = local.local_centers
            fit_radii = local.local_radii
            fit_rotations = local.local_rotations
            shape_exponents = local.shape_exponents.copy()
            parameter_options = {
                "parameter_linear_np": linear,
                "parameter_offset_np": offset,
                "parameter_rotation_prefix_np": rotation_prefix,
                "parameter_anchor_centers": local.local_centers,
                "parameter_anchor_radii": local.local_radii,
                "parameter_anchor_rotations": local.local_rotations,
                "parameter_center_regularization": 0.006,
                "parameter_radii_regularization": 0.003,
                "parameter_rotation_regularization": 0.002,
                **MainWindow._pose_fit_trust_options(
                    getattr(self, "_settings", None)),
            }
        parameter_options = dict(parameter_options or {})
        parameter_options.update(transform_flags)
        parameter_options["emit_intermediate_progress"] = (
            MainWindow._api_pose_live_preview_enabled(self))
        self._api_last = (
            np.asarray(centers, dtype=np.float32).copy(),
            np.asarray(radii, dtype=np.float32).copy(),
            np.asarray(rotations, dtype=np.float32).copy(),
            np.asarray(shape_exponents, dtype=np.float32).copy(),
        )
        self._api_stage = "fit"
        self._viewer.set_pose_fit_reference(radii)
        self._viewer.clear_ellipsoid_metrics()
        render_shape = self._shapes_by_id.get(self._api_primitive_type, self._shape)
        render_shape.render(
            self._viewer, centers, radii, rotations, shape_exponents)
        self.start_optimization(
            num_ellipsoids=int(len(fit_centers)),
            max_ellipsoids=int(len(fit_centers)),
            bone_aware=False,
            initial_centers=fit_centers,
            initial_radii=fit_radii,
            initial_rotations=fit_rotations,
            initial_eps=(shape_exponents
                         if self._api_primitive_type == "superquadric"
                         else None),
            fixed_population=True,
            parameter_options=parameter_options,
            **self._gather_fit_kwargs(),
        )

    def _api_build_world_preview_payload(
        self,
        centers,
        radii,
        rotations,
        shape_exponents=None,
        *,
        primitive_type: str | None = None,
    ) -> dict:
        """Build a transient Unity-world v4 primitive preview."""
        t = self._api_norm
        primitive_type = self._api_canonical_primitive_type(
            primitive_type or getattr(self, "_api_primitive_type", "ellipsoid"))
        shape_exponents = self._api_shape_exponents_array(
            shape_exponents,
            len(centers),
            primitive_type=primitive_type,
            allow_missing_ellipsoid=True,
        )
        centers_o = np.array([t.to_original_point(c) for c in centers],
                             dtype=np.float64)
        radii_o = np.array([t.to_original_length(r) for r in radii],
                           dtype=np.float64)
        source_meta = (
            list(getattr(self, "_api_initial_ellipsoid_meta", None) or [])
            if getattr(self, "_api_fit_existing", False) else [])
        entries = [{
            "id": int(source_meta[i].get("id", i))
                  if i < len(source_meta) else int(i),
            "name": str(source_meta[i].get("name") or "")
                    if i < len(source_meta) else sphere_name("Preview", i),
            "bone": str(source_meta[i].get("bone") or "")
                    if i < len(source_meta) else None,
            "center": [round(float(v), 7) for v in centers_o[i]],
            "radii": [round(float(v), 7) for v in radii_o[i]],
            "rotation": [round(float(v), 7) for v in rotations[i]],
            "primitive_type": primitive_type,
            "shape_exponents": [
                round(float(v), 7) for v in shape_exponents[i]
            ],
        } for i in range(len(centers_o))]
        return {
            "version": 4,
            "primitive_type": primitive_type,
            "coordinate_system": "unity_world",
            "quaternion_convention": "xyzw",
            "rigged": False,
            "count": len(entries),
            "ellipsoids": entries,
            "preview": True,
        }

    def _api_build_fit_pose_entries(
        self,
        centers_o: np.ndarray,
        radii_o: np.ndarray,
        rotations: np.ndarray,
        rig: dict,
        primitive_type: str,
        shape_exponents: np.ndarray,
    ) -> list[dict]:
        """Return fitted pose ellipsoids with their original Unity identity.

        Pose morph fitting is a fixed-population update: ellipsoid ``i`` in the
        result must still be the same scene object/bone as ellipsoid ``i`` in
        the request.  Re-running nearest-bone assignment here can produce
        plausible live previews but corrupts the saved morph deltas.
        """
        meta = self._api_initial_ellipsoid_meta or []
        if len(meta) != len(centers_o):
            return assign_ellipsoids_to_bones(
                centers_o, radii_o, rotations, self._api_verts, rig,
                primitive_type=primitive_type,
                shape_exponents=shape_exponents)

        if self._api_local_last is not None:
            local_centers, local_radii, local_rotations = self._api_local_last
            if len(local_centers) == len(meta):
                scale = float(getattr(self._api_norm, "scale", 1.0) or 1.0)
                entries: list[dict] = []
                for i, source in enumerate(meta):
                    entry = {
                        "id": int(source.get("id", i)),
                        "name": str(source.get("name") or ""),
                        "bone": str(source.get("bone") or ""),
                        "bone_index": int(source.get("bone_index", -1)),
                        "center": [round(float(v), 7) for v in centers_o[i]],
                        "rotation": [round(float(v), 7) for v in rotations[i]],
                        "local_center": [
                            round(float(v) / scale, 7) for v in local_centers[i]
                        ],
                        "local_rotation": [
                            round(float(v), 7) for v in local_rotations[i]
                        ],
                        "radii": [
                            round(float(v) / scale, 7) for v in local_radii[i]
                        ],
                        "primitive_type": primitive_type,
                        "shape_exponents": [
                            round(float(v), 7) for v in shape_exponents[i]
                        ],
                        "attachment_bone_indices": [
                            int(v) for v in
                            source.get("attachment_bone_indices", [])
                        ],
                        "attachment_bones": [
                            str(v) for v in source.get("attachment_bones", [])
                        ],
                        "attachment_weights": [
                            round(float(v), 7) for v in
                            np.asarray(source.get("attachment_weights", []),
                                       dtype=np.float32).reshape(-1)
                        ],
                    }
                    entries.append(entry)
                return entries

        bones = list(rig.get("bones") or [])
        bone_to_index = {
            str(b.get("name") or ""): int(i)
            for i, b in enumerate(bones)
            if str(b.get("name") or "")
        }
        assignments = np.full(len(meta), -1, dtype=np.int32)
        for i, entry in enumerate(meta):
            try:
                bone_index = int(entry.get("bone_index", -1))
            except Exception:
                bone_index = -1
            if 0 <= bone_index < len(bones):
                assignments[i] = bone_index
                continue
            bone_name = str(entry.get("bone") or "")
            if bone_name in bone_to_index:
                assignments[i] = int(bone_to_index[bone_name])

        fallback_entries = None
        if np.any(assignments < 0):
            fallback_entries = assign_ellipsoids_to_bones(
                centers_o, radii_o, rotations, self._api_verts, rig,
                primitive_type=primitive_type,
                shape_exponents=shape_exponents)
            for i in range(len(assignments)):
                if assignments[i] >= 0:
                    continue
                fallback_bone = ""
                if i < len(fallback_entries):
                    fallback_bone = str(fallback_entries[i].get("bone") or "")
                assignments[i] = int(bone_to_index.get(fallback_bone, 0))

        source_entries: list[dict] = []
        for i, entry in enumerate(meta):
            assignment_bone = ""
            bi = int(assignments[i])
            if 0 <= bi < len(bones):
                assignment_bone = str(bones[bi].get("name") or "")
            entry_bone = str(entry.get("bone") or "")
            source_entries.append({
                "id": entry.get("id", i),
                "name": str(entry.get("name") or ""),
                "bone_index": bi,
                "bone": entry_bone if entry_bone in bone_to_index else assignment_bone,
                "attachment_bone_indices": list(
                    entry.get("attachment_bone_indices") or []),
                "attachment_bones": list(entry.get("attachment_bones") or []),
                "attachment_weights": np.asarray(
                    entry.get("attachment_weights", []),
                    dtype=np.float32).reshape(-1).tolist(),
            })

        return world_to_bone_local_entries(
            centers_o, radii_o, rotations, assignments, rig,
            source_entries=source_entries,
            primitive_type=primitive_type,
            shape_exponents=shape_exponents,
        )

    def _api_build_symmetry_payload(self, entries: list[dict]) -> dict | None:
        """Convert the optimizer's hard-mirror partition to stable API ids."""
        meta = self._api_symmetry
        t = self._api_norm
        if not isinstance(meta, dict) or t is None:
            return None
        try:
            axis = int(meta["axis"])
            plane_norm = float(meta["plane"])
            n_on_plane = max(0, int(meta["on_plane_count"]))
            n_pairs = max(0, int(meta["pair_count"]))
            scale = float(t.scale)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        required = n_on_plane + 2 * n_pairs
        if (axis not in (0, 1, 2) or not np.isfinite(plane_norm)
                or not np.isfinite(scale) or abs(scale) < 1.0e-12
                or required <= 0 or required > len(entries)):
            return None

        ids: list[int] = []
        for i, entry in enumerate(entries):
            try:
                ids.append(int(entry.get("id", i)))
            except (TypeError, ValueError, OverflowError):
                ids.append(int(i))

        mirror_start = n_on_plane + n_pairs
        pairs = [{
            "source_id": ids[n_on_plane + i],
            "mirror_id": ids[mirror_start + i],
        } for i in range(n_pairs)]
        plane_original = (
            plane_norm / scale
            + float(np.asarray(t.center, dtype=np.float64).reshape(3)[axis])
        )
        return {
            "active": True,
            "axis": axis,
            "axis_name": "xyz"[axis],
            "plane": round(float(plane_original), 7),
            "on_plane_ids": ids[:n_on_plane],
            "pairs": pairs,
        }

    def _api_build_result_payload(
        self,
        centers,
        radii,
        rotations,
        shape_exponents=None,
    ) -> dict:
        """Convert normalized optimizer primitives to Unity API v4 JSON."""
        t = self._api_norm
        primitive_type = self._api_canonical_primitive_type(
            getattr(self, "_api_primitive_type", "ellipsoid"))
        shape_exponents = self._api_shape_exponents_array(
            shape_exponents,
            len(centers),
            primitive_type=primitive_type,
            allow_missing_ellipsoid=True,
        )
        centers_o = np.array([t.to_original_point(c) for c in centers],
                             dtype=np.float64)
        radii_o = np.array([t.to_original_length(r) for r in radii],
                           dtype=np.float64)

        rig = self._api_rig
        rigged = bool(rig and rig.get("bones"))
        if rigged:
            if self._api_fit_existing:
                entries = self._api_build_fit_pose_entries(
                    centers_o, radii_o, rotations, rig,
                    primitive_type, shape_exponents)
            else:
                entries = assign_ellipsoids_to_bones(
                    centers_o, radii_o, rotations, self._api_verts, rig,
                    primitive_type=primitive_type,
                    shape_exponents=shape_exponents)
        else:
            entries = [{
                "id": int(i),
                "name": sphere_name("Mesh", i),
                "bone": None,
                "center": [round(float(v), 7) for v in centers_o[i]],
                "radii": [round(float(v), 7) for v in radii_o[i]],
                "rotation": [round(float(v), 7) for v in rotations[i]],
                "primitive_type": primitive_type,
                "shape_exponents": [
                    round(float(v), 7) for v in shape_exponents[i]
                ],
            } for i in range(len(centers_o))]

        result = {
            "version": 4,
            "primitive_type": primitive_type,
            "coordinate_system": "unity_world",
            "quaternion_convention": "xyzw",
            "rigged": rigged,
            "count": len(entries),
            "ellipsoids": entries,
        }
        validation = getattr(self, "_api_rig_validation", None)
        if validation is not None:
            result["snapshot_validation"] = validation
        if self._api_fit_existing:
            result["fit_mode"] = "fit_pose"
        else:
            symmetry = self._api_build_symmetry_payload(entries)
            if symmetry is not None:
                result["symmetry"] = symmetry
        return result

    def _api_pose_correctives_payload(self) -> dict | None:
        """Return pose-corrective data scaled back into Unity world units."""
        if self._pose_correctives is None:
            return None
        rm = self._rig_panel.rigged_mesh
        if rm is None:
            return None
        payload = self._pose_correctives.to_json(rm.skeleton)
        scale = float(getattr(self._api_norm, "scale", 1.0) or 1.0)
        if abs(scale) < 1.0e-12:
            return payload

        def _unscale_vec3(vec):
            return [round(float(v) / scale, 7) for v in vec]

        for entry in payload.get("base", []):
            if "local_center" in entry:
                entry["local_center"] = _unscale_vec3(entry["local_center"])
            if "radii" in entry:
                entry["radii"] = _unscale_vec3(entry["radii"])
        for pose in payload.get("poses", []):
            pose["delta_centers"] = [
                _unscale_vec3(v) for v in pose.get("delta_centers", [])
            ]
            for entry in pose.get("ellipsoids", []):
                if "delta_local_center" in entry:
                    entry["delta_local_center"] = _unscale_vec3(
                        entry["delta_local_center"])
        payload["coordinate_system"] = "unity_world_bone_local"
        return payload

    def _api_live_preview_due(self, step: int) -> bool:
        """Throttle Unity preview snapshots; bone assignment is not free."""
        now = time.monotonic()
        if step == self._api_preview_last_step:
            return False
        if now - self._api_preview_last_time < 0.25:
            return False
        self._api_preview_last_step = int(step)
        self._api_preview_last_time = now
        return True

    def _api_finish_fit(self) -> None:
        """Denormalize the fitted ellipsoids and publish the job result."""
        job_id = self._api_job_id
        if job_id is None or self._api_server is None:
            return
        try:
            MainWindow._api_publish_progress(
                self, "result", "Assembling fitted primitives", 0.0)
            if self._api_last is None:
                raise RuntimeError("no ellipsoids were produced")
            if len(self._api_last) == 3:
                centers, radii, rotations = self._api_last
                shape_exponents = None
            else:
                centers, radii, rotations, shape_exponents = self._api_last
            result = self._api_build_result_payload(
                centers, radii, rotations, shape_exponents)
            if self._api_train_correctives:
                if not result.get("rigged"):
                    raise RuntimeError("Train Bone Correctives needs a skinned Unity rig")
                if not self._rig_panel.shape_fitting_enabled:
                    fields = {
                        "state": "done",
                        "result": result,
                        "count": int(result.get("count", 0)),
                        "error": None,
                    }
                    if not self._api_batch_pipeline:
                        fields["preview"] = result
                    self._api_server.registry.update(
                        job_id, **fields)
                    self._status.showMessage(
                        f"API fit {job_id[:8]} done — Shape Fitting off, "
                        "using bone-driven base ellipsoids")
                    return
                if len(self._rig_panel.active_poses) < 2:
                    if self._api_rig is not None and not self._api_unity_pose_frames:
                        raise RuntimeError(
                            "Shape Fitting is on for this Unity fit, but Unity "
                            "did not send at least 2 sampled pose frames. Enable "
                            "Send Unity Pose Frames and assign a Unity Pose Clip "
                            "on the EllipSDFConnector, then use Train Bone "
                            "Correctives.")
                    raise RuntimeError(
                        "Shape Fitting is on, but the selected EllipSDF pose "
                        f"source '{self._rig_panel.current_source_label}' has "
                        "fewer than 2 frames")
                if not self._ensure_pose_corrective_base():
                    raise RuntimeError("could not build bone-local base ellipsoids")
                self._api_pending_base_result = result
                self._api_stage = "correctives"
                fields = {
                    "state": "running",
                    "count": int(result.get("count", 0)),
                    "error": None,
                }
                if not self._api_batch_pipeline:
                    fields["preview"] = result
                self._api_server.registry.update(
                    job_id, **fields)
                self._status.showMessage(
                    f"API fit {job_id[:8]} base done — training bone correctives")
                self._on_pose_corrective_fit_clicked(force_full_window=True)
                return
            fields = {
                "state": "done",
                "result": result,
                "count": int(result.get("count", 0)),
            }
            if not self._api_batch_pipeline:
                fields["preview"] = result
            self._api_server.registry.update(job_id, **fields)
            self._status.showMessage(
                f"API fit {job_id[:8]} done — {result.get('count', 0)} ellipsoids"
                f" ({'rigged' if result.get('rigged') else 'flat'})")
        except Exception as e:
            self._api_stage = "error"
            self._api_server.registry.update(
                job_id, state="error", error=str(e))
            self._status.showMessage(f"API fit {job_id[:8]} failed: {e}")
        finally:
            if self._api_stage != "correctives":
                self._api_reset()
