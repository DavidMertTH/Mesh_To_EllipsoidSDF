"""
rig_panel.py — Modular UI panel for the rigged humanoid workflow.

Shown in the Mesh tab once a rigged mesh is loaded.  The poses always come
from the rig's joint ranges (``systematic_pose_fitter``); frame 0 is the
bind/base pose and every further frame is a nearby joint-range pose.

Workflow:
  1. Fit the base pose (main Steps / LR, ellipsoids are assigned to bones).
  2. Depending on "Morph method": fit the joint functions directly on random
     poses inside the joint limits and save the primitive set (default), or
     fit the nearby joint-range poses as morph keys (own "Steps per morph
     pose") and save the morph fit.  Both are saved automatically.

The animation preview plays a random multi-axis motion inside the joint
limits, a pose-library clip or the mesh's own animation without refitting, so
the morph keys or the joint functions can be watched live.

The Unity API can still select its own pose source (mesh animation or a
pose-library clip) through ``select_source``; the GUI never shows it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from PySide6 import QtCore, QtWidgets

from animation_preview import AnimationTrack, random_motion
from skeleton import Pose, interpolate_pose
from joint_pose import JointPoseEdits, joint_pose_angles
from systematic_pose_fitter import (
    SystematicPoseSettings, generate_systematic_poses, systematic_pose_signature,
)
from native_morph import MorphSettings
from rig_loader import RiggedMesh, load_rigged_mesh, is_rigged_mesh
from skinning import deform_mesh
from bone_ellipsoid_mapper import BoneEllipsoidMapper, BoneLocalEllipsoids
import pose_library
from workspace_ui import segmented_for_combo


class RigModePanel(QtWidgets.QGroupBox):
    """Rig controls: joint-range pose preview + base/morph fitting workflow.

    Signals
    -------
    rigLoaded(object)
        Emitted when a rigged mesh is loaded.  Payload: RiggedMesh.
    poseChanged(int)
        Emitted when the visible pose changes.
    fitRequested(bool, bool)
        ``(fit_base, fit_morphs)`` — start the native workflow.
    """

    rigLoaded = QtCore.Signal(object)
    poseChanged = QtCore.Signal(int)
    fitRequested = QtCore.Signal(bool, bool)
    exportUnityRequested = QtCore.Signal()
    jointEditRequested = QtCore.Signal(int)
    morphPreviewChanged = QtCore.Signal()
    # (pose, elapsed seconds since the previous frame, playback seconds)
    animationPoseChanged = QtCore.Signal(object, float, float)
    # True while an animation pose replaces the timeline pose
    animationStateChanged = QtCore.Signal(bool)
    saveMorphRequested = QtCore.Signal()
    loadMorphRequested = QtCore.Signal()
    savePrimitiveSetRequested = QtCore.Signal()
    openPrimitiveSetRequested = QtCore.Signal()

    # Pose sources.  The GUI always uses the joint ranges; the Unity API may
    # select the mesh's own animation or a pose-library clip by name.
    NATIVE = -1
    SYSTEMATIC = "__joint_ranges__"

    def __init__(self, parent=None, pose_dir: Optional[Path] = None):
        super().__init__("Rig · Morph Poses", parent)
        self._active = False

        self._rigged_mesh: Optional[RiggedMesh] = None
        self._mapper: Optional[BoneEllipsoidMapper] = None
        self._bone_local: Optional[BoneLocalEllipsoids] = None
        self._joint_edits: dict[tuple, JointPoseEdits] = {}
        self._source = self.SYSTEMATIC
        self._systematic_plan = None
        self._systematic_preview = None
        self._systematic_signature = None
        self._pose_training_running = False
        self._morph_key_count = 0

        # Pose-library clips: only reachable through the Unity API.
        self._pose_dir: Path = Path(pose_dir) if pose_dir \
            else pose_library.DEFAULT_POSE_DIR
        self._library_clips: List[pose_library.PoseClip] = []

        # Animation preview (never fitted; drives the live morph preview).
        self._tracks: dict[str, AnimationTrack] = {}
        self._random_seed = 0
        self._anim_active = False
        self._anim_pose: Optional[Pose] = None
        self._anim_time = 0.0
        self._anim_elapsed = 0.0
        self._anim_last = 0.0
        self._anim_timer = QtCore.QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_animation_tick)

        self._build_ui()

    # ── State ────────────────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        return self._active

    def setChecked(self, active: bool) -> None:  # noqa: N802 - Qt-style API
        """Activate/deactivate rig handling (the panel is not a checkbox)."""
        self._active = bool(active)
        if not self._active:
            self.stop_animation()

    def isChecked(self) -> bool:  # noqa: N802 - Qt-style API
        return self._active

    @property
    def rigged_mesh(self) -> Optional[RiggedMesh]:
        return self._rigged_mesh

    @property
    def mapper(self) -> Optional[BoneEllipsoidMapper]:
        return self._mapper

    @property
    def bone_local(self) -> Optional[BoneLocalEllipsoids]:
        return self._bone_local

    @property
    def current_pose_index(self) -> int:
        return self._slider_pose.value()

    @property
    def current_pose_frame(self) -> float:
        return float(self._slider_pose.value())

    @property
    def current_source(self):
        return self._source

    @property
    def current_source_label(self) -> str:
        if self._source == self.SYSTEMATIC:
            return "[Joint ranges]"
        if self._source == self.NATIVE:
            return "[Mesh Animation]"
        return str(self._source)

    @property
    def shape_fitting_enabled(self) -> bool:
        """Morph shapes are always trained; kept for API callers."""
        return True

    @property
    def morph_steps(self) -> int:
        return int(self._spin_morph_steps.value())

    @property
    def active_poses(self) -> List[Pose]:
        """The pose list currently driving the timeline."""
        if self._source == self.SYSTEMATIC and self._rigged_mesh is not None:
            if self._systematic_plan is None:
                self._systematic_plan = self._systematic_preview_plan()
            return self._systematic_plan.poses
        if self._source != self.NATIVE:
            for clip in self._library_clips:
                if clip.name == self._source:
                    return clip.poses
            return [Pose.t_pose()]
        if self._rigged_mesh is not None:
            return self._rigged_mesh.poses
        return [Pose.t_pose()]

    def pose_at(self, idx: int) -> Pose:
        """Return the pose at *idx* in the active source (clamped to T-pose)."""
        poses = self.active_poses
        if 0 <= idx < len(poses):
            return poses[idx]
        return Pose.t_pose()

    def pose_pair_at(self, frame: float) -> tuple[int, int, float]:
        """Return integer pose endpoints and blend factor for a fractional frame."""
        poses = self.active_poses
        n = len(poses)
        if n <= 1:
            return 0, 0, 0.0
        f = float(np.clip(frame, 0.0, float(n - 1)))
        i0 = int(np.floor(f))
        i1 = min(i0 + 1, n - 1)
        return i0, i1, f - float(i0)

    def pose_at_frame(self, frame: float) -> Pose:
        """Return the active pose, interpolating when *frame* is fractional."""
        edit = self._joint_edits.get(self._joint_edit_key(frame))
        return edit.apply() if edit is not None else self._source_pose_at_frame(frame)

    def _source_pose_at_frame(self, frame: float) -> Pose:
        poses = self.active_poses
        if not poses:
            return Pose.t_pose()
        i0, i1, w = self.pose_pair_at(frame)
        if i0 == i1 or w <= 1.0e-6 or self._rigged_mesh is None:
            return self.pose_at(i0)
        if w >= 1.0 - 1.0e-6:
            return self.pose_at(i1)
        return interpolate_pose(
            self._rigged_mesh.skeleton,
            poses[i0],
            poses[i1],
            w,
            name=f"{poses[i0].name} -> {poses[i1].name} {w:.2f}",
        )

    def _joint_edit_key(self, frame: float) -> tuple:
        return (self._source,
                round(float(np.clip(frame, 0, max(0, len(self.active_poses) - 1))), 3))

    def set_joint_rotation(self, index: int, axis: int, value: float) -> None:
        if self._rigged_mesh is None or not self.is_active or self._pose_training_running:
            return
        self.stop_animation()
        frame = self.current_pose_frame
        key = self._joint_edit_key(frame)
        edit = self._joint_edits.get(key)
        if edit is None:
            edit = JointPoseEdits(self._rigged_mesh.skeleton, self._source_pose_at_frame(frame))
        if edit.set_axis(index, axis, value):
            self._joint_edits[key] = edit
            self.poseChanged.emit(self.current_pose_index)

    def reset_joint_rotation(self, index: int) -> None:
        if self._pose_training_running:
            return
        edit = self._joint_edits.get(self._joint_edit_key(self.current_pose_frame))
        if edit is not None and edit.reset_joint(index):
            self.poseChanged.emit(self.current_pose_index)

    def reset_joint_rotations(self) -> None:
        if self._pose_training_running:
            return
        edit = self._joint_edits.pop(self._joint_edit_key(self.current_pose_frame), None)
        if edit is not None and edit.locals:
            self.poseChanged.emit(self.current_pose_index)

    def joint_rotation_state(self, pose: Pose | None):
        """Angles and reset availability for the pose currently being rendered."""
        skeleton = self._rigged_mesh.skeleton
        angles = joint_pose_angles(skeleton, pose)
        edited = np.zeros(skeleton.num_bones, dtype=bool)
        edit = self._joint_edits.get(self._joint_edit_key(self.current_pose_frame))
        if edit is not None and pose is not None:
            for index, local in edit.locals.items():
                if index in pose.bone_locals and np.allclose(pose.bone_locals[index], local, atol=1e-7):
                    angles[index] = edit.angles[index]
                    edited[index] = True
        return angles, edited

    def select_joint(self, index: int) -> None:
        """Keep the rig-panel selector aligned with clicks in the viewport."""
        if 0 <= index < self._cmb_joint.count():
            self._cmb_joint.setCurrentIndex(index)

    def reset_pose_to_start(self, emit: bool = True) -> None:
        """Move the visible pose timeline back to frame 0 (the base pose)."""
        self.stop_animation(notify=emit)
        with QtCore.QSignalBlocker(self._slider_pose):
            self._slider_pose.setValue(0)
        self._update_pose_labels(0)
        if emit and self._rigged_mesh is not None:
            self.poseChanged.emit(0)

    @property
    def current_pose(self) -> Optional[Pose]:
        """The rendered pose: the animation pose while one is shown, else the timeline pose."""
        if self._rigged_mesh is None:
            return None
        if self._anim_active and self._anim_pose is not None:
            return self._anim_pose
        return self.pose_at_frame(self.current_pose_frame)

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self._lbl_status = QtWidgets.QLabel("No rigged mesh loaded")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self._lbl_status)

        # The panel is built as separate sections so the main window can place
        # each one in the workflow step that needs it:
        #   step_buttons    — "1 · Fit Base Pose" / "2 · Fit Joint Functions";
        #                     the main window drives them from its top bar
        #   motion_section  — joint-function settings and results (Motion)
        #   motion_advanced — morph method, morph keys, joint ranges, posing
        #   transport_bar   — animation playback, one row under the viewport
        #   export_section  — primitive set and Unity export (Export)
        # Standalone, the panel simply stacks them in this order.
        self.step_buttons = QtWidgets.QWidget(self)
        self.motion_section = QtWidgets.QWidget(self)
        self.motion_advanced = QtWidgets.QWidget(self)
        self.transport_bar = QtWidgets.QFrame(self)
        self.transport_bar.setObjectName("RigTransportBar")
        self.export_section = QtWidgets.QWidget(self)
        self._motion_layout = QtWidgets.QVBoxLayout(self.motion_section)
        self._motion_layout.setContentsMargins(0, 0, 0, 0)
        self._motion_layout.setSpacing(6)
        self._motion_adv_layout = QtWidgets.QVBoxLayout(self.motion_advanced)
        self._motion_adv_layout.setContentsMargins(0, 0, 0, 0)
        self._motion_adv_layout.setSpacing(8)
        self._export_layout = QtWidgets.QVBoxLayout(self.export_section)
        self._export_layout.setContentsMargins(0, 0, 0, 0)
        self._export_layout.setSpacing(6)

        self._build_workflow()
        self._build_pose_preview()
        self._build_animation()
        self._build_joint_ranges()
        self._build_morph_preview()
        self._build_primitive_set()

        self._btn_export = QtWidgets.QPushButton("Export for Unity (bone-local .json)")
        self._btn_export.setToolTip(
            "Older export: bone-local ellipsoids (and morph keys) as JSON for Unity.\n"
            "The primitive set above holds the same primitives with their joint curves.")
        self._btn_export.setEnabled(False)
        self._btn_export.clicked.connect(lambda: self.exportUnityRequested.emit())
        self._export_layout.addWidget(self._btn_export)

        for section in (self.step_buttons, self.motion_section, self.transport_bar,
                        self.motion_advanced, self.export_section):
            layout.addWidget(section)
        layout.addStretch()

    def _set_setting_row_visible(self, widget, visible: bool) -> None:
        """Show/hide the settings row of *widget* in whichever form holds it."""
        shown = self._row_widgets.get(widget, widget)
        for form in (self._workflow_form, self._workflow_adv_form):
            if form.indexOf(shown) >= 0:
                form.setRowVisible(shown, bool(visible))

    def is_setting_row_visible(self, widget) -> bool:
        """Whether *widget*'s settings row is shown (main or advanced form)."""
        shown = self._row_widgets.get(widget, widget)
        for form in (self._workflow_form, self._workflow_adv_form):
            if form.indexOf(shown) >= 0:
                return form.isRowVisible(shown)
        return False

    def _build_workflow(self):
        v = self._motion_layout
        # The workflow steps are explained by the main window's step bar; the
        # hint is kept (updated with the method) for a standalone panel.
        self._lbl_workflow_hint = QtWidgets.QLabel("", self)
        self._lbl_workflow_hint.setWordWrap(True)
        self._lbl_workflow_hint.setStyleSheet("font-size: 10px; color: gray;")
        self._lbl_workflow_hint.hide()

        form = QtWidgets.QFormLayout()
        self._workflow_form = form
        adv_form = QtWidgets.QFormLayout()
        self._workflow_adv_form = adv_form
        # Settings widgets shown through another widget (combo → segments).
        self._row_widgets: dict = {}
        self._cmb_morph_method = QtWidgets.QComboBox()
        self._cmb_morph_method.addItem("Joint functions · direct fit", "direct")
        self._cmb_morph_method.addItem("Morph keys · one fit per pose", "keys")
        self._cmb_morph_method.setToolTip(
            "How step 2 makes the primitives follow the joints:\n"
            "Joint functions · direct fit: one small polynomial per primitive of its nearby joint "
            "rotations, fitted directly to the skinned mesh in many random poses inside the joint "
            "limits (several axes per joint, left and right independent). No morph keys.\n"
            "Morph keys · one fit per pose: fit every joint-range pose on its own and blend the "
            "stored keys at runtime (joint functions are then regressed from the keys).")
        adv_form.addRow("Morph method:", self._cmb_morph_method)
        self._spin_morph_steps = QtWidgets.QSpinBox()
        self._spin_morph_steps.setRange(10, 100000)
        self._spin_morph_steps.setSingleStep(100)
        self._spin_morph_steps.setValue(1000)
        self._spin_morph_steps.setToolTip(
            "Optimizer steps for each morph pose fit (the base pose uses the main Steps)")
        form.addRow("Steps per morph pose:", self._spin_morph_steps)
        self._spin_function_poses = QtWidgets.QSpinBox()
        self._spin_function_poses.setRange(20, 5000)
        self._spin_function_poses.setSingleStep(50)
        self._spin_function_poses.setValue(1000)
        self._spin_function_poses.setToolTip(
            "Random multi-axis training poses inside the joint limits ('Range coverage' below); "
            "more poses generalize better and cost only sampling time")
        form.addRow("Random poses:", self._spin_function_poses)
        self._spin_function_steps = QtWidgets.QSpinBox()
        self._spin_function_steps.setRange(100, 100000)
        self._spin_function_steps.setSingleStep(500)
        self._spin_function_steps.setValue(6000)
        self._spin_function_steps.setToolTip(
            "Optimizer steps of the direct fit (each step uses 8 of the random poses).\n"
            "With auto-stop this is the maximum.")
        adv_form.addRow("Max. fit steps:", self._spin_function_steps)
        self._cmb_function_form = QtWidgets.QComboBox()
        self._cmb_function_form.addItem("Polynomial", 0)
        self._cmb_function_form.addItem("Neural · 16 units", 16)
        self._cmb_function_form.addItem("Neural · 32 units", 32)
        self._cmb_function_form.setToolTip(
            "Form of each primitive's joint function.\n"
            "Polynomial: linear in 13 quaternion features per nearby joint; joints add up "
            "independently.\n"
            "Neural: the same features pass one layer of tanh units first, so joints can "
            "interact and responses can bend and saturate.\n"
            "Measured on random poses (T-Pose rig), error / size / runtime per frame:\n"
            "  Polynomial: reference / 1× / 1×\n"
            "  Neural · 16 units: −5 % / ~1.8× / ~2×\n"
            "  Neural · 32 units: −7 % / ~3.5× / ~4×\n"
            "Unity and the Blender add-on read all three; older readers refuse neural sets.")
        self._cmb_function_form.setCurrentIndex(self._cmb_function_form.findData(32))
        # Shown as three segments; the (hidden) combo keeps the value.
        self._function_form_seg = segmented_for_combo(
            self._cmb_function_form, ["Polynomial", "Neural 16", "Neural 32"])
        self._cmb_function_form.setParent(self)
        self._cmb_function_form.hide()
        self._row_widgets[self._cmb_function_form] = self._function_form_seg
        form.addRow("Function form:", self._function_form_seg)
        self._chk_function_autostop = QtWidgets.QCheckBox("Stop at plateau")
        self._chk_function_autostop.setChecked(True)
        self._chk_function_autostop.setToolTip(
            "Keep the learning rate constant until the validation error fell by less than 1 % "
            "over the last 500 steps, then let it decay over 500 more steps and stop. "
            "'Fit steps' is the maximum (most fits stop at ~3000-3600).\n"
            "Off: the learning rate follows a cosine over all 'Fit steps'.")
        form.addRow("Auto-stop:", self._chk_function_autostop)
        self._cmb_base_method = QtWidgets.QComboBox()
        self._cmb_base_method.addItem("Bind pose", "bind")
        self._cmb_base_method.addItem("Multi-pose", "multi_pose")
        self._cmb_base_method.addItem("Multi-pose shapes", "multi_pose_shape")
        self._cmb_base_method.setToolTip(
            "Layout of the base before its joint functions are fitted.\n"
            "Bind pose: the base as fitted at the bind pose.\n"
            "Multi-pose: fit the base on the bind pose and random poses at once, with the "
            "primitives following their bones rigidly. Three rounds remove the 10 primitives "
            "that cover the least skin in all poses and halve the 10 with the most error "
            "(mirror twins together, same primitive count); each primitive also learns which "
            "bones it follows. The shapes are then refitted at the bind pose.\n"
            "Multi-pose shapes: the same, but the shapes stay fitted to all poses "
            "(bind pose 75 % of the weight). Best when the primitives move without joint "
            "functions.\n"
            "Measured with joint functions (T-Pose rig, 3 seeds): Multi-pose random poses "
            "−12 %, clips −12 %, bind pose −20 %; Multi-pose shapes −11 % / −11 % / ±0, "
            "without joint functions −44 % in motion. SMPL-X: −17 %. Takes ~20-30 s more; "
            "a rerun starts again from the bind-pose base.")
        self._base_method_seg = segmented_for_combo(
            self._cmb_base_method, ["Bind pose", "Multi-pose", "Multi-pose shapes"])
        self._cmb_base_method.setParent(self)
        self._cmb_base_method.hide()
        self._row_widgets[self._cmb_base_method] = self._base_method_seg
        form.addRow("Base layout:", self._base_method_seg)
        self._spin_function_split = QtWidgets.QSpinBox()
        self._spin_function_split.setRange(0, 500)
        self._spin_function_split.setSingleStep(10)
        self._spin_function_split.setValue(40)
        self._spin_function_split.setPrefix("+")
        self._spin_function_split.setSuffix(" primitives")
        self._spin_function_split.setSpecialValueText("off")
        self._spin_function_split.setToolTip(
            "Motion split: after a first fit, halve the primitives that cause the most error in "
            "motion (mirror twins together), refit the bind pose and fit the joint functions of "
            "the larger base. Adds this many primitives (at most a quarter of the base); a rerun "
            "starts again from the unsplit base.\n"
            "T-Pose rig, +40 to 207: error on real clips −19 %, on random poses −18 %, "
            "at the bind pose −26 %; the fit takes ~30 instead of ~12 s. The primitives stay "
            "convex superquadrics.\n"
            "off: fit the base as it is.")
        form.addRow("Motion split:", self._spin_function_split)
        v.addLayout(form)
        self._motion_adv_layout.addLayout(adv_form)

        self._btn_workflow = QtWidgets.QPushButton("▶ Fit Base + Morph Poses")
        self._btn_workflow.setToolTip(
            "Fit the base pose, then every joint-range pose as a morph key, then save")
        self._btn_workflow.clicked.connect(lambda: self.fitRequested.emit(True, True))
        # The whole chain (base, then motion); the main window's top bar
        # drives it as "Fit all", like the two step buttons below.

        row = QtWidgets.QHBoxLayout(self.step_buttons)
        row.setContentsMargins(0, 0, 0, 0)
        self._btn_fit_base = QtWidgets.QPushButton("1 · Fit Base Pose")
        self._btn_fit_base.setToolTip(
            "Fit the bind pose from scratch and assign the primitives to bones")
        self._btn_fit_base.clicked.connect(lambda: self.fitRequested.emit(True, False))
        row.addWidget(self._btn_fit_base)
        self._btn_fit_morphs = QtWidgets.QPushButton("2 · Fit Morph Poses")
        self._btn_fit_morphs.setToolTip(
            "Fit the joint-range poses from the current base fit and save the morph fit")
        self._btn_fit_morphs.clicked.connect(lambda: self.fitRequested.emit(False, True))
        row.addWidget(self._btn_fit_morphs)
        row.addWidget(self._btn_workflow)
        self._cmb_morph_method.currentIndexChanged.connect(self._on_morph_method_changed)
        self._on_morph_method_changed()

        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        v.addWidget(self._progress)
        # Live quality of a running joint-function fit (hidden otherwise).
        self._lbl_fit_live = QtWidgets.QLabel("")
        self._lbl_fit_live.setWordWrap(True)
        self._lbl_fit_live.setStyleSheet("font-size: 10px;")
        self._lbl_fit_live.setVisible(False)
        v.addWidget(self._lbl_fit_live)

        self._lbl_bones = QtWidgets.QLabel("")
        self._lbl_bones.setWordWrap(True)
        self._lbl_bones.setStyleSheet("font-size: 10px; color: gray;")
        v.addWidget(self._lbl_bones)

    def _workflow_label(self) -> str:
        return ("▶ Fit Base + Joint Functions" if self.morph_method == "direct"
                else "▶ Fit Base + Morph Poses")

    def _on_morph_method_changed(self, *_):
        """Show the settings of the chosen morph method and name the steps after it."""
        direct = self.morph_method == "direct"
        show = self._set_setting_row_visible
        show(self._spin_morph_steps, not direct)
        show(self._spin_function_poses, direct)
        show(self._spin_function_steps, direct)
        show(self._cmb_function_form, direct)
        show(self._chk_function_autostop, direct)
        show(self._cmb_base_method, direct)
        show(self._spin_function_split, direct)
        if direct:
            self._lbl_workflow_hint.setText(
                "1. Fit the base pose (main Steps / LR).\n"
                "2. Fit the joint functions directly on random poses inside the joint limits; "
                "the primitive set is saved automatically.")
            self._btn_fit_morphs.setText("2 · Fit Joint Functions")
            self._btn_fit_morphs.setToolTip(
                "Fit the joint functions of the current base fit on random poses and save the "
                "primitive set")
            self._btn_workflow.setToolTip(
                "Fit the base pose, then the joint functions on random poses, then save")
        else:
            self._lbl_workflow_hint.setText(
                "1. Fit the base pose (main Steps / LR).\n"
                "2. Fit the nearby joint-range poses as morph keys; "
                "the morph fit is saved automatically.")
            self._btn_fit_morphs.setText("2 · Fit Morph Poses")
            self._btn_fit_morphs.setToolTip(
                "Fit the joint-range poses from the current base fit and save the morph fit")
            self._btn_workflow.setToolTip(
                "Fit the base pose, then every joint-range pose as a morph key, then save")
        if not self._pose_training_running:
            self._btn_workflow.setText(self._workflow_label())

    def _build_pose_preview(self):
        group = QtWidgets.QGroupBox("Pose preview")
        layout = QtWidgets.QVBoxLayout(group)
        layout.setSpacing(4)
        pose_row = QtWidgets.QHBoxLayout()
        pose_row.addWidget(QtWidgets.QLabel("Pose:"))
        self._slider_pose = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._slider_pose.setRange(0, 0)
        self._slider_pose.setValue(0)
        self._slider_pose.setEnabled(False)
        self._slider_pose.setToolTip("Preview the joint-range poses (0 = base pose)")
        self._slider_pose.valueChanged.connect(self._on_pose_changed)
        pose_row.addWidget(self._slider_pose, 1)
        self._lbl_pose = QtWidgets.QLabel("0 / 0")
        self._lbl_pose.setFixedWidth(80)
        pose_row.addWidget(self._lbl_pose)
        layout.addLayout(pose_row)

        self._lbl_pose_name = QtWidgets.QLabel("")
        self._lbl_pose_name.setStyleSheet("font-size: 11px; color: gray;")
        layout.addWidget(self._lbl_pose_name)

        joint_row = QtWidgets.QHBoxLayout()
        joint_row.addWidget(QtWidgets.QLabel("Joint:"))
        self._cmb_joint = QtWidgets.QComboBox()
        self._cmb_joint.setMinimumWidth(0)
        self._cmb_joint.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._cmb_joint.setMinimumContentsLength(12)
        self._cmb_joint.setEnabled(False)
        self._cmb_joint.activated.connect(lambda i: self.jointEditRequested.emit(i))
        joint_row.addWidget(self._cmb_joint, 1)
        self._btn_edit_joint = QtWidgets.QPushButton("Rotate…")
        self._btn_edit_joint.setEnabled(False)
        self._btn_edit_joint.setToolTip(
            "Open live joint rotation and range controls in the 3-D viewer")
        self._btn_edit_joint.clicked.connect(
            lambda: self.jointEditRequested.emit(self._cmb_joint.currentIndex()))
        joint_row.addWidget(self._btn_edit_joint)
        layout.addLayout(joint_row)
        self._motion_adv_layout.addWidget(group)

    def _build_animation(self):
        """Animation playback as one row (the main window puts it under the viewport)."""
        bar = self.transport_bar
        bar.setToolTip("Animation preview: nothing is fitted while playing. The Pose Error "
                       "analysis panel shows the error of no morph, morph keys and joint "
                       "functions live.")
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(6, 4, 6, 4)
        row.setSpacing(6)
        self._btn_play = QtWidgets.QPushButton("▶ Play")
        self._btn_play.setToolTip("Play the clip; the primitives follow the selected morph model live")
        self._btn_play.clicked.connect(self.toggle_animation)
        row.addWidget(self._btn_play)
        self._btn_stop_anim = QtWidgets.QPushButton("■")
        self._btn_stop_anim.setToolTip("Stop and return to the timeline pose")
        self._btn_stop_anim.setFixedWidth(32)
        self._btn_stop_anim.clicked.connect(lambda: self.stop_animation())
        row.addWidget(self._btn_stop_anim)

        self._cmb_clip = QtWidgets.QComboBox()
        self._cmb_clip.setMinimumWidth(0)
        self._cmb_clip.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._cmb_clip.setMinimumContentsLength(12)
        self._cmb_clip.setToolTip("Random motion: random poses inside the joint limits, several axes "
                                  "per joint at once. Clips come from the pose library.")
        self._cmb_clip.currentIndexChanged.connect(self._on_clip_changed)
        row.addWidget(self._cmb_clip)
        self._btn_new_motion = QtWidgets.QPushButton("New")
        self._btn_new_motion.setToolTip("Generate a different random motion")
        self._btn_new_motion.clicked.connect(self._on_new_random_motion)
        row.addWidget(self._btn_new_motion)

        self._slider_anim = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._slider_anim.setRange(0, 1000)
        self._slider_anim.setToolTip("Scrub through the clip")
        self._slider_anim.valueChanged.connect(self._on_animation_scrubbed)
        row.addWidget(self._slider_anim, 1)
        self._lbl_anim = QtWidgets.QLabel("0.0 / 0.0 s")
        self._lbl_anim.setFixedWidth(80)
        row.addWidget(self._lbl_anim)

        self._spin_anim_speed = QtWidgets.QDoubleSpinBox()
        self._spin_anim_speed.setRange(.05, 5)
        self._spin_anim_speed.setDecimals(2)
        self._spin_anim_speed.setSingleStep(.25)
        self._spin_anim_speed.setValue(1)
        self._spin_anim_speed.setSuffix("×")
        self._spin_anim_speed.setToolTip("Playback speed")
        row.addWidget(self._spin_anim_speed)

        row.addWidget(QtWidgets.QLabel("Morph:"))
        self._cmb_anim_show = QtWidgets.QComboBox()
        self._cmb_anim_show.addItem("Morph keys", "keys")
        self._cmb_anim_show.addItem("Joint functions", "function")
        self._cmb_anim_show.addItem("No morph", "none")
        self._cmb_anim_show.setToolTip(
            "What drives the primitives in any pose (switchable at any time):\n"
            "Morph keys: blend of the stored per-pose fits.\n"
            "Joint functions: function of the nearby joint rotations.\n"
            "No morph: the base primitives, only skinned.\n"
            "Same setting as 'Pose-driven primitive morphing' and 'Model' in Morph fit.")
        self._cmb_anim_show.currentIndexChanged.connect(self._on_anim_show_changed)
        row.addWidget(self._cmb_anim_show)

    def _build_joint_ranges(self):
        group = QtWidgets.QGroupBox("Joint-range poses")
        form = QtWidgets.QFormLayout(group)
        self._spin_sweep_step = QtWidgets.QDoubleSpinBox()
        self._spin_sweep_step.setRange(5, 90)
        self._spin_sweep_step.setDecimals(1)
        self._spin_sweep_step.setSingleStep(5)
        self._spin_sweep_step.setSuffix("°")
        self._spin_sweep_step.setValue(30)
        self._spin_sweep_step.setKeyboardTracking(False)
        self._spin_sweep_step.setToolTip(
            "Angle between neighbouring poses; each pose starts from an adjacent, already fitted one")
        form.addRow("Angle step:", self._spin_sweep_step)
        self._spin_sweep_coverage = QtWidgets.QDoubleSpinBox()
        self._spin_sweep_coverage.setRange(5, 100)
        self._spin_sweep_coverage.setDecimals(0)
        self._spin_sweep_coverage.setSuffix("%")
        self._spin_sweep_coverage.setValue(90)
        self._spin_sweep_coverage.setKeyboardTracking(False)
        self._spin_sweep_coverage.setToolTip(
            "Share of each joint range to sample, including its covered endpoints "
            "(joint sweep and the random poses of the direct joint-function fit)")
        form.addRow("Range coverage:", self._spin_sweep_coverage)
        self._spin_sweep_passes = QtWidgets.QSpinBox()
        self._spin_sweep_passes.setRange(1, 12)
        self._spin_sweep_passes.setValue(4)
        form.addRow("Recombined passes:", self._spin_sweep_passes)
        self._chk_sweep_roots = QtWidgets.QCheckBox("Include root rotations")
        self._chk_sweep_roots.setToolTip("Root orientation normally moves the whole model without deforming it")
        form.addRow(self._chk_sweep_roots)
        self._lbl_sweep = QtWidgets.QLabel("Load a rig to generate poses from its joint ranges.")
        self._lbl_sweep.setWordWrap(True)
        form.addRow(self._lbl_sweep)
        self._motion_adv_layout.addWidget(group)
        for widget in (self._spin_sweep_step, self._spin_sweep_coverage, self._spin_sweep_passes):
            widget.valueChanged.connect(self._update_systematic_summary)
        self._chk_sweep_roots.toggled.connect(self._update_systematic_summary)

    def _build_morph_preview(self):
        morph = QtWidgets.QGroupBox("Morph fit")
        form = QtWidgets.QFormLayout(morph)
        self._chk_morph_preview = QtWidgets.QCheckBox("Pose-driven primitive morphing")
        self._chk_morph_preview.setChecked(True)
        self._chk_morph_preview.setToolTip("Drive trained morph shapes from live joint rotations, including manual poses")
        form.addRow(self._chk_morph_preview)
        self._cmb_morph_model = QtWidgets.QComboBox()
        self._cmb_morph_model.addItem("Morph keys (pose blend)", "keys")
        self._cmb_morph_model.addItem("Joint functions (polynomial)", "function")
        self._cmb_morph_model.setToolTip(
            "Morph keys: blend the stored per-pose fits (the settings below).\n"
            "Joint functions: one small polynomial per primitive of the rotations of its "
            "nearby joints (no key database at runtime), fitted directly on random poses "
            "(Morph method) or regressed from the stored keys.")
        form.addRow("Model:", self._cmb_morph_model)
        self._spin_morph_context = QtWidgets.QSpinBox()
        self._spin_morph_context.setRange(0, 4)
        self._spin_morph_context.setValue(1)
        self._spin_morph_context.setToolTip("0: assigned bone; 1: also direct parent and child rotations")
        form.addRow("Joint context:", self._spin_morph_context)
        self._spin_morph_falloff = QtWidgets.QDoubleSpinBox()
        self._spin_morph_falloff.setRange(.1, 100)
        self._spin_morph_falloff.setValue(8)
        self._spin_morph_falloff.setKeyboardTracking(False)
        form.addRow("Pose falloff:", self._spin_morph_falloff)
        self._spin_morph_smoothing = QtWidgets.QDoubleSpinBox()
        self._spin_morph_smoothing.setRange(0, 2)
        self._spin_morph_smoothing.setDecimals(2)
        self._spin_morph_smoothing.setSingleStep(.02)
        self._spin_morph_smoothing.setValue(.12)
        self._spin_morph_smoothing.setSuffix(" s")
        self._spin_morph_smoothing.setKeyboardTracking(False)
        self._spin_morph_smoothing.setToolTip("Time to reach 90% of a new morph blend; 0 updates immediately")
        form.addRow("Transition:", self._spin_morph_smoothing)
        self._lbl_morph = QtWidgets.QLabel("No trained morph fit loaded")
        self._lbl_morph.setWordWrap(True)
        self._motion_layout.addWidget(self._lbl_morph)
        self._lbl_function = QtWidgets.QLabel("")
        self._lbl_function.setWordWrap(True)
        self._lbl_function.setStyleSheet("font-size: 10px; color: gray;")
        self._motion_layout.addWidget(self._lbl_function)
        row = QtWidgets.QHBoxLayout()
        self._btn_save_morph = QtWidgets.QPushButton("Save as…")
        self._btn_save_morph.setEnabled(False)
        self._btn_save_morph.clicked.connect(self.saveMorphRequested)
        row.addWidget(self._btn_save_morph)
        self._btn_load_morph = QtWidgets.QPushButton("Load…")
        self._btn_load_morph.clicked.connect(self.loadMorphRequested)
        row.addWidget(self._btn_load_morph)
        form.addRow(row)
        self._motion_adv_layout.addWidget(morph)
        # The animation's "Show" choice is a view of these two controls.
        self._chk_morph_preview.toggled.connect(self._sync_anim_show)
        self._cmb_morph_model.currentIndexChanged.connect(self._sync_anim_show)
        self._sync_anim_show()
        self._chk_morph_preview.toggled.connect(self.morphPreviewChanged)
        self._cmb_morph_model.currentIndexChanged.connect(self.morphPreviewChanged)
        for widget in (self._spin_morph_context, self._spin_morph_falloff, self._spin_morph_smoothing):
            widget.valueChanged.connect(self.morphPreviewChanged)
        self._set_rig_controls_enabled(False)

    def _set_rig_controls_enabled(self, enabled: bool) -> None:
        for widget in self._rig_controls():
            widget.setEnabled(enabled)
        # Built after the morph group, so it may not exist on the first call.
        open_set = getattr(self, "_btn_open_set", None)
        if open_set is not None:
            open_set.setEnabled(enabled)

    def _rig_controls(self):
        return (self._cmb_joint, self._btn_edit_joint, self._btn_workflow,
                self._btn_fit_base, self._btn_fit_morphs, self._spin_morph_steps,
                self._cmb_morph_method, self._spin_function_poses, self._spin_function_steps,
                self._cmb_function_form, self._chk_function_autostop, self._cmb_base_method,
                self._spin_function_split,
                self._spin_sweep_step, self._spin_sweep_coverage,
                self._spin_sweep_passes, self._chk_sweep_roots, self._btn_load_morph,
                self._cmb_clip, self._btn_new_motion, self._btn_play, self._btn_stop_anim,
                self._spin_anim_speed, self._slider_anim, self._cmb_anim_show)

    # ── Settings ─────────────────────────────────────────────────────

    def pose_tool_setting_specs(self):
        return [
            ("systematic_step", self._spin_sweep_step, "float"),
            ("systematic_coverage", self._spin_sweep_coverage, "float"),
            ("systematic_passes", self._spin_sweep_passes, "int"),
            ("systematic_roots", self._chk_sweep_roots, "bool"),
            ("morph_steps", self._spin_morph_steps, "int"),
            ("morph_method", self._cmb_morph_method, "combo_data"),
            ("function_poses", self._spin_function_poses, "int"),
            ("function_steps", self._spin_function_steps, "int"),
            ("function_form", self._cmb_function_form, "combo_data"),
            ("function_auto_stop", self._chk_function_autostop, "bool"),
            ("function_split", self._spin_function_split, "int"),
            ("function_base_method", self._cmb_base_method, "combo_data"),
            ("morph_preview", self._chk_morph_preview, "bool"),
            ("morph_context", self._spin_morph_context, "int"),
            ("morph_falloff", self._spin_morph_falloff, "float"),
            ("morph_smoothing", self._spin_morph_smoothing, "float"),
            ("morph_model", self._cmb_morph_model, "combo_data"),
            ("animation_speed", self._spin_anim_speed, "float"),
        ]

    def systematic_settings(self):
        return SystematicPoseSettings(angle_step=self._spin_sweep_step.value(),
            coverage=self._spin_sweep_coverage.value() / 100,
            passes=self._spin_sweep_passes.value(), include_roots=self._chk_sweep_roots.isChecked())

    def morph_settings(self):
        return MorphSettings(context_depth=self._spin_morph_context.value(),
            falloff=self._spin_morph_falloff.value(), smoothing_time=self._spin_morph_smoothing.value())

    @property
    def morph_preview_enabled(self):
        return self._chk_morph_preview.isChecked()

    @property
    def morph_method(self) -> str:
        """Step 2 of the workflow: ``"direct"`` (joint functions) or ``"keys"`` (per-pose fits)."""
        return self._cmb_morph_method.currentData() or "direct"

    def set_morph_method(self, method: str) -> None:
        index = self._cmb_morph_method.findData(method)
        if index >= 0:
            self._cmb_morph_method.setCurrentIndex(index)

    def direct_fit_values(self) -> dict:
        """Panel values of the direct joint-function fit (coverage shared with the sweep)."""
        return {"poses": int(self._spin_function_poses.value()),
                "steps": int(self._spin_function_steps.value()),
                "hidden": int(self._cmb_function_form.currentData() or 0),
                "auto_stop": bool(self._chk_function_autostop.isChecked()),
                "split": int(self._spin_function_split.value()),
                "base_method": str(self._cmb_base_method.currentData() or "bind"),
                "coverage": float(self._spin_sweep_coverage.value()) / 100.0}

    def set_function_fit_info(self, text: str, path=None) -> None:
        """Show a finished direct fit (and where it was saved) in the morph-fit group."""
        self._lbl_morph.setText(text + (f" · saved → {Path(path).name}" if path is not None else ""))
        self._lbl_morph.setToolTip("" if path is None else str(path))

    @property
    def morph_model(self) -> str:
        """``"keys"`` (pose blend) or ``"function"`` (joint functions)."""
        return self._cmb_morph_model.currentData() or "keys"

    def set_function_summary(self, text: str) -> None:
        self._lbl_function.setText(text)

    def set_morph_model(self, model: str) -> None:
        """Select ``"keys"`` or ``"function"`` (e.g. after opening a set with curves)."""
        index = self._cmb_morph_model.findData(model)
        if index >= 0:
            self._cmb_morph_model.setCurrentIndex(index)

    @property
    def morph_display(self) -> str:
        """What drives the shown primitives: ``"keys"``, ``"function"`` or ``"none"``."""
        return self.morph_model if self.morph_preview_enabled else "none"

    def set_morph_display(self, display: str) -> None:
        """Select ``"keys"``, ``"function"`` or ``"none"`` (same state as Morph fit)."""
        index = self._cmb_anim_show.findData(display)
        if index >= 0:
            self._cmb_anim_show.setCurrentIndex(index)

    def _on_anim_show_changed(self, *_):
        display = self._cmb_anim_show.currentData() or "keys"
        if display == "none":
            self._chk_morph_preview.setChecked(False)
            return
        # Model first, then enable, so the last re-render shows the final choice.
        self.set_morph_model(display)
        if not self._chk_morph_preview.isChecked():
            self._chk_morph_preview.setChecked(True)

    def _sync_anim_show(self, *_):
        combo = getattr(self, "_cmb_anim_show", None)
        if combo is None:
            return
        index = combo.findData(self.morph_display)
        if index >= 0 and index != combo.currentIndex():
            with QtCore.QSignalBlocker(combo):
                combo.setCurrentIndex(index)

    def _build_primitive_set(self):
        group = QtWidgets.QGroupBox("Saved sets")
        v = QtWidgets.QVBoxLayout(group)
        v.setSpacing(4)
        hint = QtWidgets.QLabel(
            "Primitives + joint curves in one file. Unity: add EllipSDFPrimitiveSet "
            "to the character to place and drive them.")
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 10px; color: gray;")
        v.addWidget(hint)
        row = QtWidgets.QHBoxLayout()
        self._btn_save_set = QtWidgets.QPushButton("💾 Save set…")
        self._btn_save_set.setToolTip(
            "Save the primitives with their joint curves (Ctrl+S)")
        self._btn_save_set.setEnabled(False)
        self._btn_save_set.clicked.connect(lambda: self.savePrimitiveSetRequested.emit())
        row.addWidget(self._btn_save_set)
        self._btn_open_set = QtWidgets.QPushButton("📂 Open set…")
        self._btn_open_set.setToolTip(
            "Open a saved primitive set onto this rig (Ctrl+O)")
        self._btn_open_set.setEnabled(False)
        self._btn_open_set.clicked.connect(lambda: self.openPrimitiveSetRequested.emit())
        row.addWidget(self._btn_open_set)
        v.addLayout(row)
        self._export_layout.addWidget(group)

    # ── Joint-range poses ────────────────────────────────────────────

    def _systematic_preview_plan(self):
        skeleton = self._rigged_mesh.skeleton
        settings = self.systematic_settings()
        signature = systematic_pose_signature(skeleton, settings)
        if signature != self._systematic_signature:
            self._systematic_preview = generate_systematic_poses(skeleton, settings)
            self._systematic_signature = signature
        return self._systematic_preview

    def _update_systematic_summary(self, *_):
        """Re-generate the joint-range poses after a setting or range changed.

        The plan stays frozen while a fit is running; it is refreshed when the
        fit ends.
        """
        if self._rigged_mesh is None:
            return
        plan = self._systematic_preview_plan()
        self._lbl_sweep.setText(f"{len(plan.poses)} poses · {plan.joint_count} joints · "
            f"{plan.channel_count} axes")
        if self._pose_training_running or plan is self._systematic_plan:
            return
        self._systematic_plan = plan
        # Edits belonged to frames of the previous plan.
        self._joint_edits = {key: edit for key, edit in self._joint_edits.items()
                             if key[0] != self.SYSTEMATIC}
        if self._source == self.SYSTEMATIC:
            self._refresh_slider_for_source(keep_index=True)

    def generate_systematic_source(self):
        """Select the up-to-date joint-range poses; False if none can move."""
        if self._rigged_mesh is None or self._pose_training_running:
            return False
        self._update_systematic_summary()
        if self._source != self.SYSTEMATIC:
            self._source = self.SYSTEMATIC
            self._refresh_slider_for_source()
        return self._systematic_plan.channel_count > 0

    # ── Public methods ───────────────────────────────────────────────

    def set_morph_library_count(self, count):
        self._morph_key_count = int(count)
        self._btn_save_morph.setEnabled(count > 0 and not self._pose_training_running)
        self._lbl_morph.setText(f"{count} trained pose keys · live joint-driven shapes" if count
                                else "No trained morph fit loaded")

    def set_morph_saved_path(self, path) -> None:
        self._lbl_morph.setText(
            f"{self._morph_key_count} trained pose keys · saved → {Path(path).name}")
        self._lbl_morph.setToolTip(str(path))

    def set_rigged_mesh(self, rigged_mesh: RiggedMesh):
        """Set a loaded rigged mesh and update UI."""
        self._rigged_mesh = rigged_mesh
        self._pose_training_running = False
        self._joint_edits.clear()
        self._source = self.SYSTEMATIC
        self._systematic_plan = self._systematic_preview = self._systematic_signature = None
        self._mapper = BoneEllipsoidMapper(rigged_mesh.skeleton)
        self._bone_local = None
        self.stop_animation(notify=False)
        self._btn_export.setEnabled(False)
        self._lbl_bones.setText("")
        self._library_clips = pose_library.load_all_clips(
            rigged_mesh.skeleton, self._pose_dir,
        )

        n_bones = rigged_mesh.skeleton.num_bones
        self._cmb_joint.clear()
        for bone in rigged_mesh.skeleton.bones:
            self._cmb_joint.addItem(bone.name.rsplit(":", 1)[-1])
            self._cmb_joint.setItemData(self._cmb_joint.count() - 1, bone.name, QtCore.Qt.ToolTipRole)
        self._set_rig_controls_enabled(n_bones > 0)
        self.set_morph_library_count(0)
        self._update_systematic_summary()
        self._rebuild_tracks()

        self._lbl_status.setText(
            f"Rig: {rigged_mesh.mesh_name} | {n_bones} bones")
        self._lbl_status.setStyleSheet("color: green; font-size: 11px;")

        self._refresh_slider_for_source()

        self.rigLoaded.emit(rigged_mesh)

    def set_bone_local(self, bone_local: BoneLocalEllipsoids | None):
        """Update bone-local params (after assignment or training)."""
        self._bone_local = bone_local
        self.set_morph_library_count(0)
        self._btn_export.setEnabled(bone_local is not None)
        self._btn_save_set.setEnabled(bone_local is not None)

        if self._mapper:
            self._mapper._bone_local = bone_local
        if bone_local is None:
            self._lbl_bones.setText("")
            return
        if self._mapper:
            bone_counts: dict[str, int] = {}
            for i in range(bone_local.num_ellipsoids):
                name = self._mapper.get_bone_name(i)
                bone_counts[name] = bone_counts.get(name, 0) + 1
            summary = ", ".join(f"{n}:{c}" for n, c in
                                sorted(bone_counts.items(), key=lambda x: -x[1]))
            self._lbl_bones.setText(f"Base pose: {bone_local.num_ellipsoids} primitives · {summary}")

    def set_auto_pipeline_running(self, running: bool):
        """Freeze pose authoring while a base or morph fit is running."""
        if running:
            self.stop_animation()
        self._pose_training_running = bool(running)
        has_rig = self._rigged_mesh is not None
        self._set_rig_controls_enabled(not running and has_rig)
        self._btn_save_morph.setEnabled(not running and self._morph_key_count > 0)
        self._slider_pose.setEnabled(not running and len(self.active_poses) > 1)
        self._btn_workflow.setText("⏳ Running…" if running else self._workflow_label())
        if not running:
            self._update_systematic_summary()

    def set_progress(self, value: int, maximum: int = 100):
        """Update progress bar."""
        self._progress.setRange(0, maximum)
        self._progress.setValue(value)
        self._progress.setVisible(value < maximum)

    def set_fit_live_text(self, text: str) -> None:
        """Live quality readout under the progress bar; empty hides it."""
        self._lbl_fit_live.setText(text)
        self._lbl_fit_live.setVisible(bool(text))

    def show_training_pose(self, index: int, pose_name: str | None = None) -> None:
        """Follow the worker's target without triggering another pose render."""
        count = len(self.active_poses)
        index = int(np.clip(index, 0, max(0, count - 1)))
        with QtCore.QSignalBlocker(self._slider_pose):
            self._slider_pose.setValue(index)
        self._update_pose_labels(index)
        if pose_name is not None:
            self._lbl_pose_name.setText(f"Pose: {pose_name}")

    def get_deformed_mesh(self, pose_index: float = -1.0) -> Optional[np.ndarray]:
        """Return deformed vertices for the given pose (or current)."""
        if self._rigged_mesh is None:
            return None

        if pose_index < 0:
            pose_index = self.current_pose_frame

        rm = self._rigged_mesh
        pose = self.pose_at_frame(float(pose_index))
        skin_mats = rm.skeleton.compute_skin_matrices(pose)
        return deform_mesh(
            rm.vertices, rm.skin_joints, rm.skin_weights, skin_mats,
        )

    def get_world_ellipsoids(
        self, pose_index: float = -1.0,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return (centers, radii, rotations) in world space for the given pose."""
        if self._mapper is None or self._bone_local is None:
            return None
        if self._rigged_mesh is None:
            return None

        if pose_index < 0:
            pose_index = self.current_pose_frame

        pose = self.pose_at_frame(float(pose_index))
        return self._mapper.local_to_world_np(self._bone_local, pose)

    def select_source(self, source) -> bool:
        """Select a pose source for the Unity API (native, joint ranges or a clip)."""
        if source is None:
            return True
        text = str(source).strip()
        if not text:
            return True
        lowered = text.lower()
        if lowered in ("native", "mesh", "mesh animation", "[mesh animation]"):
            target = self.NATIVE
        elif lowered in ("systematic", "joint ranges", "[joint ranges]"):
            target = self.SYSTEMATIC
        else:
            target = None
            for clip in self._library_clips:
                label = clip.name if len(clip.poses) == 1 else f"{clip.name} ({len(clip.poses)} frames)"
                if lowered in (clip.name.lower(), label.lower()):
                    target = clip.name
                    break
            if target is None:
                return False
        if target != self._source:
            self.stop_animation(notify=False)
            self._source = target
            self._refresh_slider_for_source()
        return True

    # ── Animation preview ──

    @property
    def animation_active(self) -> bool:
        """An animation pose (playing or paused) replaces the timeline pose."""
        return self._anim_active

    @property
    def animation_playing(self) -> bool:
        return self._anim_timer.isActive()

    @property
    def animation_track(self) -> Optional[AnimationTrack]:
        key = self._cmb_clip.currentData()
        if key is None or self._rigged_mesh is None:
            return None
        if key == "random" and key not in self._tracks:
            self._tracks[key] = random_motion(self._rigged_mesh.skeleton, seed=self._random_seed,
                                              include_roots=self._chk_sweep_roots.isChecked())
        return self._tracks.get(key)

    def _rebuild_tracks(self) -> None:
        self._tracks = {}
        with QtCore.QSignalBlocker(self._cmb_clip):
            self._cmb_clip.clear()
            if self._rigged_mesh is None:
                return
            self._cmb_clip.addItem("Random motion (joint limits)", "random")
            if len(self._rigged_mesh.poses) > 1:
                self._tracks["mesh"] = AnimationTrack("Mesh animation", list(self._rigged_mesh.poses), 10.0)
                self._cmb_clip.addItem(f"Mesh animation ({len(self._rigged_mesh.poses)} frames)", "mesh")
            for clip in self._library_clips:
                if len(clip.poses) > 1:
                    key = f"clip:{clip.name}"
                    self._tracks[key] = AnimationTrack(clip.name, list(clip.poses), 10.0)
                    self._cmb_clip.addItem(f"{clip.name} ({len(clip.poses)} frames)", key)
        self._update_animation_label()

    def toggle_animation(self) -> None:
        if self.animation_playing:
            self.pause_animation()
        else:
            self.play_animation()

    def play_animation(self) -> bool:
        track = self.animation_track
        if track is None or self._pose_training_running or not self.is_active:
            return False
        was_active = self._anim_active
        self._anim_active = True
        self._anim_last = time.perf_counter()
        self._anim_timer.start()
        self._btn_play.setText("⏸ Pause")
        if not was_active:
            self._anim_elapsed = 0.0
            self.animationStateChanged.emit(True)
        self._emit_animation_pose(0.0)
        return True

    def pause_animation(self) -> None:
        self._anim_timer.stop()
        self._btn_play.setText("▶ Play")

    def stop_animation(self, notify: bool = True) -> None:
        """Stop playback and show the timeline pose again."""
        self._anim_timer.stop()
        self._btn_play.setText("▶ Play")
        was_active = self._anim_active
        self._anim_active = False
        self._anim_pose = None
        self._anim_time = 0.0
        with QtCore.QSignalBlocker(self._slider_anim):
            self._slider_anim.setValue(0)
        self._update_animation_label()
        if was_active and notify:
            self.animationStateChanged.emit(False)

    def _on_animation_tick(self) -> None:
        now = time.perf_counter()
        dt = min(max(0.0, now - self._anim_last), .25)
        self._anim_last = now
        self._anim_time += dt * self._spin_anim_speed.value()
        self._anim_elapsed += dt
        self._emit_animation_pose(dt)

    def _emit_animation_pose(self, dt: float) -> None:
        track = self.animation_track
        if track is None or self._rigged_mesh is None:
            self.stop_animation()
            return
        self._anim_pose = track.pose_at(self._rigged_mesh.skeleton, self._anim_time)
        if track.duration > 0:
            with QtCore.QSignalBlocker(self._slider_anim):
                self._slider_anim.setValue(int(round((self._anim_time % track.duration)
                                                     / track.duration * 1000)))
        self._update_animation_label()
        self.animationPoseChanged.emit(self._anim_pose, float(dt), float(self._anim_elapsed))

    def _on_animation_scrubbed(self, value: int) -> None:
        track = self.animation_track
        if track is None or self._pose_training_running or not self.is_active:
            return
        self._anim_time = value / 1000 * track.duration
        if not self._anim_active:
            self._anim_active = True
            self._anim_elapsed = 0.0
            self.animationStateChanged.emit(True)
        self._emit_animation_pose(0.0)

    def _on_clip_changed(self, *_):
        self._anim_time = 0.0
        if self._anim_active:
            self._emit_animation_pose(0.0)
        self._update_animation_label()

    def _on_new_random_motion(self) -> None:
        self._random_seed += 1
        self._tracks.pop("random", None)
        index = self._cmb_clip.findData("random")
        if index >= 0 and index != self._cmb_clip.currentIndex():
            self._cmb_clip.setCurrentIndex(index)
        else:
            self._on_clip_changed()

    def _update_animation_label(self) -> None:
        track = self.animation_track if self._cmb_clip.count() else None
        duration = track.duration if track is not None else 0.0
        current = self._anim_time % duration if duration > 0 else 0.0
        self._lbl_anim.setText(f"{current:.1f} / {duration:.1f} s")

    # ── Slots ────────────────────────────────────────────────────────

    def _refresh_slider_for_source(self, keep_index: bool = False):
        """Re-range the timeline slider for the active source and refresh view."""
        n = len(self.active_poses)
        index = min(self._slider_pose.value(), max(0, n - 1)) if keep_index else 0
        with QtCore.QSignalBlocker(self._slider_pose):
            self._slider_pose.setRange(0, max(0, n - 1))
            self._slider_pose.setValue(index)
            self._slider_pose.setEnabled(n > 1 and not self._pose_training_running)
        self._on_pose_changed(index)

    def _on_pose_changed(self, idx: int):
        if self._rigged_mesh is None:
            return
        self.stop_animation()
        self._update_pose_labels(idx)
        self.poseChanged.emit(idx)

    def _update_pose_labels(self, idx: int):
        n = len(self.active_poses)
        idx = int(np.clip(idx, 0, max(0, n - 1)))
        self._lbl_pose.setText(f"{idx} / {max(0, n - 1)}")
        name = self.pose_at(idx).name
        if idx == 0 and self._source == self.SYSTEMATIC:
            name += " · base pose"
        self._lbl_pose_name.setText(f"Pose: {name}")


# ── File detection helper ────────────────────────────────────────────────────

def try_load_rigged(path: str, target_scale: float = 1.0) -> Optional[RiggedMesh]:
    """Try to load a file as a rigged mesh. Returns None if not rigged."""
    p = Path(path)
    if not is_rigged_mesh(p):
        return None
    try:
        return load_rigged_mesh(p, target_scale=target_scale)
    except Exception as e:
        print(f"[Rig] Failed to load {p.name}: {e}")
        return None
