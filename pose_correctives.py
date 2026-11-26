"""
pose_correctives.py - Sequential pose-corrective ellipsoid fitting.

This module keeps a fixed base ellipsoid population and trains one relative
corrective layer per pose:

    corrected_local = base_local * pose_delta
    world           = bone_pose * corrected_local

The ellipsoid count, order, and bone assignment never change in this phase.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PySide6 import QtCore

import detail_zone_pose as dzp
import detail_zone_stitch as dzs
from detail_zone_stage import elongation_cap as dzstage_elongation_cap
from bone_ellipsoid_mapper import BoneEllipsoidMapper, BoneLocalEllipsoids
from ellipsoid import SDF_MERTSTEIN, best_device
from optimization import OptimizationWorker
from rig_ingest import attachment_entry_fields
from sdf_blowup import (
    BLOWUP_CARRIER_MARGIN_VOXELS,
    apply_thickness_relative_blowup,
    required_relative_sdf_margin,
)
from sdf_compute import SdfComputer
from skeleton import (
    Pose,
    Skeleton,
    mat4_decompose,
    quat_inverse,
    quat_multiply,
    quat_slerp,
)
from skinning import deform_mesh


class _PoseCorrectiveCanceled(RuntimeError):
    """Internal sentinel used to stop corrective training quietly."""


def _normalize_quats(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32).reshape(-1, 4)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    out = q / np.maximum(n, 1.0e-9)
    bad = ~np.isfinite(out).all(axis=1)
    if np.any(bad):
        out[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return out.astype(np.float32)


@dataclass
class PoseCorrectiveKey:
    """One relative ellipsoid corrective layer for one pose."""

    name: str
    delta_centers: np.ndarray
    delta_rotations: np.ndarray
    delta_log_radii: np.ndarray
    loss: float = 0.0
    delta_log_shape_exponents: np.ndarray | None = None
    pose: Pose | None = None

    def to_json(self, skeleton: Skeleton | None = None) -> dict[str, Any]:
        count = len(np.asarray(self.delta_centers).reshape(-1, 3))
        delta_eps = self.delta_log_shape_exponents
        if delta_eps is None:
            delta_eps = np.zeros((count, 2), dtype=np.float32)
        delta_centers = np.asarray(
            self.delta_centers, dtype=np.float32).reshape(count, 3)
        delta_rotations = _normalize_quats(self.delta_rotations)
        delta_log_radii = np.asarray(
            self.delta_log_radii, dtype=np.float32).reshape(count, 3)
        delta_eps = np.asarray(
            delta_eps, dtype=np.float32).reshape(count, 2)
        result = {
            "name": self.name,
            "loss": round(float(self.loss), 7),
            # Keep the original parallel arrays for existing consumers.
            "delta_centers": delta_centers.tolist(),
            "delta_rotations": delta_rotations.tolist(),
            "delta_log_radii": delta_log_radii.tolist(),
            "delta_log_shape_exponents": delta_eps.tolist(),
            # Unity's JsonUtility cannot reliably deserialize jagged arrays.
            # The object representation is additive and carries stable ids.
            "ellipsoids": [
                {
                    "id": int(i),
                    "delta_local_center": delta_centers[i].tolist(),
                    "delta_local_rotation": delta_rotations[i].tolist(),
                    "delta_log_radii": delta_log_radii[i].tolist(),
                    "delta_log_shape_exponents": delta_eps[i].tolist(),
                }
                for i in range(count)
            ],
        }
        if skeleton is not None and self.pose is not None:
            result["pose"] = _pose_descriptor_to_json(
                skeleton, self.pose)
        return result


def _pose_descriptor_to_json(
    skeleton: Skeleton,
    pose: Pose,
) -> dict[str, Any]:
    """Serialize the rotation descriptor consumed by Unity's MorphDriver.

    The runtime driver currently compares bone-local rotations. Positions are
    intentionally omitted: Unity reconstructs them from its captured base pose,
    which also avoids guessing a root bone's parent-space translation from the
    world-space API protocol.
    """
    bones: list[dict[str, Any]] = []
    for bone in skeleton.bones:
        index = int(bone.index)
        local = np.asarray(
            pose.bone_locals.get(index, bone.local_bind_transform),
            dtype=np.float64,
        ).reshape(4, 4)
        _translation, rotation, _scale = mat4_decompose(local)
        rotation = _normalize_quats(
            np.asarray(rotation, dtype=np.float32).reshape(1, 4))[0]
        bones.append({
            "index": index,
            "parent_index": int(bone.parent_index),
            "name": str(bone.name),
            "local_rotation": rotation.tolist(),
        })
    return {
        "descriptor": "bone_local_rotations",
        "bones": bones,
    }


@dataclass
class PoseCorrectiveLibrary:
    """Base bone-local ellipsoids plus pose-keyed relative deltas."""

    base: BoneLocalEllipsoids
    keys: list[PoseCorrectiveKey] = field(default_factory=list)
    base_pose: Pose | None = None

    def key(self, index: int) -> PoseCorrectiveKey | None:
        if 0 <= int(index) < len(self.keys):
            return self.keys[int(index)]
        return None

    def corrected_bone_local(
        self,
        key: PoseCorrectiveKey | None,
        weight: float = 1.0,
    ) -> BoneLocalEllipsoids:
        """Return base ellipsoids with a corrective key blended in."""
        base = self.base
        if key is None or weight == 0.0:
            return BoneLocalEllipsoids(
                local_centers=base.local_centers.copy(),
                local_radii=base.local_radii.copy(),
                local_rotations=base.local_rotations.copy(),
                bone_assignments=base.bone_assignments.copy(),
                attachment_joints=(None if base.attachment_joints is None
                                   else base.attachment_joints.copy()),
                attachment_weights=(None if base.attachment_weights is None
                                    else base.attachment_weights.copy()),
                primitive_type=base.primitive_type,
                shape_exponents=base.shape_exponents.copy(),
            )
        w = float(np.clip(weight, 0.0, 1.0))
        centers = (
            base.local_centers.astype(np.float32)
            + np.asarray(key.delta_centers, dtype=np.float32) * w
        )
        radii = (
            base.local_radii.astype(np.float32)
            * np.exp(np.asarray(key.delta_log_radii, dtype=np.float32) * w)
        )
        # First version: nlerp between identity and the full delta quaternion.
        d = _normalize_quats(key.delta_rotations)
        ident = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(d), 1))
        flip = np.sum(ident * d, axis=1) < 0.0
        d[flip] *= -1.0
        blended_delta = _normalize_quats((1.0 - w) * ident + w * d)
        rotations = np.array([
            quat_multiply(base.local_rotations[i], blended_delta[i])
            for i in range(base.num_ellipsoids)
        ], dtype=np.float32)
        delta_eps = key.delta_log_shape_exponents
        if delta_eps is None:
            delta_eps = np.zeros_like(base.shape_exponents, dtype=np.float32)
        else:
            delta_eps = np.asarray(delta_eps, dtype=np.float32).reshape(
                base.num_ellipsoids, 2)
        shape_exponents = np.clip(
            base.shape_exponents.astype(np.float32) * np.exp(delta_eps * w),
            0.1,
            2.0,
        ).astype(np.float32)
        return BoneLocalEllipsoids(
            local_centers=centers.astype(np.float32),
            local_radii=radii.astype(np.float32),
            local_rotations=_normalize_quats(rotations),
            bone_assignments=base.bone_assignments.copy(),
            attachment_joints=(None if base.attachment_joints is None
                               else base.attachment_joints.copy()),
            attachment_weights=(None if base.attachment_weights is None
                                else base.attachment_weights.copy()),
            primitive_type=base.primitive_type,
            shape_exponents=shape_exponents,
        )

    def corrected_blend(self, frame: float) -> BoneLocalEllipsoids:
        """Return bone-local ellipsoids for a fractional corrective frame."""
        if not self.keys:
            return self.corrected_bone_local(None)
        if len(self.keys) == 1:
            return self.corrected_bone_local(self.keys[0])

        f = float(np.clip(frame, 0.0, float(len(self.keys) - 1)))
        i0 = int(np.floor(f))
        i1 = min(i0 + 1, len(self.keys) - 1)
        w = f - float(i0)
        if i0 == i1 or w <= 1.0e-6:
            return self.corrected_bone_local(self.keys[i0])
        if w >= 1.0 - 1.0e-6:
            return self.corrected_bone_local(self.keys[i1])

        k0 = self.keys[i0]
        k1 = self.keys[i1]
        d0 = _normalize_quats(k0.delta_rotations)
        d1 = _normalize_quats(k1.delta_rotations)
        blended_delta = np.array([
            quat_slerp(d0[i], d1[i], w)
            for i in range(self.base.num_ellipsoids)
        ], dtype=np.float32)
        key = PoseCorrectiveKey(
            name=f"{k0.name} -> {k1.name} {w:.2f}",
            delta_centers=(
                (1.0 - w) * np.asarray(k0.delta_centers, dtype=np.float32)
                + w * np.asarray(k1.delta_centers, dtype=np.float32)
            ),
            delta_rotations=blended_delta,
            delta_log_radii=(
                (1.0 - w) * np.asarray(k0.delta_log_radii, dtype=np.float32)
                + w * np.asarray(k1.delta_log_radii, dtype=np.float32)
            ),
            loss=(1.0 - w) * float(k0.loss) + w * float(k1.loss),
            delta_log_shape_exponents=(
                (1.0 - w) * np.asarray(
                    k0.delta_log_shape_exponents
                    if k0.delta_log_shape_exponents is not None
                    else np.zeros_like(self.base.shape_exponents),
                    dtype=np.float32,
                )
                + w * np.asarray(
                    k1.delta_log_shape_exponents
                    if k1.delta_log_shape_exponents is not None
                    else np.zeros_like(self.base.shape_exponents),
                    dtype=np.float32,
                )
            ),
        )
        return self.corrected_bone_local(key)

    def to_json(self, skeleton: Skeleton) -> dict[str, Any]:
        base = self.base
        entries = []
        for i in range(base.num_ellipsoids):
            bi = int(base.bone_assignments[i])
            entries.append({
                "id": i,
                "bone": skeleton.bones[bi].name if 0 <= bi < skeleton.num_bones else "",
                "local_center": [round(float(v), 7) for v in base.local_centers[i]],
                "local_rotation": [round(float(v), 7) for v in base.local_rotations[i]],
                "radii": [round(float(v), 7) for v in base.local_radii[i]],
                "primitive_type": base.primitive_type,
                "shape_exponents": [
                    round(float(v), 7) for v in base.shape_exponents[i]
                ],
                **attachment_entry_fields(base, i, skeleton),
            })
        result = {
            "format": "ellipsdf-pose-correctives",
            "version": 4,
            "primitive_type": base.primitive_type,
            "quaternion_convention": "xyzw",
            "count": int(base.num_ellipsoids),
            "base": entries,
            "poses": [k.to_json(skeleton) for k in self.keys],
        }
        if self.base_pose is not None:
            result["base_pose"] = _pose_descriptor_to_json(
                skeleton, self.base_pose)
        return result

    def save_json(self, skeleton: Skeleton, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_json(skeleton), f, indent=2)
        return out


def corrective_from_optimized_local(
    base: BoneLocalEllipsoids,
    optimized: BoneLocalEllipsoids,
    name: str,
    loss: float,
    pose: Pose | None = None,
) -> PoseCorrectiveKey:
    """Compute relative deltas from base local params to optimized local params."""
    if optimized.num_ellipsoids != base.num_ellipsoids:
        raise ValueError("pose corrective must keep the same ellipsoid count")
    if optimized.primitive_type != base.primitive_type:
        raise ValueError(
            "pose corrective must keep the same primitive_type "
            f"({base.primitive_type!r} != {optimized.primitive_type!r})")
    delta_centers = (
        optimized.local_centers.astype(np.float32)
        - base.local_centers.astype(np.float32)
    )
    delta_log_radii = np.log(
        np.maximum(optimized.local_radii.astype(np.float32), 1.0e-7)
        / np.maximum(base.local_radii.astype(np.float32), 1.0e-7)
    ).astype(np.float32)
    delta_log_shape_exponents = np.log(
        np.maximum(optimized.shape_exponents.astype(np.float32), 0.1)
        / np.maximum(base.shape_exponents.astype(np.float32), 0.1)
    ).astype(np.float32)
    delta_rot = np.array([
        quat_multiply(quat_inverse(base.local_rotations[i]), optimized.local_rotations[i])
        for i in range(base.num_ellipsoids)
    ], dtype=np.float32)
    return PoseCorrectiveKey(
        name=str(name or "Pose"),
        delta_centers=delta_centers,
        delta_rotations=_normalize_quats(delta_rot),
        delta_log_radii=delta_log_radii,
        loss=float(loss),
        delta_log_shape_exponents=delta_log_shape_exponents,
        pose=pose,
    )


def _subset_local(local: BoneLocalEllipsoids, idx: np.ndarray) -> BoneLocalEllipsoids:
    """The primitives ``idx`` of a bone-local set (same order)."""
    idx = np.asarray(idx, dtype=np.int64)

    def pick(array):
        return None if array is None else np.asarray(array)[idx].copy()
    return BoneLocalEllipsoids(
        local_centers=pick(local.local_centers),
        local_radii=pick(local.local_radii),
        local_rotations=pick(local.local_rotations),
        bone_assignments=pick(local.bone_assignments),
        attachment_joints=pick(local.attachment_joints),
        attachment_weights=pick(local.attachment_weights),
        primitive_type=local.primitive_type,
        shape_exponents=pick(local.shape_exponents),
    )


def _most_similar_fitted(
    skeleton: Skeleton,
    pose: Pose,
    fitted_poses: list[Pose | None],
    assignments: np.ndarray,
    context_depth: int = 1,
    context_falloff: float = 0.35,
) -> np.ndarray:
    """Per primitive, the index of the most similar already fitted pose.

    Similarity is the runtime morph driver's: joint-local rotations of the
    primitive's bone, blended with its parent/child context. Exact ties prefer
    candidate 0, the base fit, which the driver also shows where its pose ties
    with the base; other ties choose the overall most similar pose, then the
    earliest one.
    """
    # native_morph imports this module; share its pose similarity lazily.
    from native_morph import _pose_rotations, _weight_contexts, rotation_distances
    contexts = _weight_contexts(skeleton, context_depth, context_falloff)
    current = _pose_rotations(skeleton, pose)
    fitted = np.array([_pose_rotations(skeleton, p) for p in fitted_poses])
    distances = rotation_distances(current[None], fitted) @ contexts.T
    overall = np.mean(distances, axis=1)
    bones = np.asarray(assignments, dtype=np.int64)
    valid = (bones >= 0) & (bones < skeleton.num_bones)
    local = np.where(valid[None], distances[:, np.where(valid, bones, 0)], overall[:, None])
    tied = local <= np.min(local, axis=0, keepdims=True) + 1.0e-6
    closest = np.argmin(np.where(tied, overall[:, None], np.inf), axis=0)
    return np.where(tied[0], 0, closest)


def _zone_sources(raw_distances: np.ndarray, zone_bones: dict,
                  tolerance: float = 1.0e-6) -> dict[int, int]:
    """Per detail zone, the most recent fitted pose with the same zone shape.

    ``raw_distances[k, b]`` is the joint-local rotation distance of bone ``b``
    between the current pose and fitted pose ``k``; ``zone_bones`` lists the
    joints that shape each zone.  Zones without a match are left out.
    """
    raw = np.asarray(raw_distances, dtype=np.float64)
    out = {}
    for zone, bones in zone_bones.items():
        bones = np.asarray(bones, dtype=np.int64)
        same = (raw[:, bones].max(axis=1) <= tolerance if len(bones)
                else np.ones(len(raw), dtype=bool))
        hits = np.flatnonzero(same)
        if len(hits):
            out[int(zone)] = int(hits[-1])
    return out


def _gather_local_seed(
    base: BoneLocalEllipsoids,
    fitted: list[BoneLocalEllipsoids],
    sources: np.ndarray,
) -> BoneLocalEllipsoids:
    """Take each primitive's parameters from its chosen fitted pose."""
    if any(local.primitive_type != base.primitive_type for local in fitted):
        raise ValueError("cannot seed correctives from different primitive types")
    rows = np.arange(base.num_ellipsoids)

    def pick(attribute):
        return np.stack([np.asarray(getattr(local, attribute), dtype=np.float32)
                         for local in fitted])[sources, rows]

    return BoneLocalEllipsoids(
        local_centers=pick("local_centers"),
        local_radii=pick("local_radii"),
        local_rotations=_normalize_quats(pick("local_rotations")),
        bone_assignments=base.bone_assignments.copy(),
        attachment_joints=(None if base.attachment_joints is None
                           else base.attachment_joints.copy()),
        attachment_weights=(None if base.attachment_weights is None
                            else base.attachment_weights.copy()),
        primitive_type=base.primitive_type,
        shape_exponents=pick("shape_exponents"),
    )


class PoseCorrectiveWorker(QtCore.QThread):
    """Sequentially fit relative corrective layers for a list of poses."""

    pose_started = QtCore.Signal(int, int, str)
    pose_target_visual = QtCore.Signal(
        int, str, object, object, object, object, object, object, object)
    pose_sdf_progress = QtCore.Signal(int, float, str)
    pose_fit_progress = QtCore.Signal(
        int, int, float, object, object, object, object)
    pose_finished = QtCore.Signal(int, str, float)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(
        self,
        *,
        rigged_mesh,
        mapper: BoneEllipsoidMapper,
        base: BoneLocalEllipsoids,
        poses: list[Pose],
        grid_n: int,
        margin: float,
        fit_kwargs: dict[str, Any],
        base_pose: Pose | None = None,
        base_fit_pose: Pose | None = None,
        reuse_base_pose: bool = False,
        target_vertices: list[np.ndarray] | None = None,
        sdf_blowup_fraction: float = 0.0,
        thickness_max_resolution: int | None = 128,
        context_depth: int = 1,
        context_falloff: float = 0.35,
        device: str | None = None,
        detail_zones: "dzp.ZoneRecord | None" = None,
        seam_stitch_steps: int = 0,
        reuse_unchanged_zones: bool = True,
        neutral_reference: bool = True,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        # Detail zones of the base fit: fingers/toes are refitted per pose on
        # their own fine grid, the rest with those zones carved out, then the
        # seams between them are refitted (``seam_stitch_steps``, 0 = off).
        self._detail_zones = detail_zones
        self._seam_stitch_steps = max(0, int(seam_stitch_steps or 0))
        # A zone whose own joints (wrist, fingers, toes) did not move against
        # an already fitted pose has exactly that pose's target; its fit (and,
        # when the neighbouring primitives did not move either, its seam) is
        # copied instead of recomputed.
        self._reuse_unchanged_zones = bool(reuse_unchanged_zones)
        self.reused_zone_fits = 0
        self.reused_seams = 0
        # Refit the base pose with this pipeline first and seed ties from it
        # (see _run_all); zone primitives owned by a seam are frozen in the
        # zone fits (see _seam_owned).
        self._neutral_reference = bool(neutral_reference)
        self.neutral_reference: BoneLocalEllipsoids | None = None
        self.frozen_seam_primitives = 0
        self._rigged_mesh = rigged_mesh
        self._mapper = mapper
        self._base = base
        self._poses = list(poses or [])
        self._grid_n = int(grid_n)
        self._margin = float(margin)
        self._fit_kwargs = dict(fit_kwargs or {})
        self._base_pose = base_pose
        # The pose the base parameters were fitted in, if it differs from the
        # runtime's neutral base_pose (e.g. a base fitted in an edited pose).
        self._base_fit_pose = base_fit_pose if base_fit_pose is not None else base_pose
        self._reuse_base_pose = bool(reuse_base_pose)
        # Pose similarity for seeds uses the morph driver's joint context.
        self._context_depth = int(context_depth)
        self._context_falloff = float(context_falloff)
        self._sdf_blowup_fraction = float(sdf_blowup_fraction)
        if (not np.isfinite(self._sdf_blowup_fraction)
                or not -0.5 < self._sdf_blowup_fraction < 0.5):
            raise ValueError(
                "sdf_blowup_fraction magnitude must be smaller than 0.5")
        self._has_sdf_blowup = self._sdf_blowup_fraction != 0.0
        self._thickness_max_resolution = thickness_max_resolution
        self._target_vertices = (
            [np.asarray(v, dtype=np.float32).copy() for v in target_vertices]
            if target_vertices is not None else None
        )
        self._device = device or best_device()
        self._stop = False
        self._stop_reason: str | None = None
        self._active_optimizer: OptimizationWorker | None = None
        self.result: PoseCorrectiveLibrary | None = None

    def request_stop(self, reason: str | None = None) -> None:
        self._stop = True
        if self._stop_reason is None:
            self._stop_reason = reason or "request_stop called"
        if self._active_optimizer is not None:
            self._active_optimizer.request_stop()

    def run(self) -> None:
        try:
            self.result = self._run_all()
        except _PoseCorrectiveCanceled as e:
            self.result = None
            self.failed.emit(str(e) or "pose corrective training canceled")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.failed.emit(str(e))
        finally:
            self._active_optimizer = None
            self.finished.emit()

    def _run_all(self) -> PoseCorrectiveLibrary:
        rm = self._rigged_mesh
        skeleton = rm.skeleton
        keys: list[PoseCorrectiveKey] = []
        # Every fit starts from the most similar configuration fitted so far,
        # chosen per primitive (see _optimizer_kwargs for its anchors). The
        # base fit is the first such configuration.
        fitted_poses: list[Pose | None] = [self._base_fit_pose]
        fitted_locals: list[BoneLocalEllipsoids] = [self._base]
        total = len(self._poses)
        run = self._run_state(rm)
        if run.reuse:
            run.fitted_rotations.append(run.pose_rotations(skeleton, self._base_fit_pose))
        reference = None
        if self._neutral_reference and self._target_vertices is None and total > 0:
            # The base fit optimised another objective (its own sampling, local
            # fits, zone crops).  Refit the base pose once with this pipeline:
            # ties then seed from that neutral state instead of the raw base,
            # so no pose has to re-converge from it and keys of poses that
            # share a primitive's context start from the same state.
            reference, _loss, _rot = self._fit_pose(
                -1, self._base_fit_pose, "neutral reference", run,
                fitted_poses, fitted_locals)
            fitted_locals[0] = reference
            self.neutral_reference = reference
        for idx, pose in enumerate(self._poses):
            if self._stop:
                raise _PoseCorrectiveCanceled(
                    self._stop_reason or f"canceled before pose {idx}")
            pose_name = pose.name or f"Pose {idx + 1}"
            if (idx == 0 and self._reuse_base_pose
                    and self._target_vertices is None
                    and all(np.allclose(
                        pose.bone_locals.get(bi, bone.local_bind_transform),
                        (self._base_pose.bone_locals.get(bi, bone.local_bind_transform)
                         if self._base_pose is not None else bone.local_bind_transform),
                        rtol=0.0, atol=1.0e-9)
                        for bi, bone in enumerate(skeleton.bones))):
                # The native sweep starts with the already fitted bind pose.
                # Preserve its neutral key and timeline index, then move straight
                # to the first deformed target instead of fitting it all again.
                # The key stays exactly zero (the runtime shows the base at the
                # bind pose); a neutral reference only seeds the next fits.
                neutral = corrective_from_optimized_local(
                    self._base, self._base, pose_name, 0.0, pose=pose)
                # q^-1 * q can round to ~1e-18; the neutral key is exact.
                neutral.delta_rotations[:] = np.array([0, 0, 0, 1], dtype=np.float32)
                keys.append(neutral)
                self.pose_finished.emit(idx, pose_name, 0.0)
                continue
            self.pose_started.emit(idx, total, pose_name)
            optimized, loss, current_rot = self._fit_pose(
                idx, pose, pose_name, run, fitted_poses, fitted_locals)
            key = corrective_from_optimized_local(
                self._base,
                optimized,
                pose_name,
                float(loss),
                pose=pose,
            )
            if not self._fit_kwargs.get("optimize_rotations", True):
                key.delta_rotations[:] = np.array([0, 0, 0, 1], dtype=np.float32)
            keys.append(key)
            fitted_poses.append(pose)
            fitted_locals.append(optimized)
            if run.reuse:
                run.fitted_rotations.append(current_rot)
            self.pose_finished.emit(idx, pose_name, float(loss))

        if total > 0 and not keys:
            raise RuntimeError(
                f"pose corrective training produced 0 keys before pose 0 "
                f"finished (poses={total}, stop={self._stop}, "
                f"reason={self._stop_reason or 'none'})")
        return PoseCorrectiveLibrary(
            base=self._base,
            keys=keys,
            base_pose=self._base_pose,
        )

    def _run_state(self, rm) -> SimpleNamespace:
        """Per-run constants: detail zones and the zone-reuse bookkeeping."""
        zones = self._detail_zones_for_run(rm)
        reuse = (zones is not None and self._reuse_unchanged_zones
                 and self._target_vertices is None)
        state = SimpleNamespace(zones=zones, reuse=reuse, fitted_rotations=[],
                                zone_bones=None, contexts=None, in_zone=None)
        if zones is not None:
            in_zone = np.zeros(len(rm.vertices), dtype=bool)
            for zone in zones.zones:
                in_zone[np.asarray(zone.vertex_indices, np.int64)] = True
            state.in_zone = in_zone
        if reuse:
            from native_morph import _pose_rotations, _weight_contexts, rotation_distances
            state.pose_rotations = _pose_rotations
            state.rotation_distances = rotation_distances
            state.zone_bones = self._zone_relative_bones(zones, rm)
            state.contexts = _weight_contexts(
                rm.skeleton, self._context_depth, self._context_falloff)
        return state

    def _seam_owned(self, zones, zone_index: int, frame, deformed, in_zone,
                    centers: np.ndarray, radii: np.ndarray, dx: float) -> np.ndarray:
        """Primitives the seam refit of this zone will train (``dzs.prepare``'s rule).

        After the base fit's seam refit these reach a little past the zone's
        crop box.  The zone's own target is clipped at that box, so a zone fit
        would trim them every pose and the seam refit would grow them back;
        they belong to the seam refit alone.
        """
        zone = next((z for z in zones.zones if int(z.index) == int(zone_index)), None)
        if zone is None:
            return np.empty(0, dtype=np.int64)
        window = dzs.seam_window(deformed, in_zone, zone, float(dx), frame=frame)
        if window is None:
            return np.empty(0, dtype=np.int64)
        lo, hi = window
        c = np.asarray(centers, np.float32)
        reach = dzs._bound_radius(radii, np.zeros((len(c), 2), np.float32))
        gap = np.linalg.norm(np.maximum(0.0, np.maximum(lo - c, c - hi)), axis=1)
        core = dzs.core_frame(c, frame)
        in_core = np.all((core >= zone.core_lo) & (core <= zone.core_hi), axis=1)
        return np.flatnonzero((gap < reach) & ~in_core)

    def _fit_pose(self, idx: int, pose, pose_name: str, run, fitted_poses, fitted_locals):
        """Fit one pose; returns (optimized bone-local set, loss, joint rotations).

        ``idx < 0`` is the neutral reference fit: it emits no UI signals.
        """
        rm = self._rigged_mesh
        skeleton = rm.skeleton
        zones = run.zones
        emit = idx >= 0
        if (emit and self._target_vertices is not None
                and idx < len(self._target_vertices)):
            deformed = np.asarray(self._target_vertices[idx], dtype=np.float32)
        else:
            skin_mats = skeleton.compute_skin_matrices(pose)
            deformed = deform_mesh(
                rm.vertices, rm.skin_joints, rm.skin_weights, skin_mats,
                device=self._device,
            )
        sources = _most_similar_fitted(
            skeleton, pose, fitted_poses, self._base.bone_assignments,
            self._context_depth, self._context_falloff)
        initial_local = _gather_local_seed(self._base, fitted_locals, sources)
        self._apply_refit_locks(initial_local)
        parameter_linear, parameter_offset, parameter_rotation_prefix = (
            self._mapper.local_to_world_parameter_transform(self._base, pose=pose)
        )
        start_c, start_r, start_q = self._mapper.local_to_world_np(
            initial_local, pose=pose)
        if emit:
            self.pose_target_visual.emit(
                idx,
                pose_name,
                np.asarray(deformed, dtype=np.float32).copy(),
                np.asarray(rm.faces, dtype=np.int32).copy(),
                np.asarray(start_c, dtype=np.float32).copy(),
                np.asarray(start_r, dtype=np.float32).copy(),
                _normalize_quats(np.asarray(start_q, dtype=np.float32)).copy(),
                initial_local.shape_exponents.copy(),
                pose,
            )

        comp = SdfComputer(device=self._device)
        comp.set_mesh(deformed, rm.faces)

        def _sdf_progress(f, m, pi=idx):
            if self._stop:
                raise _PoseCorrectiveCanceled(
                    self._stop_reason or f"canceled during SDF for pose {pi}")
            if emit:
                self.pose_sdf_progress.emit(pi, float(f), str(m))
            if self._stop:
                raise _PoseCorrectiveCanceled(
                    self._stop_reason or f"canceled during SDF for pose {pi}")

        sdf = comp.compute_voxel_grid(
            n=self._grid_n,
            margin=required_relative_sdf_margin(
                self._margin,
                self._sdf_blowup_fraction,
                self._grid_n,
            ),
            compute_thickness=self._has_sdf_blowup,
            compute_blowup_thickness=self._has_sdf_blowup,
            thickness_max_resolution=self._thickness_max_resolution,
            progress_cb=_sdf_progress,
            symmetry=False,
            blowup_thickness_fraction=self._sdf_blowup_fraction,
            guard_voxels_per_side=(
                int(BLOWUP_CARRIER_MARGIN_VOXELS)
                if self._has_sdf_blowup else 0),
        )
        if self._stop:
            raise _PoseCorrectiveCanceled(
                self._stop_reason or f"canceled after SDF for pose {idx}")

        count = initial_local.num_ellipsoids
        last = {
            "loss": float("inf"),
            "centers": np.asarray(start_c, dtype=np.float32).copy(),
            "radii": np.asarray(start_r, dtype=np.float32).copy(),
            "rotations": _normalize_quats(np.asarray(start_q, dtype=np.float32)).copy(),
            "shape_exponents": initial_local.shape_exponents.copy(),
        }
        local_centers = initial_local.local_centers.copy()
        local_radii = initial_local.local_radii.copy()
        local_rotations = initial_local.local_rotations.copy()

        # Which fitted pose (if any) each zone and seam can be copied from.
        zone_source: dict[int, int] = {}
        seam_ok = None
        current_rot = None
        if run.reuse:
            current_rot = run.pose_rotations(skeleton, pose)
            raw = run.rotation_distances(current_rot[None], np.asarray(run.fitted_rotations))
            driver = raw @ run.contexts.T
            zone_source = _zone_sources(raw, run.zone_bones)

            def seam_ok(zone_index, train, _driver=driver):
                k = zone_source.get(int(zone_index))
                if k is None:
                    return None
                bones = self._base.bone_assignments[np.asarray(train, np.int64)]
                return k if float(np.max(_driver[k, bones], initial=0.0)) <= 1.0e-6 else None

        # One part without detail zones; with zones, the main primitives
        # on the carved global grid, then every zone on its own grid.
        parts = [(np.arange(count), sdf, None, None)]
        frames = None
        if zones is not None:
            frames = {zi: dzp.zone_frame(zones, zi, skeleton, self._base_fit_pose, pose)
                      for zi in zones.zone_indices()}
            carved = SimpleNamespace(
                grid=dzp.carve_posed_grid(sdf.grid, sdf.origin, float(sdf.dx),
                                          dzp.main_carve_boxes(zones, frames)),
                origin=sdf.origin, dx=sdf.dx, n=sdf.n,
                thickness=getattr(sdf, "thickness", None))
            parts = [(dzp.labels_for(zones, None), carved, None, None)]
            parts += [(dzp.labels_for(zones, zi), None, frames[zi], zi)
                      for zi in zones.zone_indices()]
        losses = []
        for part_idx, target, frame, zone_index in parts:
            if len(part_idx) == 0:
                continue
            if zone_index is not None and zone_index in zone_source:
                source = fitted_locals[zone_source[zone_index]]
                local_centers[part_idx] = source.local_centers[part_idx]
                local_radii[part_idx] = source.local_radii[part_idx]
                local_rotations[part_idx] = source.local_rotations[part_idx]
                last["shape_exponents"][part_idx] = source.shape_exponents[part_idx]
                self.reused_zone_fits += 1
                continue
            if target is None:
                target = dzp.posed_zone_target(zones, zone_index, deformed, rm.faces,
                                               frame, device=self._device)
            lin = parameter_linear[part_idx]
            off = parameter_offset[part_idx]
            pre = parameter_rotation_prefix[part_idx]
            if frame is not None:
                lin, off, pre = dzp.frame_parameterization(lin, off, pre, frame)
            kwargs = self._optimizer_kwargs(
                target, _subset_local(initial_local, part_idx), lin, off, pre,
                base=_subset_local(self._base, part_idx))
            if zones is not None and zone_index is None:
                # Main part: stay out of the posed zone cores like the base fit.
                kwargs["zone_cores"] = zones.zone_cores(frames)
            if zone_index is not None:
                # The zone's own forearm-stub primitives stay out of its core too
                # (the zone part runs in the zone frame: the core is axis-aligned).
                outside = zones.outside_primitives(
                    skeleton, self._base.bone_assignments, zone_index)[part_idx]
                if outside.any():
                    core = next(c for c in zones.zone_cores({zone_index: np.eye(4)}))
                    kwargs["zone_cores"] = [core]
                    kwargs["zone_intrusion_mask"] = outside
                # Same centre steps as the base zone fit, which ran in a
                # frame scaled up by the zone's normalization.
                kwargs["lr_mult_centers"] = (float(kwargs.get("lr_mult_centers", 1.0))
                                             * dzp.subset_lr_scale(zones, zone_index))
                if self._seam_stitch_steps > 0:
                    owned = self._seam_owned(
                        zones, zone_index, frames[zone_index], deformed, run.in_zone,
                        last["centers"], last["radii"], float(sdf.dx))
                    frozen = np.isin(part_idx, owned)
                    if frozen.any():
                        kwargs["frozen_primitives"] = frozen
                        self.frozen_seam_primitives += int(frozen.sum())
            result, part_loss = self._run_part(
                kwargs, part_idx, frame, idx, pose_name, initial_local.primitive_type, last)
            local_centers[part_idx], local_radii[part_idx], local_rotations[part_idx] = result
            losses.append(part_loss)
        # The main part's loss is comparable with fits without zones.
        last["loss"] = float(losses[0]) if losses else float("inf")
        if zones is not None and self._seam_stitch_steps > 0:
            self._stitch_pose(
                zones, frames, deformed, rm.faces, comp, float(sdf.dx),
                parameter_linear, parameter_offset, parameter_rotation_prefix,
                local_centers, local_radii, local_rotations,
                np.asarray(last["shape_exponents"], dtype=np.float32), idx,
                reuse=seam_ok, fitted_locals=fitted_locals,
                shape_out=last["shape_exponents"])
        optimized = BoneLocalEllipsoids(
            local_centers=np.asarray(local_centers, dtype=np.float32),
            local_radii=np.asarray(local_radii, dtype=np.float32),
            local_rotations=_normalize_quats(local_rotations),
            bone_assignments=self._base.bone_assignments.copy(),
            attachment_joints=(None if self._base.attachment_joints is None
                               else self._base.attachment_joints.copy()),
            attachment_weights=(None if self._base.attachment_weights is None
                                else self._base.attachment_weights.copy()),
            primitive_type=self._base.primitive_type,
            shape_exponents=np.asarray(
                last["shape_exponents"], dtype=np.float32).copy(),
        )
        self._apply_refit_locks(optimized)
        return optimized, float(last["loss"]), current_rot

    def _run_part(self, kwargs, part_idx, frame, pose_index: int, pose_name: str,
                  primitive_type: str, last: dict):
        """Run one optimizer on a subset of the primitives.

        ``frame`` (or None) is the rigid world -> fit frame of a detail zone;
        live frames are mapped back to world for the preview.  Returns the
        subset's optimized bone-local (centers, radii, rotations) and loss.
        """
        opt = OptimizationWorker(**kwargs)
        self._active_optimizer = opt
        step_error: list[RuntimeError] = []
        state = {"loss": float("inf")}

        def _on_step(step, loss, centers, radii, rotations, _extra):
            state["loss"] = float(loss)
            c = np.asarray(centers, dtype=np.float32)
            q = np.asarray(rotations, dtype=np.float32)
            if frame is not None:
                c, q = dzp.frame_to_world(frame, c, q)
            last["centers"][part_idx] = c
            last["radii"][part_idx] = np.asarray(radii, dtype=np.float32)
            last["rotations"][part_idx] = q
            if primitive_type == "superquadric":
                if _extra is None:
                    step_error.append(RuntimeError(
                        "superquadric corrective fit did not emit shape exponents"))
                    opt.request_stop()
                    return
                step_eps = np.asarray(_extra, dtype=np.float32)
                if step_eps.ndim != 2 or step_eps.shape[0] != len(centers) \
                        or step_eps.shape[1] < 2:
                    step_error.append(RuntimeError(
                        "superquadric corrective fit emitted invalid shape exponents"))
                    opt.request_stop()
                    return
                step_eps = step_eps[:, :2]
                if (not np.isfinite(step_eps).all()
                        or np.any(step_eps < 0.1) or np.any(step_eps > 2.0)):
                    step_error.append(RuntimeError(
                        "superquadric corrective fit emitted out-of-range shape exponents"))
                    opt.request_stop()
                    return
                last["shape_exponents"][part_idx] = step_eps
            else:
                last["shape_exponents"][part_idx] = 1.0
            if pose_index >= 0:        # the neutral reference fit is not a UI pose
                self.pose_fit_progress.emit(
                    pose_index, int(step), float(loss),
                    last["centers"].copy(), last["radii"].copy(), last["rotations"].copy(),
                    last["shape_exponents"].copy(),
                )

        # This optimizer runs synchronously inside our worker thread, which
        # has no Qt event loop. Consume its snapshots here immediately;
        # pose_fit_progress then queues the copied frame to the GUI thread.
        opt.step_visual.connect(_on_step, QtCore.Qt.DirectConnection)
        opt.run()
        self._active_optimizer = None
        if step_error:
            raise step_error[0]
        if self._stop:
            raise _PoseCorrectiveCanceled(
                self._stop_reason or f"canceled during fit for pose {pose_index}")
        if opt.optimized_parameter_result is None:
            raise RuntimeError(
                f"pose {pose_name!r} did not produce bone-local parameters")
        c, r, q = opt.optimized_parameter_result
        return ((np.asarray(c, dtype=np.float32), np.asarray(r, dtype=np.float32),
                 _normalize_quats(q)), state["loss"])

    def _stitch_pose(self, zones, frames, deformed, faces, computer, dx,
                     linear, offset, prefix, local_c, local_r, local_q, eps,
                     pose_index: int, *, reuse=None, fitted_locals=None,
                     shape_out=None) -> None:
        """Seam refit between the main part and the zones of one pose (in place).

        Same as after the base fit (``detail_zone_stitch``), on the posed mesh;
        refitted world parameters go back through the pose's bone-local map.
        ``reuse(zone, train)`` may name an already fitted pose whose stitched
        primitives are valid here unchanged; those seams are copied, not solved.
        """
        world_c = (np.einsum("nij,nj->ni", np.asarray(linear, np.float64), local_c)
                   + np.asarray(offset, np.float64)).astype(np.float32)
        world_q = np.array([quat_multiply(p, q) for p, q in zip(prefix, local_q)], dtype=np.float32)
        params = (world_c, local_r.copy(), world_q, eps)
        query = lambda pts: computer.query_points(np.ascontiguousarray(pts, np.float32))  # noqa: E731
        problems = dzs.prepare(params, zones.zones, deformed, faces, dx, query,
                               frames=frames, mirror=False)
        if reuse is not None and fitted_locals is not None:
            remaining = []
            for problem in problems:
                k = reuse(problem.zone, problem.train)
                if k is None:
                    remaining.append(problem)
                    continue
                source, t = fitted_locals[k], np.asarray(problem.train, np.int64)
                local_c[t] = source.local_centers[t]
                local_r[t] = source.local_radii[t]
                local_q[t] = source.local_rotations[t]
                if shape_out is not None:
                    shape_out[t] = source.shape_exponents[t]
                self.reused_seams += 1
            problems = remaining
        if not problems:
            return
        flags = self._fit_kwargs
        intrusion = None
        weight = float(flags.get("zone_intrusion_weight", 0.0) or 0.0)
        if weight > 0.0:
            # The seam refit may not push forearm (or other outside) primitives
            # into the hand either: same cores, allowance and weight as the fits.
            intrusion = dict(
                cores=zones.zone_cores(frames), weight=weight,
                outside=zones.outside_primitives(
                    self._rigged_mesh.skeleton, self._base.bone_assignments))
        c2, r2, q2, _ = dzs.solve(
            params, problems, dx, steps=self._seam_stitch_steps, device=str(self._device),
            should_stop=lambda: self._stop,
            elongation_max_ratio=dzstage_elongation_cap(self._fit_kwargs),
            optimize_centers=bool(flags.get("optimize_centers", True)),
            optimize_radii=bool(flags.get("optimize_radii", True)),
            optimize_rotations=bool(flags.get("optimize_rotations", True)),
            intrusion=intrusion)
        if self._stop:
            raise _PoseCorrectiveCanceled(
                self._stop_reason or f"canceled during seam refit for pose {pose_index}")
        moved = np.unique(np.concatenate([p.train for p in problems]))
        for i in moved:
            local_c[i] = np.linalg.solve(np.asarray(linear[i], np.float64),
                                         np.asarray(c2[i] - offset[i], np.float64))
            local_q[i] = quat_multiply(quat_inverse(prefix[i]), q2[i])
        local_r[moved] = r2[moved]

    def _zone_relative_bones(self, zones, rm) -> dict[int, np.ndarray]:
        """Per zone, the joints whose rotation changes the zone's own shape.

        A zone is shaped by every bone that skins its vertices or carries its
        primitives.  The rotation of the topmost of those bones only places
        the zone as a whole (it moves rigidly with its anchor), so it is left
        out: an elbow bend does not change the hand zone, a wrist bend does.
        """
        skeleton = rm.skeleton
        parents = np.array([b.parent_index for b in skeleton.bones], np.int64)
        joints = np.asarray(rm.skin_joints).reshape(len(rm.vertices), -1)
        weights = np.asarray(rm.skin_weights).reshape(len(rm.vertices), -1)
        by_index = {int(z.index): z for z in zones.zones}
        labels = np.asarray(zones.labels)
        out = {}
        for zi in zones.zone_indices():
            bones = set()
            zone = by_index.get(int(zi))
            if zone is not None:
                idx = np.asarray(zone.vertex_indices, np.int64)
                bones |= {int(b) for b in np.unique(joints[idx][weights[idx] > 1.0e-4])}
            prims = np.flatnonzero(labels == zi)
            bones |= {int(b) for b in self._base.bone_assignments[prims]}
            if self._base.attachment_joints is not None:
                aj = np.asarray(self._base.attachment_joints)[prims]
                aw = np.asarray(self._base.attachment_weights)[prims]
                bones |= {int(b) for b in aj[aw > 1.0e-4]}
            out[int(zi)] = np.array(sorted(b for b in bones if int(parents[b]) in bones), np.int64)
        return out

    def _detail_zones_for_run(self, rm):
        """The base fit's detail zones if they apply to this run, else None."""
        zones = self._detail_zones
        if zones is None:
            return None
        reason = None
        if self._has_sdf_blowup:
            reason = "SDF blowup is active"
        elif not zones.usable_for(self._base.num_ellipsoids, len(rm.vertices)):
            reason = "the base primitives or the mesh changed since the base fit"
        elif any(zi not in zones.anchors for zi in zones.zone_indices()):
            reason = "no anchor bone for a zone"
        if reason:
            print(f"[DetailZones] morph poses fitted without detail zones: {reason}")
            return None
        print(f"[DetailZones] morph poses use {len(zones.zone_indices())} detail zone(s)")
        return zones

    def _apply_refit_locks(self, local: BoneLocalEllipsoids) -> None:
        """Locks apply to the base, including neighbour seeds and round trips."""
        for flag, attribute in (
                ("optimize_centers", "local_centers"),
                ("optimize_rotations", "local_rotations"),
                ("optimize_radii", "local_radii")):
            if not self._fit_kwargs.get(flag, True):
                setattr(local, attribute, getattr(self._base, attribute).copy())
        if (not self._fit_kwargs.get("optimize_shape_exponents", True)
                or self._fit_kwargs.get("sq_eps_mode") == "fixed"):
            local.shape_exponents = self._base.shape_exponents.copy()

    def _optimizer_kwargs(
        self,
        sdf,
        initial_local: BoneLocalEllipsoids,
        parameter_linear: np.ndarray,
        parameter_offset: np.ndarray,
        parameter_rotation_prefix: np.ndarray,
        base: BoneLocalEllipsoids | None = None,
    ) -> dict[str, Any]:
        """Optimizer settings anchored at the seed and at the base.

        ``base`` is the base subset matching ``initial_local`` when only part
        of the primitives is fitted (detail zones); default: the whole base.

        ``initial_local`` holds each primitive's most similar fitted state. The
        fit starts there, may move one trust-region step from it, and is pulled
        toward it. An equally strong pull toward the base, and the base's own
        trust region as an outer bound, keep per-fit noise from adding up
        along chains of similar poses, so neighbouring keys stay consistent.
        """
        kw = dict(self._fit_kwargs)
        base = self._base if base is None else base
        primitive_type = str(
            getattr(initial_local, "primitive_type", "ellipsoid")
            or "ellipsoid").strip().lower()
        if primitive_type not in ("ellipsoid", "superquadric"):
            raise ValueError(
                "pose correctives support only ellipsoid and superquadric")
        requested_type = str(
            kw.get("primitive_shape", primitive_type)
            or primitive_type).strip().lower()
        if requested_type != primitive_type:
            raise ValueError(
                "pose-corrective optimizer primitive_shape does not match "
                f"the base ({requested_type!r} != {primitive_type!r})")
        count = initial_local.num_ellipsoids
        weights = (
            float(kw.get("parameter_center_regularization", 0.006)),
            float(kw.get("parameter_radii_regularization", 0.003)),
            float(kw.get("parameter_rotation_regularization", 0.002)),
        )
        center_trust = float(kw.get("parameter_center_trust_radius_factor", 1.75))
        radii_trust = float(kw.get("parameter_radii_trust_factor", 2.5))
        sdf_target = np.asarray(sdf.grid, dtype=np.float32)
        blowup_thickness = None
        if self._sdf_blowup_fraction != 0.0:
            blowup_thickness = getattr(sdf, "blowup_thickness", None)
            if blowup_thickness is None:
                blowup_thickness = sdf.thickness
            sdf_target = apply_thickness_relative_blowup(
                sdf_target,
                self._sdf_blowup_fraction,
                blowup_thickness,
            )
        kw.update({
            "sdf_target_np": sdf_target,
            "origin": sdf.origin,
            "dx": float(sdf.dx),
            "n": int(sdf.n),
            "sdf_blowup_fraction": float(self._sdf_blowup_fraction),
            "num_ellipsoids": int(count),
            "max_ellipsoids": int(count),
            "initial_centers": initial_local.local_centers,
            "initial_radii": initial_local.local_radii,
            "initial_rotations": initial_local.local_rotations,
            "parameter_linear_np": parameter_linear,
            "parameter_offset_np": parameter_offset,
            "parameter_rotation_prefix_np": parameter_rotation_prefix,
            "parameter_anchor_centers": initial_local.local_centers,
            "parameter_anchor_radii": initial_local.local_radii,
            "parameter_anchor_rotations": initial_local.local_rotations,
            "parameter_center_regularization": weights[0],
            "parameter_radii_regularization": weights[1],
            "parameter_rotation_regularization": weights[2],
            "parameter_center_trust_radius_factor": center_trust,
            "parameter_radii_trust_factor": radii_trust,
            # The optimizer's second L2 anchor ("neighbor") holds the base.
            "parameter_neighbor_centers": base.local_centers,
            "parameter_neighbor_radii": base.local_radii,
            "parameter_neighbor_rotations": base.local_rotations,
            "parameter_neighbor_center_regularization": float(
                kw.get("parameter_neighbor_center_regularization", weights[0])),
            "parameter_neighbor_radii_regularization": float(
                kw.get("parameter_neighbor_radii_regularization", weights[1])),
            "parameter_neighbor_rotation_regularization": float(
                kw.get("parameter_neighbor_rotation_regularization", weights[2])),
            "parameter_bound_centers": base.local_centers,
            "parameter_bound_radii": base.local_radii,
            "parameter_bound_center_radius_factor": float(
                kw.get("parameter_bound_center_radius_factor", center_trust)),
            "parameter_bound_radii_factor": float(
                kw.get("parameter_bound_radii_factor", radii_trust)),
            "maintenance_every": 0,
            "superfit": False,
            "local_fit": False,
            "spawn_underrep": False,
            "split_enabled": False,
            "merge_enabled": False,
            "prune_enabled": False,
            "symmetry_enabled": False,
            "primitive_shape": primitive_type,
            "sdf_mode": int(kw.get("sdf_mode", SDF_MERTSTEIN)),
        })
        if primitive_type == "superquadric":
            initial_eps = np.asarray(
                getattr(initial_local, "shape_exponents", None),
                dtype=np.float32,
            ).reshape(count, 2)
            if (not np.isfinite(initial_eps).all()
                    or np.any(initial_eps < 0.1) or np.any(initial_eps > 2.0)):
                raise ValueError("invalid superquadric shape_exponents in pose seed")
            kw["initial_eps"] = initial_eps.copy()
        else:
            kw.pop("initial_eps", None)
        loss_thickness = (
            blowup_thickness
            if self._sdf_blowup_fraction != 0.0 and blowup_thickness is not None
            else sdf.thickness
        )
        if loss_thickness is not None:
            kw["thickness_np"] = np.asarray(
                loss_thickness, dtype=np.float32)
        kw.pop("bone_aware", None)
        kw.pop("bone_centers_np", None)
        kw.pop("bone_expected_counts_np", None)
        return kw
