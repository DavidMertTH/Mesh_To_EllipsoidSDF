"""Joint-driven primitive functions, a compact alternative to morph-key blending.

Each primitive gets one small polynomial of the rotations of the joints that
move it: its assigned bone, that bone's parent and children, and its skin
attachment joints.  Per joint, the bind-relative rotation quaternion gives 13
features:

    x, y, z, w-1, x², y², z², xy, xz, yz, x³, y³, z³

All of them are zero at the bind pose.  Each output also has a constant term
(``bias``): pose fits start from a neutral refit of the bind pose, so every
key carries the same offset from the base fit, which no joint feature can
express.  Outputs whose leave-one-out error is not below the error of
predicting no change are switched off (no morph for that output), so a
function never adds unexplained key noise.  ``gate_by_geometry`` then
checks the functions against the skinned mesh in random multi-axis poses and
switches off whole primitives whose function makes the fit worse there:
sweep keys rarely cover such poses, and parameter-space errors do not show
geometric harm (for example averaged role swaps of primitives at the elbow).

The coefficients are fitted by ridge regression on the trained morph keys.
The regularization is chosen per output by the closed-form leave-one-out
error.  The stored model is a fixed coefficient matrix plus a bias row per
primitive, independent of the number of fitted poses.

A primitive may instead carry a small neural network (``_hidden[i]`` =
``(A, b)``, made by the direct fit): the same features ``x`` first pass one
tanh layer, ``h = tanh(x·A + b)``, and the deltas are ``h·W + bias``.  The
direct fit stores ``bias`` so that the deltas are zero at the bind pose.
"""

from __future__ import annotations

import time

import numpy as np

from bone_ellipsoid_mapper import BoneLocalEllipsoids
from native_morph import (_multiply_quats, _pose_rotations, _rotation_exp,
                          _rotation_logs, _unit_quaternions)
from animation_preview import random_multi_axis_poses
from morph_error import SurfaceErrorMeter
from pose_correctives import PoseCorrectiveLibrary
from skeleton import Pose, Skeleton

FEATURES_PER_JOINT = 13
OUTPUTS = 11            # centre/size (3), log radii (3), rotation log (3), log exponents (2)
_LAMBDAS = np.logspace(-6, 1, 15)
_MIN_SAMPLES = 5
# An output is kept only if its leave-one-out error is below this fraction of
# the error of predicting zero (= no morph).
_GATE = 1.0
# An attachment bone more than CONTEXT_NEAR_BONES joints away from the
# primitive's bone joins its function inputs only from this share of the
# attachment on (the own bone, its parent and its children always do, nearer
# attachment bones from any weight).  Skin weights can carry tiny leaked
# influences of distant bones (SMPL-X: 0.01 % of the left shoulder at the
# knee); as an input, such a bone lets the function learn chance correlations
# of the random training poses, and the primitive then moves with an
# unrelated joint.  A threshold for every attachment bone (also the near
# ones) cost 2-3 % test error on two SMPL-X bodies (2026-12-07).
CONTEXT_MIN_ATTACHMENT = 0.02
CONTEXT_NEAR_BONES = 2


def _tree_distance(parents, a: int, b: int) -> int:
    """Number of joints between bones *a* and *b* in the skeleton tree."""
    up, x, steps = {}, int(a), 0
    while x >= 0:
        up[x] = steps
        x, steps = int(parents[x]), steps + 1
    x, steps = int(b), 0
    while x >= 0:
        if x in up:
            return up[x] + steps
        x, steps = int(parents[x]), steps + 1
    return len(parents)                      # separate trees


def context_joints(base: BoneLocalEllipsoids, i: int, assignments, parents, varying) -> list[int]:
    """Joints whose rotations drive primitive *i*: its bone, the bone's parent
    and children and its attachment bones (distant ones only with at least
    ``CONTEXT_MIN_ATTACHMENT`` of the attachment); varying joints only."""
    bones = len(parents)
    bone = int(assignments[i])
    joints = {bone}
    if parents[bone] >= 0:
        joints.add(int(parents[bone]))
    joints.update(int(child) for child in np.flatnonzero(parents == bone))
    if base.attachment_joints is not None and base.attachment_weights is not None:
        joints.update(int(j) for j, w in zip(base.attachment_joints[i], base.attachment_weights[i])
                      if w > 1e-6 and 0 <= j < bones
                      and (w >= CONTEXT_MIN_ATTACHMENT
                           or _tree_distance(parents, bone, int(j)) <= CONTEXT_NEAR_BONES))
    return sorted(j for j in joints if varying[j])


def joint_features(logs: np.ndarray) -> np.ndarray:
    """Quaternion polynomial features ``(..., B, 13)`` of rotation logs ``(..., B, 3)``."""
    q = _rotation_exp(np.asarray(logs, dtype=np.float64))
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([x, y, z, w - 1, x * x, y * y, z * z, x * y, x * z, y * z,
                     x ** 3, y ** 3, z ** 3], axis=-1)


def _design(features: np.ndarray) -> np.ndarray:
    """Flattened joint features ``(K, J*13)`` plus the constant column of the bias."""
    features = np.asarray(features, dtype=np.float64)
    return np.concatenate([features, np.ones((len(features), 1))], axis=1)


def _ridge_loo(features: np.ndarray, targets: np.ndarray):
    """Ridge weights (unscaled feature space), LOO error and LOO predictions per output.

    The leave-one-out prediction of sample k is the exact closed-form value
    of a ridge fit without sample k: ``y_k - residual_k / (1 - leverage_k)``.
    """
    count, width = features.shape
    scale = float(np.sqrt(np.mean(features ** 2) + 1e-12))
    scaled = features / scale
    # One eigendecomposition serves every regularization strength.
    eigenvalues, vectors = np.linalg.eigh(scaled.T @ scaled)
    projected = scaled @ vectors
    rhs = vectors.T @ (scaled.T @ targets)
    best = np.full(targets.shape[1], np.inf)
    weights = np.zeros((width, targets.shape[1]))
    held_out = np.zeros(targets.shape)
    for lam in _LAMBDAS:
        inverse = 1.0 / (np.maximum(eigenvalues, 0) + lam * count)
        candidate = vectors @ (inverse[:, None] * rhs)
        leverage = (projected ** 2) @ inverse
        residual = (targets - scaled @ candidate) / np.maximum(1 - leverage, 1e-6)[:, None]
        error = np.mean(residual ** 2, axis=0)
        better = error < best
        best[better] = error[better]
        weights[:, better] = candidate[:, better]
        held_out[:, better] = (targets - residual)[:, better]
    return weights / scale, best, held_out


class JointFunctionModel:
    """Per-primitive quaternion polynomials fitted to a morph-key library."""

    def __init__(self, skeleton: Skeleton, library: PoseCorrectiveLibrary):
        started = time.perf_counter()
        self.skeleton, self.library = skeleton, library
        base = library.base
        count, bones = base.num_ellipsoids, skeleton.num_bones
        keys = [key for key in library.keys if key.pose is not None]
        if len(keys) < _MIN_SAMPLES:
            raise ValueError(f"Joint functions need at least {_MIN_SAMPLES} fitted pose keys")
        self._base = base
        self._size = np.exp(np.mean(np.log(np.asarray(base.local_radii, dtype=np.float64)), axis=1))
        self._base_q = _unit_quaternions(base.local_rotations)
        self._base_log_radii = np.log(np.asarray(base.local_radii, dtype=np.float64))
        exponents = (np.ones((count, 2)) if base.shape_exponents is None
                     else np.asarray(base.shape_exponents, dtype=np.float64))
        self._base_log_exponents = np.log(np.clip(exponents, .1, 2))
        self._bind_inverse = _unit_quaternions(_pose_rotations(skeleton, library.base_pose)) * [-1, -1, -1, 1]

        logs = np.array([self.rotation_logs(key.pose) for key in keys])            # (K, B, 3)
        varying = np.ptp(logs, axis=0).max(axis=1) > 1e-6                            # (B,)
        targets = self._key_deltas(keys)                                             # (K, N, 11)
        features = joint_features(logs)                                              # (K, B, 13)
        assignments = np.asarray(base.bone_assignments, dtype=int)
        parents = np.array([bone.parent_index for bone in skeleton.bones])

        self.contexts, self._outputs, self._weights = [], [], []
        self._hidden = [None] * count
        self._low, self._high = np.zeros((count, OUTPUTS)), np.zeros((count, OUTPUTS))
        self._bias = np.zeros((count, OUTPUTS))
        explained, total = 0.0, 0.0
        self.gated_outputs, self.fitted_outputs = 0, 0
        self.disabled = np.zeros(count, dtype=bool)
        for i in range(count):
            joints = self._context(i, assignments, parents, varying, bones)
            active = np.flatnonzero(np.abs(targets[:, i]).max(axis=0) > 1e-9)
            self.contexts.append(joints)
            self._outputs.append(active)
            if not joints or not len(active):
                self._weights.append(np.zeros((len(joints) * FEATURES_PER_JOINT, len(active))))
                continue
            y = targets[:, i, active]
            weights, loo, _ = _ridge_loo(_design(features[:, joints].reshape(len(keys), -1)), y)
            gated = ~(loo < _GATE * np.mean(y ** 2, axis=0))
            weights[:, gated] = 0
            self._weights.append(weights[:-1])
            self._bias[i, active] = weights[-1]
            self.gated_outputs += int(gated.sum())
            self.fitted_outputs += len(active)
            span = y.max(axis=0) - y.min(axis=0)
            self._low[i, active] = np.minimum(y.min(axis=0) - .1 * span, 0)
            self._high[i, active] = np.maximum(y.max(axis=0) + .1 * span, 0)
            variance = y.var(axis=0)
            explained += float(np.sum(variance - np.minimum(loo, variance)))
            total += float(np.sum(variance))
        self.sample_count = len(keys)
        # Kept for inspection (fit quality per primitive in the morph-curve view).
        self.key_indices = [index for index, key in enumerate(library.keys) if key.pose is not None]
        self._train_logs, self._train_targets = logs, targets
        self.coefficient_count = int(sum(w.size for w in self._weights) + sum(len(a) for a in self._outputs))
        self.explained_variance = explained / total if total > 0 else 0.0
        self.fit_seconds = time.perf_counter() - started

    # ── data ──
    def rotation_logs(self, pose: Pose | None) -> np.ndarray:
        """Bind-relative joint rotation vectors ``(B, 3)``."""
        current = _pose_rotations(self.skeleton, pose)
        return _rotation_logs(_multiply_quats(self._bind_inverse, current))

    def _key_deltas(self, keys) -> np.ndarray:
        count = self._base.num_ellipsoids
        rows = []
        for key in keys:
            exponents = (np.zeros((count, 2)) if key.delta_log_shape_exponents is None
                         else np.asarray(key.delta_log_shape_exponents, dtype=np.float64))
            rows.append(np.concatenate([
                np.asarray(key.delta_centers, dtype=np.float64) / self._size[:, None],
                np.asarray(key.delta_log_radii, dtype=np.float64),
                _rotation_logs(_unit_quaternions(key.delta_rotations)),
                exponents], axis=1))
        return np.asarray(rows)

    def _context(self, i, assignments, parents, varying, bones):
        return context_joints(self._base, i, assignments, parents[:bones], varying)

    # ── runtime ──
    @property
    def hidden_units(self) -> int:
        """Width of the neural functions' hidden layer (0: every function is a polynomial)."""
        return max((len(h[1]) for h in getattr(self, "_hidden", ()) if h is not None), default=0)

    def _function(self, index: int, features: np.ndarray) -> np.ndarray:
        """Unclipped deltas ``(M, len(outputs))`` of primitive *index* for flat context features ``(M, F)``."""
        hidden = self._hidden[index] if getattr(self, "_hidden", None) is not None else None
        if hidden is not None:
            features = np.tanh(features @ hidden[0] + hidden[1])
        return features @ self._weights[index] + self._bias[index, self._outputs[index]]

    def deltas(self, pose: Pose | None) -> np.ndarray:
        """Predicted per-primitive deltas ``(N, 11)`` for *pose*."""
        features = joint_features(self.rotation_logs(pose))
        out = np.zeros((self._base.num_ellipsoids, OUTPUTS))
        for i, (joints, active) in enumerate(zip(self.contexts, self._outputs)):
            if joints and len(active):
                out[i, active] = self._function(i, features[joints].reshape(1, -1))[0]
        return np.clip(out, self._low, self._high)

    def primitive_deltas(self, index: int, logs: np.ndarray) -> np.ndarray:
        """Predicted deltas ``(M, 11)`` of primitive *index* for joint logs ``(M, B, 3)``.

        *logs* are bind-relative rotation vectors (radians), as ``rotation_logs`` returns.
        """
        logs = np.asarray(logs, dtype=np.float64)
        out = np.zeros((len(logs), OUTPUTS))
        joints, active = self.contexts[index], self._outputs[index]
        if joints and len(active) and len(logs):       # no training poses: nothing to predict
            out[:, active] = self._function(index, joint_features(logs[:, joints]).reshape(len(logs), -1))
        return np.clip(out, self._low[index], self._high[index])

    def training_check(self, index: int):
        """Targets, fitted and leave-one-out deltas ``(K, 11)`` of primitive *index*.

        Rows follow ``key_indices`` (the fitted keys with a pose).  *fitted* is
        what the runtime evaluates at each training pose; *held_out* predicts
        every pose from a fit without it (exact closed form for ridge).
        """
        targets = self._train_targets[:, index].copy()
        fitted = self.primitive_deltas(index, self._train_logs)
        held_out = np.zeros_like(targets)
        joints, active = self.contexts[index], self._outputs[index]
        if joints and len(active) and len(targets):
            features = _design(joint_features(self._train_logs[:, joints]).reshape(len(targets), -1))
            held_out[:, active] = _ridge_loo(features, targets[:, active])[2]
        return targets, fitted, held_out

    def primitive_parameters(self, index: int, deltas: np.ndarray):
        """Local centres, radii, rotation Δ (degrees) and exponents for delta rows of one primitive."""
        deltas = np.atleast_2d(np.asarray(deltas, dtype=np.float64))
        centers = np.asarray(self._base.local_centers[index], dtype=np.float64) + deltas[:, :3] * self._size[index]
        radii = np.exp(self._base_log_radii[index] + deltas[:, 3:6])
        exponents = np.exp(np.clip(self._base_log_exponents[index] + deltas[:, 9:11], np.log(.1), np.log(2)))
        return centers, radii, np.degrees(deltas[:, 6:9]), exponents

    def evaluate(self, pose: Pose | None) -> BoneLocalEllipsoids:
        """Bone-local primitives for *pose*, as the morph driver returns them."""
        delta = self.deltas(pose)
        base = self._base
        rotations = _multiply_quats(self._base_q, _rotation_exp(delta[:, 6:9]))
        exponents = np.exp(np.clip(self._base_log_exponents + delta[:, 9:11], np.log(.1), np.log(2)))
        return BoneLocalEllipsoids(
            local_centers=np.asarray(base.local_centers + delta[:, :3] * self._size[:, None], dtype=np.float32),
            local_radii=np.asarray(np.exp(self._base_log_radii + delta[:, 3:6]), dtype=np.float32),
            local_rotations=np.asarray(rotations, dtype=np.float32),
            bone_assignments=np.asarray(base.bone_assignments).copy(),
            attachment_joints=None if base.attachment_joints is None else base.attachment_joints.copy(),
            attachment_weights=None if base.attachment_weights is None else base.attachment_weights.copy(),
            primitive_type=base.primitive_type,
            shape_exponents=np.asarray(exponents, dtype=np.float32))

    def gate_by_geometry(self, rigged, *, poses=None, count: int = 30, seed: int = 5,
                         meter: SurfaceErrorMeter | None = None) -> int:
        """Switch off primitives whose function worsens the skinned-mesh fit; returns how many.

        The test poses default to *count* random multi-axis poses inside the
        joint limits (every joint moves).  A switched-off primitive keeps its
        base shape in every pose, like "no morph".
        """
        if poses is None:
            poses = random_multi_axis_poses(self.skeleton, count, move_probability=1.0,
                                            coverage=0.9, seed=seed)
        if meter is None:
            meter = SurfaceErrorMeter(rigged, self._base, self.library.base_pose)
        net = np.zeros(self._base.num_ellipsoids)
        for pose in poses:
            net += meter.primitive_effect(pose, self._base, self.evaluate(pose))
        off = (net > 0) & ~self.disabled
        for i in np.flatnonzero(off):
            self._weights[i] = np.zeros_like(self._weights[i])
            self._bias[i] = 0
        self.disabled |= off
        return int(off.sum())

    def summary(self) -> str:
        form = f" (neural, {self.hidden_units} hidden units)" if self.hidden_units else ""
        explained = (f" · {self.explained_variance:.0%} of held-out variation explained"
                     if self.explained_variance > 0 else "")
        return (f"{len(self.contexts)} joint functions{form} · {self.coefficient_count:,} coefficients"
                + explained
                + (f" · {self.gated_outputs:,} of {self.fitted_outputs:,} outputs off (noise)"
                   if getattr(self, "gated_outputs", 0) else "")
                + (f" · {int(np.sum(self.disabled))} primitives off (worse than no morph)"
                   if np.any(getattr(self, "disabled", False)) else ""))
