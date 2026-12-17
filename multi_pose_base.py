"""Multi-pose base fit (prototype).

Today the base is fitted at the bind pose only.  The bone-aware part of that
fit (``bone_motion``) looks at 24 test poses, but only as a penalty on the
primitives' own surface probes (poke-out / retreat against the posed skin),
and its weight fades to 0 for the last quarter of the steps.  The poses
themselves come afterwards: the joint functions (``direct_morph_fit``) bend
the bind-pose base into every pose, and they are zero at the bind pose, so
the bind pose stays exactly the base.

This module fits the *static* base on many skinned poses at once: one set of
bone-local parameters (centres, radii, rotations, exponents), posed rigidly by
each primitive's attachment blend exactly as at runtime, minimises the direct
fit's sample loss over the bind pose and random multi-axis poses together.
``bind_share`` sets how much of the loss the bind pose carries.

``learn_attachments``: the attachment weights (which bones a primitive follows
and how much) are free as well, as a softmax over ``ATTACH_SLOTS`` candidate
bones per primitive: its current attachments, then the primary bone's parent
and children.  At runtime a primitive follows the same blend, so the result
needs no format or runtime change.

``maintain``: the same budget-neutral structure step as the motion split, but
driven by the multi-pose error.  Every ``maintain_every`` steps the primitives
that win the least visible skin over all poses are removed and the same number
of the ones with the most error are halved (``direct_morph_fit.split_primitives``);
the primitive count stays the same.

``final_bind_refit``: after the multi-pose rounds every shape is refitted at
the bind pose only (structure and attachments kept), so the multi-pose part
only decides *which* primitives exist and which bones they follow.

Everything here reuses ``direct_morph_fit``: samples (``build_pose_data``),
the loss (``DirectFunctionFit.geometry``), candidates, the CUDA-graph training
loop with validation and auto-stop (``DirectFunctionFit.train``).

Findings (2026-12-15, T-Pose rig, paper base ``pose_eval/out/final``, 195 SQ;
mean visible-surface |SDF| in % of height; harness
``pose_eval/multi_pose_base_ab.py``, one seed unless noted):

* Rigid (no joint functions) a multi-pose base is far better in motion:
  random poses 0.149 -> 0.087 (static values + attachments), 0.078 with the
  structure rounds; clips 0.161 -> 0.077.  The bind pose pays for it
  (0.040 -> 0.062-0.069) unless it carries most of the loss: bind share 75 %
  (100 random poses) keeps it at 0.039 with random 0.085.
* With the app's joint functions on top, refitted *values* do not help
  (random 0.063 -> 0.066): the functions are zero at the bind pose, so the
  base there is final, and they already do the pose part.  Base and
  functions trained together (free bias, bind share 5-25 %) did not help
  either.  Attachments alone: rigid -20 %, with functions unchanged.
* *Structure* helps: the bind-fitted base has 12 primitives that win no
  visible skin in any of 375 poses and 34 below 0.05 %.  Three rounds of
  "remove 10 unused, halve the 10 with the most multi-pose error" plus free
  attachments, then a bind-only refit: bind 0.040 -> 0.032, random
  0.063 -> 0.055, clips 0.064 -> 0.056 after the joint functions (3 seeds,
  spread <= 0.0015), at the same primitive count (today's motion split with
  +40 SQ: 0.034 / 0.056 / 0.058; both together: 0.033 / 0.051 / 0.050).
  Bind share 75 % (100 random poses) without the bind refit: 0.039 / 0.056 /
  0.056 and rigid random 0.084.  The same rounds on bind-pose data alone
  reach random 0.059, clips 0.061.  More or bigger rounds (10×6, 20×3) were
  worse.
* SMPL-X female mean (the saved app set, 239 SQ, already motion-split):
  random 0.060 -> 0.050 (-17 %), bind 0.044 -> 0.030; 75 % bind share:
  0.050, rigid 0.225 -> 0.087.  Female Mannequin: random -22 %, but the bind
  pose got worse (0.066 -> 0.113) and the bind refit did not recover it; that
  rig's pose errors are ~6x larger everywhere.

In the app (``DirectFitSettings.base_method``, rig panel "Base layout") the
step runs in the direct-fit worker before the motion split, with the presets
in ``PRESETS``.  On a mirror-symmetric rig (``plane``) the random poses come
with their mirror images, twins are removed and halved together and every
round ends with exactly mirrored shapes and attachments.

The ``CANDIDATES`` pin matters: ``train`` refreshes the candidates with its
default K, and a refresh with another K allocates a new tensor while the
captured CUDA graph keeps reading the freed one (device-side assert).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from bone_ellipsoid_mapper import BoneLocalEllipsoids
from direct_morph_fit import (LOG_EPS_HI, LOG_EPS_LO, OUTPUTS, DirectFunctionFit, PoseData, build_pose_data,
                              choose_split, default_scale, quat_mul, rot_exp, split_primitives,
                              training_pose_set)
from animation_preview import random_multi_axis_poses
from native_morph import _multiply_quats
from rig_world_transform import RigWorldTransform, _normalize
from skeleton import Pose, mat4_decompose
from superquadric_geometry import EPS_MAX, EPS_MIN

ATTACH_SLOTS = 4            # bones a primitive may follow (the runtime mapper's influence count)
ATTACH_FLOOR = 1e-4         # starting weight of a candidate bone the primitive did not follow yet
ATTACH_KEEP = 5e-3          # weights below this are dropped when the result is baked
CANDIDATES = 24             # nearest primitives per sample (the shapes move more than in a function fit)


# ── per-bone pose maps ──────────────────────────────────────────────────────

def bone_pose_maps(skeleton, poses):
    """``(linear (S,B,3,3), offset (S,B,3), quat (S,B,4))``: bind-world -> posed-world map of every bone.

    The same per-bone quantities ``RigWorldTransform.pose_map`` blends per primitive.
    """
    bind = skeleton.compute_world_transforms(None)
    bind_q = np.array([mat4_decompose(m)[1] for m in bind])
    bind_inv = bind_q * [-1, -1, -1, 1] / np.linalg.norm(bind_q, axis=1, keepdims=True) ** 2
    lin, off, qs = [], [], []
    for pose in poses:
        posed = skeleton.compute_world_transforms(pose)
        try:
            dl = np.transpose(np.linalg.solve(np.transpose(bind[:, :3, :3], (0, 2, 1)),
                                              np.transpose(posed[:, :3, :3], (0, 2, 1))), (0, 2, 1))
        except np.linalg.LinAlgError:
            dl = posed[:, :3, :3] @ np.linalg.pinv(bind[:, :3, :3])
        lin.append(dl)
        off.append(posed[:, :3, 3] - np.einsum("bij,bj->bi", dl, bind[:, :3, 3]))
        pose_q = np.array([mat4_decompose(m)[1] for m in posed])
        qs.append(_normalize(_multiply_quats(pose_q, bind_inv)))
    return (np.asarray(lin, np.float32), np.asarray(off, np.float32), np.asarray(qs, np.float32))


def attachment_candidates(skeleton, base: BoneLocalEllipsoids, slots: int = ATTACH_SLOTS):
    """``(joints (N,K) int, weights (N,K), valid (N,K) bool)``: current attachments, then parent and children."""
    count, bones = base.num_ellipsoids, skeleton.num_bones
    primary = np.asarray(base.bone_assignments, int)
    parents = np.array([b.parent_index for b in skeleton.bones])
    children = [np.flatnonzero(parents == b) for b in range(bones)]
    joints_world = np.array([m[:3, 3] for m in skeleton.compute_world_transforms(None)])
    rest = RigWorldTransform(skeleton, base).apply(base, RigWorldTransform(skeleton, base).pose_map(None))[0]
    aj = (np.asarray(base.attachment_joints, int) if base.attachment_joints is not None
          else primary[:, None])
    aw = (np.asarray(base.attachment_weights, np.float64) if base.attachment_weights is not None
          else np.ones((count, 1)))
    J = np.tile(primary[:, None], (1, slots))
    W = np.zeros((count, slots))
    V = np.zeros((count, slots), bool)
    for i in range(count):
        chosen, weights = [], []
        order = np.argsort(-aw[i])
        for k in order:
            j, w = int(aj[i, k]), float(aw[i, k])
            if w > 1e-8 and 0 <= j < bones and j not in chosen:
                chosen.append(j)
                weights.append(w)
        if not chosen:
            chosen, weights = [int(primary[i])], [1.0]
        # More candidates: the primary bone itself, its parent, its children (nearest joint first).
        extra = [int(primary[i])] + ([int(parents[primary[i]])] if parents[primary[i]] >= 0 else [])
        kids = list(children[primary[i]])
        kids.sort(key=lambda c: float(np.linalg.norm(joints_world[c] - rest[i])))
        extra += [int(c) for c in kids]
        for j in extra:
            if len(chosen) >= slots:
                break
            if j not in chosen:
                chosen.append(j)
                weights.append(0.0)
        chosen, weights = chosen[:slots], np.asarray(weights[:slots])
        weights = weights / max(weights.sum(), 1e-12)
        J[i, :len(chosen)] = chosen
        W[i, :len(chosen)] = weights
        V[i, :len(chosen)] = True
    return J, W, V


# ── the fit ─────────────────────────────────────────────────────────────────

class MultiPoseBaseFit(DirectFunctionFit):
    """One set of static bone-local deltas (and optionally attachment weights) shared by every pose."""

    def __init__(self, torch, rigged, base, base_pose, *, learn_attachments=False, attachment_scale=3.0,
                 radii_trust=6.0, device="cuda", fast=True, free=None, fit_shape=True):
        super().__init__(torch, rigged, base, base_pose, radii_trust=radii_trust, device=device, fast=fast)
        mask = np.repeat(self.active[None], base.num_ellipsoids, 0)       # every primitive may change
        if not fit_shape:                                                 # attachments only: the bind pose stays exact
            mask[:] = False
        if free is not None:
            mask[~np.isin(np.arange(base.num_ellipsoids), np.asarray(free, np.int64))] = False
        self._out_mask = torch.tensor(mask, dtype=torch.float32, device=device)
        self.free = torch.zeros((base.num_ellipsoids, OUTPUTS), device=device, requires_grad=True)
        self.learn_attachments = bool(learn_attachments)
        self.attachment_scale = float(attachment_scale)
        self.logits = None
        if self.learn_attachments:
            skeleton = rigged.skeleton
            J, W, V = attachment_candidates(skeleton, base)
            logits = np.where(V, np.log(np.maximum(W, ATTACH_FLOOR)), -30.0) / self.attachment_scale
            self._cand = torch.tensor(J, dtype=torch.long, device=device)
            self._cand_valid = torch.tensor(V, dtype=torch.float32, device=device)
            self.logits = torch.tensor(logits, dtype=torch.float32, device=device).requires_grad_(True)
            bind = skeleton.compute_world_transforms(None)
            primary = np.asarray(base.bone_assignments, int)
            bind_q = np.array([mat4_decompose(m)[1] for m in bind])
            self._primary_R = torch.tensor(bind[primary, :3, :3], dtype=torch.float32, device=device)
            self._primary_t = torch.tensor(bind[primary, :3, 3], dtype=torch.float32, device=device)
            self._primary_q = torch.tensor(bind_q[primary], dtype=torch.float32, device=device)

    def refresh_candidates(self, data: PoseData, k=None, chunk=4000):
        """Always ``CANDIDATES`` per sample: ``train`` refreshes with the default K, and a refresh
        of another K would allocate a new tensor while the captured step still reads the old one."""
        super().refresh_candidates(data, k=CANDIDATES, chunk=chunk)

    def parameters(self, fit_bias=False) -> list:
        return ([self.free] if self._out_mask.any() else []) + ([self.logits] if self.logits is not None else [])

    def regularizer(self, log_r, *, ridge=0.0, elongation_weight=1.0):
        torch = self.torch
        aspect = log_r.max(-1).values - log_r.min(-1).values
        return elongation_weight * (torch.relu(aspect - self._aspect_limit[None]) ** 2).mean()

    def deltas(self, features, W=None, bias=None):
        raw = self.free[None].expand(features.shape[0], -1, -1) * self._out_mask[None]
        t = self.log_trust
        return self.torch.cat([raw[..., :3], raw[..., 3:6].clamp(-t, t), raw[..., 6:]], -1)

    def attachment_weights(self):
        torch = self.torch
        z = self.logits * self.attachment_scale
        z = torch.where(self._cand_valid > 0, z, torch.full_like(z, -1e4))
        return torch.softmax(z, -1)

    def attach_data(self, data: PoseData) -> PoseData:
        """Store the per-bone pose maps of *data*'s poses on it (needed with ``learn_attachments``)."""
        if self.learn_attachments and getattr(data, "bone_linear", None) is None:
            lin, off, q = bone_pose_maps(self.rigged.skeleton, data.poses)
            t = lambda a: self.torch.tensor(a, dtype=self.torch.float32, device=self.device)  # noqa: E731
            data.bone_linear, data.bone_offset, data.bone_quat = t(lin), t(off), t(q)
        return data

    def posed(self, data: PoseData, idx, W=None, bias=None):
        if not self.learn_attachments:
            return super().posed(data, idx, W, bias)
        torch = self.torch
        d = self.deltas(data.features[idx], W, bias)
        c_local = self._base_c[None] + d[..., 0:3] * self._size[None, :, None]
        log_r = self._base_logr[None] + d[..., 3:6]
        q_local = quat_mul(torch, self._base_q[None].expand_as(d[..., :4]), rot_exp(torch, d[..., 6:9]))
        log_e = (self._base_loge[None] + d[..., 9:11]).clamp(LOG_EPS_LO, LOG_EPS_HI)
        w = self.attachment_weights()                                    # (N, K)
        L = data.bone_linear[idx][:, self._cand]                          # (S, N, K, 3, 3)
        O = data.bone_offset[idx][:, self._cand]                          # (S, N, K, 3)
        Q = data.bone_quat[idx][:, self._cand]                            # (S, N, K, 4)
        lin = (w[None, :, :, None, None] * L).sum(2)
        off = (w[None, :, :, None] * O).sum(2)
        linear = lin @ self._primary_R[None]
        offset = torch.einsum("snij,nj->sni", lin, self._primary_t) + off
        sign = torch.where((Q * Q[:, :, :1]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        qb = (w[None, :, :, None] * sign * Q).sum(2)
        qb = qb / qb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        prefix = quat_mul(torch, qb, self._primary_q[None].expand_as(qb))
        centers = torch.einsum("snij,snj->sni", linear, c_local) + offset
        rotations = quat_mul(torch, prefix, q_local)
        return centers, rotations, log_r, log_e, d

    def baked(self) -> BoneLocalEllipsoids:
        """The base with the static deltas (and the learned attachments) applied."""
        torch, base = self.torch, self.base
        with torch.no_grad():
            d = self.deltas(self.free[:1])[0]
            centers = self._base_c + d[:, 0:3] * self._size[:, None]
            radii = (self._base_logr + d[:, 3:6]).exp()
            q = quat_mul(torch, self._base_q, rot_exp(torch, d[:, 6:9]))
            q = q / q.norm(dim=-1, keepdim=True)
            exponents = (self._base_loge + d[:, 9:11]).clamp(LOG_EPS_LO, LOG_EPS_HI).exp()
            joints, weights = base.attachment_joints, base.attachment_weights
            if self.learn_attachments:
                w = self.attachment_weights().cpu().numpy().astype(np.float64)
                J = self._cand.cpu().numpy()
                w = np.where(w < ATTACH_KEEP, 0.0, w)
                w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
                order = np.argsort(-w, axis=1)
                joints = np.take_along_axis(J, order, 1).astype(np.int32)
                weights = np.take_along_axis(w, order, 1).astype(np.float32)
                primary = np.asarray(base.bone_assignments, np.int32)
                joints = np.where(weights > 0, joints, primary[:, None]).astype(np.int32)
        return BoneLocalEllipsoids(
            local_centers=centers.cpu().numpy().astype(np.float32),
            local_radii=radii.cpu().numpy().astype(np.float32),
            local_rotations=q.cpu().numpy().astype(np.float32),
            bone_assignments=base.bone_assignments, attachment_joints=joints,
            attachment_weights=weights, primitive_type=base.primitive_type,
            shape_exponents=(None if base.shape_exponents is None
                             else np.clip(exponents.cpu().numpy(), EPS_MIN, EPS_MAX).astype(np.float32)))


# ── driver ──────────────────────────────────────────────────────────────────

@dataclass
class MultiPoseSettings:
    poses: int = 300            # random training poses (plus the bind pose copies)
    bind_share: float = 0.25    # share of the training poses that are the bind pose (own sample draws)
    steps: int = 3000           # maximum (auto-stop)
    lr: float = 3e-3
    batch: int = 8
    samples_per_kind: int = 6000
    coverage: float = 0.9
    learn_attachments: bool = False
    # False: only the attachments change (needs learn_attachments); the bind pose then stays exactly the base.
    fit_shape: bool = True
    seed: int = 31
    radii_trust: float = 6.0
    validation_poses: int = 30
    eval_every: int = 50
    stop_window: int = 300
    stop_tail: int = 300
    refresh_every: int = 200
    fast: bool = True
    # Budget-neutral structure rounds: remove / halve this many primitives every maintain_every steps.
    maintain: int = 0
    maintain_every: int = 1000
    maintain_rounds: int = 0
    # Steps of a final bind-pose-only refit of every shape (attachments and structure kept); 0 = off.
    # The multi-pose rounds then only choose the structure and the attachments.
    final_bind_refit: int = 0

    def planned_steps(self) -> int:
        rounds = int(self.maintain_rounds) if self.maintain > 0 else 0
        return rounds * int(self.maintain_every) + int(self.steps) + int(self.final_bind_refit)


# The base methods the app offers before the joint functions (``DirectFitSettings.base_method``).
# "bind": the base as fitted.  "multi_pose": structure and attachments from the multi-pose rounds,
# shapes refitted at the bind pose (best with joint functions).  "multi_pose_shape": the shapes
# stay fitted to all poses at 75 % bind weight (best without joint functions, same with them).
PRESETS = {
    "multi_pose": dict(bind_share=0.25, learn_attachments=True, maintain=10, maintain_rounds=3,
                       final_bind_refit=1500),
    "multi_pose_shape": dict(bind_share=0.75, poses=100, learn_attachments=True, maintain=10,
                             maintain_rounds=3),
}
BASE_METHODS = ("bind",) + tuple(PRESETS)


def preset(method: str, **overrides) -> MultiPoseSettings | None:
    """Settings of an app base method (None for ``"bind"``)."""
    if method in (None, "", "bind"):
        return None
    if method not in PRESETS:
        raise ValueError(f"unknown base method {method!r} (one of {', '.join(BASE_METHODS)})")
    return MultiPoseSettings(**{**PRESETS[method], **overrides})


BIND_ONLY_SETS = 32         # sample sets of the bind pose when bind_share >= 1 (bind-only control)


def _bind_copies(share: float, random: int) -> int:
    """Bind-pose copies next to *random* random poses so that they make up *share* of the poses."""
    share = float(np.clip(share, 0.0, 0.95))
    return max(1, int(round(share * random / (1.0 - share)))) if share > 0 else 1


def _pose_list(skeleton, settings: MultiPoseSettings, base_pose, seed, plane=None):
    """``(poses, binds)``: bind-pose copies, then random poses (closed under mirroring with *plane*)."""
    if settings.bind_share >= 1.0:
        return [base_pose] * BIND_ONLY_SETS, BIND_ONLY_SETS
    random = training_pose_set(skeleton, settings.poses, coverage=settings.coverage, seed=seed,
                               base_pose=base_pose)[1:]
    if plane is not None:
        from mirror_tie import mirrored_pose_set
        mirrored = mirrored_pose_set(skeleton, [base_pose] + random, plane)
        if mirrored is not None:
            random = mirrored[0][1:]
    binds = _bind_copies(settings.bind_share, len(random))
    return [base_pose] * binds + random, binds


def build_data(torch, rigged, base, base_pose, settings: MultiPoseSettings, *, device="cuda", log=print,
               plane=None, should_stop=None):
    """Training and validation samples (bind copies first, then random poses), shared by every refit round.

    *plane* (``(axis, coord)``): the random training poses come with their mirror images.
    """
    skeleton = rigged.skeleton
    scale = default_scale(rigged.vertices)
    poses, binds = _pose_list(skeleton, settings, base_pose, settings.seed, plane)
    n = int(settings.samples_per_kind)
    data = build_pose_data(torch, rigged, base, base_pose, poses, device=device, surface=n, near=n, wide=n,
                           scale=scale, seed=settings.seed + 1, skip_buried=True, log=None, fast=settings.fast,
                           should_stop=should_stop)
    if settings.bind_share >= 1.0:
        vrandom, vbinds = [], 8
    else:
        vrandom = random_multi_axis_poses(skeleton, settings.validation_poses, move_probability=1.0,
                                          coverage=settings.coverage, seed=settings.seed + 455)
        vbinds = _bind_copies(settings.bind_share, len(vrandom))
    validation = build_pose_data(torch, rigged, base, base_pose, [base_pose] * vbinds + vrandom, device=device,
                                 surface=n, near=n, wide=n, scale=scale, seed=settings.seed + 2,
                                 skip_buried=True, log=None, fast=settings.fast, should_stop=should_stop)
    if log is not None:
        log(f"multi-pose samples: {len(poses)} training poses ({binds} bind copies), "
            f"{len(validation)} validation ({vbinds} bind), {data.seconds + validation.seconds:.1f} s")
    return data, validation, scale


def primitive_usage(fit: MultiPoseBaseFit, data: PoseData):
    """``(wins, error)`` per primitive: visible surface samples won and their |union SDF| summed (all poses)."""
    from direct_morph_fit import winner_union_distance
    torch = fit.torch
    fit.refresh_candidates(data)
    count = fit.base.num_ellipsoids
    wins = torch.zeros(count, device=data.points.device)
    error = torch.zeros(count, device=data.points.device)
    with torch.no_grad():
        for s in range(0, len(data), 16):
            idx = torch.arange(s, min(s + 16, len(data)), device=fit.device)
            c, q, log_r, log_e, _ = fit.posed(data, idx)
            union, win = winner_union_distance(torch, data.points[idx, :data.surface], c, q, log_r.exp(),
                                               log_e.exp(), data.candidates[idx, :data.surface])
            keep = (data.keep[idx, :data.surface] if data.keep is not None else torch.ones_like(union))
            win = win.long()
            wins.index_add_(0, win.reshape(-1), keep.reshape(-1))
            error.index_add_(0, win.reshape(-1), (keep * union.abs()).reshape(-1))
    return wins.cpu().numpy(), error.cpu().numpy()


def _remove(base: BoneLocalEllipsoids, drop) -> BoneLocalEllipsoids:
    keep = np.setdiff1d(np.arange(base.num_ellipsoids), np.asarray(drop, np.int64))
    col = lambda a: None if a is None else np.asarray(a)[keep]    # noqa: E731
    return BoneLocalEllipsoids(local_centers=col(base.local_centers), local_radii=col(base.local_radii),
                               local_rotations=col(base.local_rotations),
                               bone_assignments=col(base.bone_assignments),
                               attachment_joints=col(base.attachment_joints),
                               attachment_weights=col(base.attachment_weights),
                               primitive_type=base.primitive_type, shape_exponents=col(base.shape_exponents))


def _twin_groups(count: int, partners) -> list:
    """Primitive groups that change together: mirror twins, else single primitives."""
    groups, seen = [], set()
    for i in range(count):
        if i in seen:
            continue
        j = int(partners[i]) if partners is not None else -1
        group = [i] if j < 0 or j == i else sorted({i, j})
        seen.update(group)
        groups.append(group)
    return groups


def choose_removal(wins, partners, count: int) -> np.ndarray:
    """The *count* least-used primitives (visible skin won per primitive); twins go together."""
    wins = np.asarray(wins, np.float64)
    groups = sorted(_twin_groups(len(wins), partners), key=lambda g: float(wins[g].sum()) / len(g))
    chosen = []
    for group in groups:
        if len(chosen) + len(group) <= count:
            chosen += group
        if len(chosen) >= count:
            break
    return np.asarray(sorted(chosen), np.int64)


def maintain_structure(fit: MultiPoseBaseFit, base: BoneLocalEllipsoids, data: PoseData, count: int, log=print,
                       partners=None):
    """Remove the *count* least-used primitives and halve the *count* with the most multi-pose error.

    *partners* (mirror twin per primitive, see ``MirrorPairs.partners``): twins are removed and halved together.
    """
    wins, error = primitive_usage(fit, data)
    drop = choose_removal(wins, partners, count)
    rest_error = error.copy()
    rest_error[drop] = 0.0
    halve = choose_split(rest_error, partners, count)
    if log is not None and len(drop):
        log(f"  maintenance: removing {len(drop)} (wins {wins[drop].min():.0f}-{wins[drop].max():.0f}), "
            f"halving {len(halve)} (error share {error[halve].sum() / max(error.sum(), 1e-12):.1%})")
    split = split_primitives(base, halve)               # halves appended at the end
    return _remove(split, drop)


def symmetrize_attachments(base: BoneLocalEllipsoids, pairs, bone_map, slots: int = ATTACH_SLOTS):
    """*base* with the attachments of every twin pair made mirror images (the mean of both)."""
    if pairs is None or not len(pairs) or bone_map is None or base.attachment_joints is None:
        return base
    J = np.asarray(base.attachment_joints, np.int64)
    W = np.asarray(base.attachment_weights, np.float64)
    width = max(int(slots), J.shape[1])
    primary = np.asarray(base.bone_assignments, np.int64)
    out_j = np.tile(primary[:, None], (1, width))
    out_w = np.zeros((base.num_ellipsoids, width))
    out_j[:, :J.shape[1]], out_w[:, :W.shape[1]] = J, W

    def write(i, items):
        items = sorted(items, key=lambda kv: -kv[1])[:width]
        total = sum(w for _, w in items) or 1.0
        out_j[i], out_w[i] = primary[i], 0.0
        for k, (j, w) in enumerate(items):
            out_j[i, k], out_w[i, k] = j, w / total

    for s, t in zip(pairs.source, pairs.target):
        acc = {}
        for j, w in zip(J[t], W[t]):
            if w > 0:
                acc[int(j)] = acc.get(int(j), 0.0) + .5 * w
        for j, w in zip(J[s], W[s]):
            if w > 0:
                m = int(bone_map[j])
                acc[m] = acc.get(m, 0.0) + .5 * w
        write(t, acc.items())
        if s != t:
            write(s, [(int(bone_map[j]), w) for j, w in acc.items()])
    return BoneLocalEllipsoids(local_centers=base.local_centers, local_radii=base.local_radii,
                               local_rotations=base.local_rotations, bone_assignments=base.bone_assignments,
                               attachment_joints=out_j[:, :width].astype(np.int32),
                               attachment_weights=out_w[:, :width].astype(np.float32),
                               primitive_type=base.primitive_type, shape_exponents=base.shape_exponents)


def _mirror_state(rigged, base_pose, plane):
    """``(plane, bone map)`` when the rig is mirror-symmetric, else ``(None, None)``."""
    if plane is None:
        return None, None
    from mirror_tie import mirror_bones
    bones = mirror_bones(rigged.skeleton, plane)
    return (plane, bones) if bones is not None else (None, None)


def symmetrize_base(rigged, base, base_pose, plane, bone_map):
    """``(base, pairs)``: twins found at the bind pose made exact mirror images (shapes and attachments)."""
    if plane is None:
        return base, None
    from mirror_tie import find_pairs, symmetrize
    pairs = find_pairs(rigged, base, base_pose, plane=plane)
    if pairs is None:
        return base, None
    base = symmetrize_attachments(base, pairs, bone_map)
    return symmetrize(rigged, base, base_pose, pairs), pairs


def fit_multi_pose_base(torch, rigged, base: BoneLocalEllipsoids, base_pose: Pose | None = None,
                        settings: MultiPoseSettings | None = None, *, device="cuda", data=None, log=print,
                        plane=None, progress=None, should_stop=None):
    """*base* refitted on the bind pose and random poses at once.  Returns ``(base, info)``.

    *plane* (``(axis, coord)`` of a mirror-symmetric rig, ``mirror_tie.mirror_plane``): the
    training poses come with their mirror images, twins are removed and halved together and
    every round ends with an exactly symmetric layout (shapes and attachments).
    ``progress(done, total, message)`` reports steps; ``should_stop()`` cancels
    (``direct_morph_fit.DirectFitCanceled``).
    """
    from direct_morph_fit import DirectFitCanceled, remap_pose_data
    settings = settings or MultiPoseSettings()
    base_pose = base_pose if base_pose is not None else Pose.t_pose()
    plane, bone_map = _mirror_state(rigged, base_pose, plane)
    started = time.perf_counter()
    total = settings.planned_steps()
    done = [0]

    def report(message):
        if progress is not None:
            progress(min(done[0], total), total, message)

    def stopped():
        return should_stop is not None and should_stop()

    def steps_reporter(label):
        first = done[0]

        def on_step(step, planned, _train):
            done[0] = first + int(step)
            report(f"{label} · step {step:,}/{planned:,}")
        return on_step

    report("Multi-pose base: sampling the skinned mesh…")
    if data is None:
        data = build_data(torch, rigged, base, base_pose, settings, device=device, log=log, plane=plane,
                          should_stop=should_stop)
    train, validation, scale = data
    rounds = int(settings.maintain_rounds) if settings.maintain > 0 else 0
    info = dict(rounds=[], start_primitives=base.num_ellipsoids, mirror=plane is not None)
    current, pairs = symmetrize_base(rigged, base, base_pose, plane, bone_map)
    for r in range(rounds + 1):
        if stopped():
            raise DirectFitCanceled("stopped during the multi-pose base fit")
        train_r, val_r = remap_pose_data(train, rigged, current), remap_pose_data(validation, rigged, current)
        fit = MultiPoseBaseFit(torch, rigged, current, base_pose, learn_attachments=settings.learn_attachments,
                               radii_trust=settings.radii_trust, device=device, fast=settings.fast,
                               fit_shape=settings.fit_shape)
        fit.attach_data(train_r)
        fit.attach_data(val_r)
        fit.refresh_candidates(train_r)
        fit.refresh_candidates(val_r)
        start = fit.validation_stats(val_r, scale)
        last = r == rounds
        steps = settings.steps if last else settings.maintain_every
        first = done[0]
        best = fit.train(train_r, validation=val_r, scale=scale, steps=steps, batch=settings.batch,
                         lr=settings.lr, ridge=0.0, refresh_every=settings.refresh_every,
                         eval_every=settings.eval_every, log=None, should_stop=should_stop,
                         progress=steps_reporter(f"Multi-pose base · round {r + 1}/{rounds + 1}"),
                         stop_window=settings.stop_window if last else 0, stop_tail=settings.stop_tail)
        done[0] = first + int(steps)
        fit.refresh_candidates(val_r)        # the kept parameters, not the last step's
        end = fit.validation_stats(val_r, scale)
        info["rounds"].append(dict(primitives=current.num_ellipsoids, steps=fit.planned_steps,
                                   start=float(start.mean), end=float(end.mean), loss=float(best),
                                   seconds=fit.fit_seconds))
        if log is not None:
            log(f"  round {r}: {current.num_ellipsoids} primitives, validation surface error "
                f"{start.mean:.6f} -> {end.mean:.6f} ({fit.planned_steps} steps, {fit.fit_seconds:.1f} s)")
        baked = fit.baked()
        if not last:
            baked, pairs = symmetrize_base(rigged, baked, base_pose, plane, bone_map)
            baked = maintain_structure(fit, baked, train_r, int(settings.maintain), log=log,
                                       partners=pairs.partners() if pairs is not None else None)
        current, pairs = symmetrize_base(rigged, baked, base_pose, plane, bone_map)
        del fit, train_r, val_r
    if settings.final_bind_refit > 0:
        if stopped():
            raise DirectFitCanceled("stopped during the multi-pose base fit")
        n = int(settings.samples_per_kind)
        sets = [build_pose_data(torch, rigged, current, base_pose, [base_pose] * count, device=device, surface=n,
                                near=n, wide=n, scale=scale, seed=settings.seed + 7 + k, skip_buried=True, log=None,
                                fast=settings.fast, should_stop=should_stop)
                for k, count in enumerate((BIND_ONLY_SETS, 8))]
        if plane is not None and pairs is not None:
            # Twins see mirrored samples, so the refit keeps them symmetric (symmetrized again below).
            from direct_morph_fit import _with_mirrored_samples
            sets = [_with_mirrored_samples(torch, d, pairs) for d in sets]
        fit = MultiPoseBaseFit(torch, rigged, current, base_pose, radii_trust=settings.radii_trust, device=device,
                               fast=settings.fast)
        for d in sets:
            fit.refresh_candidates(d)
        start = fit.validation_stats(sets[1], scale)
        fit.train(sets[0], validation=sets[1], scale=scale, steps=int(settings.final_bind_refit),
                  batch=settings.batch, lr=settings.lr, ridge=0.0, refresh_every=settings.refresh_every,
                  eval_every=settings.eval_every, log=None, should_stop=should_stop,
                  progress=steps_reporter("Multi-pose base · bind-pose refit"),
                  stop_window=settings.stop_window, stop_tail=settings.stop_tail)
        fit.refresh_candidates(sets[1])
        end = fit.validation_stats(sets[1], scale)
        info["bind_refit"] = dict(start=float(start.mean), end=float(end.mean), steps=fit.planned_steps)
        if log is not None:
            log(f"  bind refit: {start.mean:.6f} -> {end.mean:.6f} ({fit.planned_steps} steps)")
        current, pairs = symmetrize_base(rigged, fit.baked(), base_pose, plane, bone_map)
        del fit, sets
    done[0] = total
    report("Multi-pose base done")
    info["pairs"] = 0 if pairs is None else len(pairs)
    info["primitives"] = current.num_ellipsoids
    info["seconds"] = time.perf_counter() - started
    return current, info
