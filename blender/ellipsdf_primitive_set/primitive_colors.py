"""Display colours for primitives: random-looking, equal for mirror pairs (no bpy).

``mirror_partners`` finds left/right pairs geometrically: per sample frame it
estimates the body's symmetry plane (principal axes of the primitive centres,
plus the right→left direction when bone names carry a side), mirrors every
centre through it and matches primitives of the same size whose mirror image
lands on each other.  Bone names restrict the candidates: two primitives
on left bones (or two on right ones) never pair.  A primitive that maps onto
itself (on the midline) stays alone.

``primitive_colors`` gives each pair / single one colour: hues spread around the
wheel in a shuffled order, saturation and brightness jittered, the same for the
same input and seed.
"""
from __future__ import annotations

import colorsys
import re

import numpy as np

_SIDE_PATTERNS = [
    (re.compile(r"left", re.I), "right"),
    (re.compile(r"right", re.I), "left"),
    (re.compile(r"(?<![a-z])l(?![a-z])", re.I), "r"),     # L_thigh, thigh.L, hand_l, mixamorig:L
    (re.compile(r"(?<![a-z])r(?![a-z])", re.I), "l"),
]


def _match_case(text, template):
    if template.isupper():
        return text.upper()
    if template[:1].isupper():
        return text[:1].upper() + text[1:]
    return text


def side_of(name):
    """'L', 'R' or None for a bone name."""
    for pattern, other in _SIDE_PATTERNS:
        if pattern.search(name or ""):
            return "L" if other.lower().startswith("r") else "R"
    return None


def mirror_bone_name(name):
    """The other side's bone name, or None when the name carries no side."""
    for pattern, other in _SIDE_PATTERNS:
        found = pattern.search(name or "")
        if found:
            return name[:found.start()] + _match_case(other, found.group(0)) + name[found.end():]
    return None


def _compatible(bones, count):
    """Allowed pairs by bone side: never two left or two right ones.  Bones may
    differ otherwise: fits attach twins to neighbouring bones now and then (SMPL-X:
    one on Spine2, its twin on RightShoulder; asymmetric skin weights)."""
    if bones is None or not any(bones):
        return np.ones((count, count), bool)
    side = np.array([side_of(str(b or "")) or "" for b in bones], dtype=object)
    same_side = (side[:, None] == side[None]) & (side[:, None] != "")
    return ~same_side | np.eye(count, dtype=bool)


def _reflect(points, normal, offset):
    return points - 2.0 * (points @ normal - offset)[:, None] * normal


def _voted_directions(centers, alike, keep=3, max_pairs=600, seed=0):
    """Most common directions between primitives of the same shape: twins all differ
    along the plane normal, unrelated pairs point anywhere."""
    i, j = np.nonzero(np.triu(alike, 1))
    if len(i) == 0:
        return []
    if len(i) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(i), max_pairs, replace=False)
        i, j = i[pick], j[pick]
    d = centers[i] - centers[j]
    length = np.linalg.norm(d, axis=1)
    d, length = d[length > 1e-9], length[length > 1e-9]
    if len(d) == 0:
        return []
    d /= length[:, None]
    votes = (np.abs(d @ d.T) > np.cos(np.radians(8.0))).sum(1)
    chosen = []
    for k in np.argsort(-votes):
        if all(abs(float(d[k] @ c)) < np.cos(np.radians(20.0)) for c in chosen):
            dots = d @ d[k]
            support = d[np.abs(dots) > np.cos(np.radians(8.0))] * np.sign(dots[np.abs(dots) > np.cos(np.radians(8.0))])[:, None]
            mean = support.sum(0)                      # the supporters' average: exact for exact twins
            chosen.append(mean / np.linalg.norm(mean))
        if len(chosen) == keep:
            break
    return chosen


def _plane(centers, scale, compatible, sides, alike=None):
    """Best symmetry plane (normal, offset) of one frame's centres, or None."""
    if len(centers) < 2:
        return None
    mean = centers.mean(0)
    _u, _s, axes = np.linalg.svd(centers - mean, full_matrices=False)
    candidates = list(axes)
    if alike is not None:
        candidates += _voted_directions(centers, alike & compatible)
    if sides is not None and (sides == "L").any() and (sides == "R").any():
        across = centers[sides == "L"].mean(0) - centers[sides == "R"].mean(0)
        if np.linalg.norm(across) > 1e-9:
            candidates.append(across / np.linalg.norm(across))
    best = None
    for normal in candidates:
        normal = normal / np.linalg.norm(normal)
        offset = float(np.median(centers @ normal))
        for loose in (3.0, 1.5, 0.6):                  # refine from loose to strict matches
            error = _mirror_error(centers, scale, compatible, normal, offset)
            np.fill_diagonal(error, np.inf)
            nearest = np.argmin(error, axis=1)
            pairs = [(i, j) for i, j in enumerate(nearest)
                     if nearest[j] == i and i < j and error[i, j] < loose]
            if len(pairs) < 2:
                break
            a = np.array([centers[i] for i, _ in pairs])
            b = np.array([centers[j] for _, j in pairs])
            delta = a - b
            delta *= np.sign(delta @ normal)[:, None]
            refined = delta.sum(0)
            if np.linalg.norm(refined) < 1e-12:
                break
            normal = refined / np.linalg.norm(refined)
            offset = float(np.mean(((a + b) * 0.5) @ normal))
        error = _mirror_error(centers, scale, compatible, normal, offset)
        np.fill_diagonal(error, np.inf)     # a thin set mirrors onto itself through its flat axis
        score = float(np.median(error.min(axis=1)))
        if best is None or score < best[0]:
            best = (score, normal, offset)
    return best[1], best[2]


def _mirror_error(centers, scale, compatible, normal, offset):
    """error[i, j]: distance of i's mirror image to j, in units of their mean half axis (floored)."""
    image = _reflect(centers, normal, offset)
    distance = np.linalg.norm(image[:, None, :] - centers[None, :, :], axis=-1)
    error = distance / (0.5 * (scale[:, None] + scale[None, :]))
    error[~compatible] = np.inf
    return error


def mirror_partners(centers, radii, bones=None, visible=None, max_frames=12,
                    position_tolerance=0.8, size_tolerance=1.0):
    """Partner index per primitive (−1: none).

    centers: (P, 3) or (F, P, 3); radii: (P, 3) half axes; bones: optional P names;
    visible: optional (F, P) or (P,) booleans.  Mirror-invariant inputs only, so the
    coordinate system (Unity's left-handed one included) does not matter.
    """
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim == 2:
        centers = centers[None]
    frames, count = centers.shape[:2]
    partners = np.full(count, -1, dtype=np.int64)
    if count < 2:
        return partners
    visible = (np.ones((frames, count), bool) if visible is None
               else np.broadcast_to(np.asarray(visible, bool), (frames, count)))
    radii = np.abs(np.asarray(radii, dtype=np.float64))
    shape = np.sort(radii, axis=1)
    finite = centers[np.isfinite(centers).all(-1)]
    extent = float(np.linalg.norm(np.ptp(finite, axis=0))) if len(finite) else 0.0
    scale = np.maximum(shape.mean(1), max(0.01 * extent, 1e-9))   # tiny primitives: 1 % of the set
    size = (np.linalg.norm(shape[:, None] - shape[None], axis=-1)
            / (0.5 * (np.linalg.norm(shape, axis=1)[:, None] + np.linalg.norm(shape, axis=1)[None])))
    compatible = _compatible(bones, count)
    compatible &= (size < size_tolerance) | np.eye(count, dtype=bool)
    sides = (np.array([side_of(str(b or "")) or "" for b in bones], dtype=object)
             if bones is not None else None)

    order = np.unique(np.linspace(0, frames - 1, min(frames, max_frames)).round().astype(int))
    best = np.full((count, count), np.inf)
    for f in order:
        shown = np.flatnonzero(visible[f])
        if len(shown) < 2:
            continue
        sub = np.ix_(shown, shown)
        plane = _plane(centers[f, shown], scale[shown], compatible[sub],
                       None if sides is None else sides[shown], (size < 0.1)[sub])
        if plane is None:
            continue
        error = _mirror_error(centers[f, shown], scale[shown], compatible[sub], *plane)
        best[sub] = np.minimum(best[sub], error)

    cost = best + 0.5 * np.where(np.eye(count, dtype=bool), 0.0, size)
    taken = np.zeros(count, bool)
    for flat in np.argsort(cost, axis=None):
        i, j = divmod(int(flat), count)
        if not np.isfinite(cost[i, j]) or best[i, j] > position_tolerance:
            break
        if taken[i] or taken[j]:
            continue
        taken[i] = taken[j] = True                     # i == j: on the midline, alone
        if i != j:
            partners[i], partners[j] = j, i
    return partners


def primitive_colors(partners, seed=0):
    """(P, 4) RGBA per primitive; mirror partners share one colour."""
    partners = np.asarray(partners, dtype=np.int64)
    count = len(partners)
    group = np.full(count, -1, dtype=np.int64)
    groups = 0
    for i in range(count):
        if group[i] >= 0:
            continue
        group[i] = groups
        if partners[i] >= 0:
            group[partners[i]] = groups
        groups += 1
    rng = np.random.default_rng(seed)
    slots = rng.permutation(groups)
    start = rng.random()
    colors = np.empty((groups, 4))
    for g in range(groups):
        hue = (start + slots[g] * 0.618034 + rng.uniform(-0.04, 0.04)) % 1.0
        colors[g, :3] = colorsys.hsv_to_rgb(hue, rng.uniform(0.4, 0.75), rng.uniform(0.78, 0.97))
        colors[g, 3] = 1.0
    return colors[group]


def recording_partners(items, frames):
    """Mirror partners for the primitives of a recording.

    items: the header's primitive items; frames: (F, P, 13) Unity records.  Primitives
    the recorder found under a skinned body carry ``rest`` (centre in that body's bind
    pose) and ``figure``: they pair per figure at the bind pose, so any pose works.
    The others pair in the recorded frames (symmetry plane per sample frame).
    """
    frames = np.asarray(frames, dtype=np.float64)
    count = len(items)
    partners = np.full(count, -1, dtype=np.int64)
    if count < 2 or len(frames) == 0:
        return partners
    shown = frames[..., 12] > 0.5
    radii = frames[int(np.argmax(shown.sum(1))), :, 7:10]
    bones = [str(item.get("bone", "")) for item in items]
    groups = {}
    for index, item in enumerate(items):
        rest = item.get("rest")
        key = ("rest", str(item.get("figure", ""))) if rest is not None and len(rest) == 3 else ("frames", "")
        groups.setdefault(key, []).append(index)
    for (kind, _figure), members in groups.items():
        members = np.asarray(members)
        if len(members) < 2:
            continue
        names = [bones[i] for i in members]
        if kind == "rest":
            centers = np.array([items[i]["rest"] for i in members], dtype=np.float64)
            found = mirror_partners(centers, radii[members], names)
        else:
            found = mirror_partners(frames[:, members, 0:3], radii[members], names, shown[:, members])
        paired = found >= 0
        partners[members[paired]] = members[found[paired]]
    return partners
