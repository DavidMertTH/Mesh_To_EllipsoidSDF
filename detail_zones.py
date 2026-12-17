"""Detail zones: high-resolution sub-fits for features thinner than the global grid.

Every optimizer length scale (training-sample band, loss width, densify and
split limits, initial placement) is tied to the global SDF voxel.  A finger
that is thinner than one voxel therefore cannot be fitted well in a
whole-body fit, although the same hand fits well when loaded on its own.

This module automates "loading the thin part on its own":

1. ``exact_vertex_diameters`` measures the local feature diameter at every
   vertex with exact mesh-distance queries (largest ball that fits inside the
   surface at that vertex), independent of any voxel grid.
2. ``detect_detail_zones`` groups vertices thinner than ``threshold_vox``
   global voxels into connected zones (for a humanoid: hands and toes) and
   gives each zone a padded box.
3. ``allocate_detail_zones`` splits the primitive budget between the main
   fit and the zones; ``carve_grid`` / ``carve_values`` remove the zone cores
   from the main fit's target, so only the zone fits cover them.
4. Each zone's cropped mesh is fitted in its own normalized frame (a much
   finer grid), mirror-symmetric zones once and reflected, and
   ``merge_zone_results`` combines everything.

The functions are pure numpy; mesh-distance queries are passed in as a
callable so the module stays independent of the GPU backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

Query = Callable[[np.ndarray], np.ndarray]


@dataclass
class DetailZone:
    """One region refitted at its own resolution (world/normalized-mesh frame)."""

    index: int
    lo: np.ndarray            # crop box (core padded)
    hi: np.ndarray
    core_lo: np.ndarray       # box around the thin vertices
    core_hi: np.ndarray
    vertex_indices: np.ndarray
    area: float
    median_diameter: float
    complexity: float = 0.0   # surface area / median diameter^2 (dimensionless)
    reserve: int = 0          # primitives reserved from the total budget
    limb_seam: bool = True    # the zone continues into limb-thick geometry (wide overlap)
    mirror_of: Optional[int] = None   # source zone this one is reflected from
    mirror_axis: Optional[int] = None
    mirror_plane: float = 0.0
    core_ratio: float = 0.0   # thickest body in the core / median diameter (core_thickness_ratios)

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.lo + self.hi)

    @property
    def size(self) -> np.ndarray:
        return self.hi - self.lo


@dataclass
class ZonePlan:
    """Budget and zones decided before the global fit starts."""

    zones: list
    total_num: int
    total_max: int
    global_num: int
    global_max: int
    dx: float
    settings: dict = field(default_factory=dict)

    @property
    def sources(self) -> list:
        return [z for z in self.zones if z.mirror_of is None]


# ── geometry helpers ─────────────────────────────────────────────────────────

def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, f[:, k], cross)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(length, 1e-20)).astype(np.float32)


def vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    out = np.zeros(len(v))
    for k in range(3):
        np.add.at(out, f[:, k], area / 3.0)
    return out


def exact_vertex_diameters(vertices: np.ndarray, faces: np.ndarray, query: Query,
                           *, steps: int = 96, chunk: int = 8192) -> np.ndarray:
    """Local feature diameter per vertex from exact signed-distance queries.

    The diameter is twice the radius of the largest ball that touches the
    vertex from inside: walking inward along the vertex normal, the ball of
    radius t centred at ``p - t n`` stays inside while ``-sdf(p - t n) >= t``.
    ``query`` returns signed distances (negative inside) for (k, 3) points.
    """
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    if len(v) == 0:
        return np.zeros(0, np.float32)
    n = vertex_normals(v, faces)
    extent = float(np.max(v.max(axis=0) - v.min(axis=0)))
    if extent <= 0.0:
        return np.zeros(len(v), np.float32)
    # Orient each normal outward with the field itself; meshes with flipped
    # or inconsistent winding still give a correct inward walk.
    probe_step = np.float32(1e-4 * extent)
    outward = (np.asarray(query(v + probe_step * n))
               - np.asarray(query(v - probe_step * n)))
    n = n * np.where(outward >= 0.0, 1.0, -1.0)[:, None].astype(np.float32)
    ts = np.geomspace(2e-4 * extent, 0.5 * extent, int(steps)).astype(np.float32)
    out = np.empty(len(v), np.float32)
    for a in range(0, len(v), int(chunk)):
        b = min(len(v), a + int(chunk))
        pts = (v[a:b, None, :] - ts[None, :, None] * n[a:b, None, :]).reshape(-1, 3)
        depth = -np.asarray(query(np.ascontiguousarray(pts))).reshape(b - a, len(ts))
        # On a coarse mesh the vertex normal leans against the faces around
        # it (fingertips, toes: 20-30 deg on SMPL-X), so the depth grows only
        # as t * cos(lean).  Measure that slope at the first step and compare
        # against it; otherwise half of the SMPL-X hand and foot vertices
        # failed at the first step and got the minimum diameter (0.04 % of
        # the height instead of 0.5-1 %, 2026-12-14).
        slope = np.clip(depth[:, :1] / ts[0], 0.5, 1.0)
        inside = depth >= 0.95 * slope * ts[None, :]
        first_fail = np.argmax(~inside, axis=1)
        first_fail[inside.all(axis=1)] = len(ts)
        out[a:b] = 2.0 * ts[np.clip(first_fail - 1, 0, len(ts) - 1)]
    return out


def smooth_vertex_values(values: np.ndarray, faces: np.ndarray,
                         iterations: int = 2) -> np.ndarray:
    """Average each vertex with its one-ring a few times (removes single spikes)."""
    v = np.asarray(values, np.float64).copy()
    f = np.asarray(faces, np.int64)
    for _ in range(int(iterations)):
        acc = np.zeros_like(v)
        count = np.zeros_like(v)
        for k in range(3):
            for j in range(3):
                np.add.at(acc, f[:, k], v[f[:, j]])
                np.add.at(count, f[:, k], 1.0)
        v = acc / np.maximum(count, 1.0)
    return v.astype(np.float32)


def connected_components(n: int, edges: np.ndarray) -> np.ndarray:
    """Component label per vertex (label propagation with pointer jumping)."""
    labels = np.arange(n, dtype=np.int64)
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    if len(edges) == 0:
        return labels
    a, b = edges[:, 0], edges[:, 1]
    while True:
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]                 # pointer jumping speeds up long chains
        if np.array_equal(new, labels):
            return labels
        labels = new


# ── zone detection ───────────────────────────────────────────────────────────

def thin_limit(diameters: np.ndarray, areas: np.ndarray, dx: float, *,
               threshold_vox: float = 1.5, relative: float = 0.24) -> float:
    """Feature diameter below which a vertex belongs to a detail zone.

    ``relative`` times the area-weighted median diameter (the mesh's typical
    thickness), or ``threshold_vox`` global voxels if that is larger.
    """
    limit = float(threshold_vox) * float(dx)
    d = np.asarray(diameters, np.float64)
    a = np.asarray(areas, np.float64)
    if relative and float(relative) > 0.0 and len(d) and float(a.sum()) > 0.0:
        order = np.argsort(d)
        cumulative = np.cumsum(a[order])
        median = float(d[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])
        limit = max(limit, float(relative) * median)
    return limit


def detect_detail_zones(
    vertices: np.ndarray,
    faces: np.ndarray,
    diameters: np.ndarray,
    dx: float,
    *,
    threshold_vox: float = 1.5,
    relative: float = 0.24,
    seed_fraction: float = 2.0 / 3.0,
    box_quantile: float = 0.02,
    pad_fraction: float = 0.10,
    pad_vox: float = 4.0,
    min_area_vox: float = 40.0,
    min_area_fraction: float = 0.003,
    join_vox: float = 2.0,
    smoothing: int = 2,
) -> list:
    """The thinnest regions of the mesh (fingers, toes, ears ...).

    A vertex is thin below ``thin_limit``: ``relative`` times the mesh's
    area-weighted median feature diameter, or ``threshold_vox`` global voxels
    if that is larger.  The relative part keeps the zones on the thinnest
    features whatever the grid resolution (a human: fingers and toes are
    under a quarter of the median thickness); the voxel part also catches
    features the grid cannot resolve.

    Thin vertices are grouped by mesh connectivity; groups closer than
    ``join_vox`` voxels (at least the thin limit) are merged first, so the
    separate fingers of a hand form one zone, then groups smaller than
    ``min_area_fraction`` of the mesh surface (``min_area_vox`` voxel faces
    when ``relative`` is 0) are dropped: stray creases, nostrils.  Each
    zone's core box spans its clearly thin vertices (below ``seed_fraction``
    of the limit), trimmed by ``box_quantile`` so a few thin outliers on a
    neighbouring limb cannot stretch it.

    The crop box adds ``pad_fraction`` of the core diagonal, but at least
    ``pad_vox`` global voxels.  The pad is the overlap with the main fit: the
    main fit tapers over about 2.5 voxels before the carved core, and the
    zone fit ends a little before its crop face, so a pad of 2 voxels left a
    waist at the seam (wrist); 4 voxels close it.  ``narrow_thick_seams``
    shrinks the pad again where the zone sits on a thick body.
    """
    v = np.asarray(vertices, np.float32)
    f = np.asarray(faces, np.int64)
    dx = float(dx)
    if len(v) == 0 or len(f) == 0 or dx <= 0.0:
        return []
    d = (smooth_vertex_values(diameters, f, smoothing)
         if smoothing else np.asarray(diameters, np.float32))
    varea = vertex_areas(v, f)
    limit = thin_limit(d, varea, dx, threshold_vox=threshold_vox, relative=relative)
    thin = d < limit
    if not np.any(thin):
        return []
    thin_faces = thin[f].all(axis=1)
    tf = f[thin_faces]
    edges = np.concatenate([tf[:, [0, 1]], tf[:, [1, 2]], tf[:, [2, 0]]])
    labels = connected_components(len(v), edges)
    # Smallest zone: a share of the whole surface (a human hand is about 2 %,
    # the toes 0.7 %, creases at the ankle 0.15 %), so the same features
    # qualify at every grid resolution.  Voxel faces only without ``relative``.
    if relative and float(relative) > 0.0:
        min_area = float(min_area_fraction) * float(varea.sum())
    else:
        min_area = float(min_area_vox) * dx * dx
    groups = []
    for label in np.unique(labels[thin]):
        idx = np.flatnonzero((labels == label) & thin)
        area = float(varea[idx].sum())
        if area < 0.02 * min_area:         # specks: never part of a zone
            continue
        groups.append([idx, v[idx].min(axis=0), v[idx].max(axis=0), area])
    join = max(float(join_vox) * dx, limit)
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                gi, gj = groups[i], groups[j]
                gap = np.maximum(0.0, np.maximum(gi[1] - gj[2], gj[1] - gi[2]))
                if float(np.linalg.norm(gap)) <= join:
                    groups[i] = [np.concatenate([gi[0], gj[0]]),
                                 np.minimum(gi[1], gj[1]), np.maximum(gi[2], gj[2]),
                                 gi[3] + gj[3]]
                    groups.pop(j)
                    merged = True
                    break
            if merged:
                break
    groups = [g for g in groups if g[3] >= min_area]
    zones = []
    for idx, _lo, _hi, area in groups:
        core = idx
        seeds = idx[d[idx] < float(seed_fraction) * limit]
        if len(seeds) >= 8:
            core = seeds
        q = float(np.clip(box_quantile, 0.0, 0.49))
        core_lo = np.quantile(v[core], q, axis=0).astype(np.float32)
        core_hi = np.quantile(v[core], 1.0 - q, axis=0).astype(np.float32)
        core_lo, core_hi = cover_free_ends(v, idx, core_lo, core_hi, margin=0.25 * dx)
        pad = max(float(pad_fraction) * float(np.linalg.norm(core_hi - core_lo)),
                  float(pad_vox) * dx)
        median = float(np.median(d[idx]))
        zones.append(DetailZone(
            index=len(zones), lo=core_lo - pad, hi=core_hi + pad,
            core_lo=core_lo, core_hi=core_hi, vertex_indices=idx, area=area,
            median_diameter=median,
            complexity=float(area / max(median, 1e-12) ** 2)))
    return zones


def cover_free_ends(vertices: np.ndarray, zone_indices: np.ndarray, core_lo: np.ndarray,
                    core_hi: np.ndarray, margin: float, max_other: float = 0.1):
    """Grow a quantile core box over the zone's own vertices it cut off at free ends.

    The quantile trim drops the outermost few vertices on every side, which
    cuts the tips off the longest fingers or toes.  Those scraps then belong to
    the main fit, whose coarse grid covers them with a stray primitive.  A face
    is a free end when the mesh beyond it (inside the box's cross-section) is
    the zone's own surface (at most ``max_other`` other vertices): there the
    box reaches ``margin`` past the outermost zone vertex.  Faces where other
    geometry continues (the wrist, the heel) keep the trimmed box.
    """
    v = np.asarray(vertices, np.float32)
    idx = np.asarray(zone_indices, np.int64)
    lo0 = np.asarray(core_lo, np.float32)
    hi0 = np.asarray(core_hi, np.float32)
    lo, hi = lo0.copy(), hi0.copy()
    if len(idx) == 0 or len(v) == 0:
        return lo, hi
    zone = np.zeros(len(v), bool)
    zone[idx] = True
    zv = v[idx]
    margin = float(margin)
    for axis in range(3):
        lateral = [a for a in range(3) if a != axis]
        window = np.all([(v[:, a] >= lo0[a] - margin) & (v[:, a] <= hi0[a] + margin)
                         for a in lateral], axis=0)
        for upper in (False, True):
            beyond = zv[:, axis] > hi0[axis] if upper else zv[:, axis] < lo0[axis]
            if not beyond.any():
                continue
            if upper:
                end = float(zv[beyond, axis].max())
                slab = window & (v[:, axis] > hi0[axis]) & (v[:, axis] <= end + margin)
            else:
                end = float(zv[beyond, axis].min())
                slab = window & (v[:, axis] < lo0[axis]) & (v[:, axis] >= end - margin)
            total = int(slab.sum())
            if total == 0 or int((slab & ~zone).sum()) > float(max_other) * total:
                continue
            if upper:
                hi[axis] = np.float32(end + margin)
            else:
                lo[axis] = np.float32(end - margin)
    return lo, hi


def narrow_thick_seams(zones: Sequence[DetailZone], query: Query, dx: float, *,
                       narrow_pad_vox: float = 2.0, limb_max_vox: float = 6.0,
                       pad_fraction: float = 0.10, resolution: int = 24) -> None:
    """Keep the wide overlap only where a zone continues into limb-thick geometry.

    The pad region (crop box minus core) is probed on a ``resolution``^3
    lattice; twice the deepest interior distance found there is the thickest
    neighbouring feature.  A forearm or a forefoot is about 3 voxels thick.  Up
    to ``limb_max_vox`` the zone keeps its pad (``limb_seam``); a thicker
    neighbour (an ear on a head, a rod on a ball) would make the zone's small
    budget fill a large block of that body, so the crop shrinks back to
    ``narrow_pad_vox`` voxels and ``limb_seam`` becomes False.
    """
    dx = float(dx)
    for zone in zones:
        axes = [np.linspace(zone.lo[k], zone.hi[k], int(resolution), dtype=np.float32)
                for k in range(3)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        pts = pts[~np.all((pts >= zone.core_lo) & (pts <= zone.core_hi), axis=1)]
        if len(pts) == 0:
            continue
        depth = float(max(0.0, -float(np.min(np.asarray(query(np.ascontiguousarray(pts)))))))
        if 2.0 * depth <= float(limb_max_vox) * dx:
            continue
        zone.limb_seam = False
        pad = max(float(pad_fraction) * float(np.linalg.norm(zone.core_hi - zone.core_lo)),
                  float(narrow_pad_vox) * dx)
        if pad < float(np.max(zone.core_lo - zone.lo)):
            zone.lo = (zone.core_lo - pad).astype(np.float32)
            zone.hi = (zone.core_hi + pad).astype(np.float32)


def pair_mirrored_zones(zones: Sequence[DetailZone], vertices: np.ndarray,
                        faces: np.ndarray, query: Query, axis: int, plane: float,
                        dx: float, *, tolerance_vox: float = 0.5) -> None:
    """Mark zones that are mirror images of an earlier zone across ``plane``.

    A pair needs matching reflected boxes and mirror-symmetric geometry: the
    reflected crop of the source must lie on the mesh surface (mean |sdf|
    below ``tolerance_vox`` voxels).
    """
    v = np.asarray(vertices, np.float32)
    used = set()
    for zone in zones:
        if zone.index in used:
            continue
        reflected_center = zone.center.copy()
        reflected_center[axis] = 2.0 * plane - reflected_center[axis]
        best, best_distance = None, np.inf
        for other in zones:
            if other.index == zone.index or other.index in used:
                continue
            distance = float(np.linalg.norm(other.center - reflected_center))
            if distance < best_distance:
                best, best_distance = other, distance
        if best is None or best_distance > 3.0 * dx:
            continue
        if np.any(np.abs(best.size - zone.size) > 3.0 * dx):
            continue
        sample = v[zone.vertex_indices]
        if len(sample) > 4000:
            sample = sample[np.linspace(0, len(sample) - 1, 4000).astype(np.int64)]
        mirrored = sample.copy()
        mirrored[:, axis] = 2.0 * plane - mirrored[:, axis]
        error = float(np.mean(np.abs(np.asarray(query(np.ascontiguousarray(mirrored))))))
        if error > float(tolerance_vox) * dx:
            continue
        best.mirror_of = zone.index
        best.mirror_axis = int(axis)
        best.mirror_plane = float(plane)
        used.update((zone.index, best.index))


def core_thickness_ratios(zones: Sequence[DetailZone], query: Query, *,
                          resolution: int = 24) -> None:
    """Set ``zone.core_ratio``: thickest body inside the core box / zone feature diameter.

    Twice the deepest interior distance on a ``resolution``^3 lattice over the
    core box, divided by the zone's median feature diameter.  A hand, a foot
    or toes stay near 2 (the palm or the forefoot is about as thick as the
    fingers or toes).  A box over a face reaches through the skull (SMPL-X:
    5.6 for the face alone, 14.7 with the ears merged in): the seam to the main
    fit then runs across the whole head instead of a thin limb, and the zone
    fit was no better than the main fit there while it took the body's
    primitives (2026-12-14).
    """
    for zone in zones:
        axes = [np.linspace(zone.core_lo[k], zone.core_hi[k], int(resolution), dtype=np.float32)
                for k in range(3)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        pts = np.ascontiguousarray(np.stack([X, Y, Z], axis=-1).reshape(-1, 3))
        depth = max(0.0, -float(np.min(np.asarray(query(pts)))))
        zone.core_ratio = 2.0 * depth / max(float(zone.median_diameter), 1e-12)


def thick_core_points(zones: Sequence[DetailZone], max_ratio: float) -> list:
    """Zone keys (core centres) of the zones whose core cuts through a thicker body.

    ``max_ratio`` <= 0 keeps every zone.  For ``drop_zones``, which drops a
    mirror pair as a whole.
    """
    if not max_ratio or float(max_ratio) <= 0.0:
        return []
    return [0.5 * (np.asarray(z.core_lo, np.float32) + np.asarray(z.core_hi, np.float32))
            for z in zones if float(z.core_ratio) > float(max_ratio)]


def zone_groups(zones: Sequence[DetailZone]) -> list:
    """Zones grouped as fitted: a source zone first, then the zones mirrored from it."""
    by_index = {z.index: z for z in zones}
    groups: dict = {}
    for zone in zones:
        root = zone.mirror_of if zone.mirror_of in by_index else zone.index
        groups.setdefault(root, []).append(zone)
    return [sorted(g, key=lambda z: z.mirror_of is not None) for g in groups.values()]


def zone_matches(zone: DetailZone, points) -> bool:
    """Whether one of ``points`` (zone keys: core-box centres) lies in the zone's core box."""
    for p in points if points is not None else ():
        p = np.asarray(p, np.float32).reshape(3)
        if np.all(p >= zone.core_lo) and np.all(p <= zone.core_hi):
            return True
    return False


def drop_zones(zones: Sequence[DetailZone], points) -> list:
    """The zones without those switched off by the user, re-indexed.

    ``points`` are the core-box centres of the switched-off zones (they stay
    valid when the zones are detected again with other settings).  A mirror
    pair is fitted once, so it is kept or dropped as a whole.
    """
    if points is None or len(points) == 0:
        return list(zones)
    drop = set()
    for group in zone_groups(zones):
        if any(zone_matches(z, points) for z in group):
            drop.update(z.index for z in group)
    keep = [z for z in zones if z.index not in drop]
    remap = {z.index: i for i, z in enumerate(keep)}
    for zone in keep:
        if zone.mirror_of is not None:
            zone.mirror_of = remap.get(zone.mirror_of)
            if zone.mirror_of is None:
                zone.mirror_axis = None
    for zone in keep:
        zone.index = remap[zone.index]
    return keep


def find_mirror_pairs(zones: Sequence[DetailZone], vertices: np.ndarray, faces: np.ndarray,
                      query: Query, dx: float) -> Optional[tuple[int, float]]:
    """Pair zones across the first axis-aligned plane through the mesh centre
    that maps them onto each other geometrically; returns (axis, plane)."""
    v = np.asarray(vertices, np.float32)
    middle = 0.5 * (v.min(axis=0) + v.max(axis=0))
    for axis in range(3):
        pair_mirrored_zones(zones, vertices, faces, query, axis, float(middle[axis]), dx)
        if any(z.mirror_of is not None for z in zones):
            return axis, float(middle[axis])
    return None


def allocate_detail_zones(zones: list, vertices: np.ndarray, faces: np.ndarray,
                          diameters: np.ndarray, dx: float, total_num: int, total_max: int, *,
                          weight: float = 1.0, power: float = 1.25, min_zone: int = 8,
                          max_share: float = 0.6, min_global: int = 10,
                          growth: float = 0.1, min_useful: int = 0,
                          settings: Optional[dict] = None) -> ZonePlan:
    """Split the primitive budget between the main fit and the zones up front.

    Every region gets primitives in proportion to ``area / diameter**power``:
    surface area times a density that rises as features get thinner.  The main
    fit is weighted by the area and median diameter of everything outside the
    zone cores; ``weight`` scales all zones.

    ``total_max`` is a hard ceiling: main fit plus every zone (mirror copies
    included) never exceeds it.  Zones get at least ``min_zone`` primitives
    each and together at most ``max_share`` of the budget, and the main fit
    keeps at least ``min_global``.  A mirror partner receives copies of its
    source's primitives, so both share one count.  When the budget cannot give
    every zone ``min_zone`` primitives, the least important zones (mirror pairs
    together) are dropped: ``ZonePlan.zones`` lists only the kept zones, a
    dropped zone keeps ``reserve == 0`` and stays with the main fit.

    ``min_useful`` > 0 also drops every zone whose proportional share is
    below that many primitives (shares recomputed after each drop): it would
    fit its region worse than the main fit.
    """
    total_max = max(1, int(total_max))
    total_num = max(1, min(int(total_num), total_max))
    min_zone = max(1, int(min_zone))
    min_global = max(1, min(int(min_global), total_max))
    v = np.asarray(vertices, np.float32)
    d = np.asarray(diameters, np.float32)
    areas = vertex_areas(v, faces)
    in_core = np.zeros(len(v), bool)
    for zone in zones:
        in_core |= np.all((v >= zone.core_lo) & (v <= zone.core_hi), axis=1)
    body_area = float(areas[~in_core].sum())
    body_diameter = float(np.median(d[~in_core])) if np.any(~in_core) else 1.0
    p = float(power)
    body_weight = body_area / max(body_diameter, 1e-12) ** p
    zone_weights = {z.index: float(weight) * z.area / max(z.median_diameter, 1e-12) ** p
                    for z in zones}
    total_weight = body_weight + float(sum(zone_weights.values()))

    # Mirror groups: a source zone plus the zones reflected from it.
    by_index = {z.index: z for z in zones}
    groups: dict[int, list] = {}
    for zone in zones:
        root = zone.mirror_of if zone.mirror_of in by_index else zone.index
        groups.setdefault(root, []).append(zone)
    group_list = list(groups.values())
    # A zone whose share would stay below ``min_useful`` primitives fits its
    # region worse than the main fit does and still takes the body's budget
    # (4 figures, 2026-11-28: hands with 9-13 primitives 2-6x the error of no
    # zone, with 16-32 primitives 2-4x better).  Such zones stay with the main
    # fit, weakest first; their area then counts at the body's density.
    weak: set = set()
    if int(min_useful) > 0:
        while True:
            live = [gi for gi in range(len(group_list)) if gi not in weak]
            body_like = body_weight + sum(z.area / max(body_diameter, 1e-12) ** p
                                          for gi in weak for z in group_list[gi])
            live_weight = body_like + sum(zone_weights[z.index] for gi in live for z in group_list[gi])
            share = {gi: total_max * np.mean([zone_weights[z.index] for z in group_list[gi]])
                     / max(live_weight, 1e-12) for gi in live}
            below = [gi for gi in live if share[gi] < int(min_useful)]
            if not below:
                break
            weak.add(min(below, key=lambda gi: share[gi]))
        if weak:
            total_weight = live_weight
    desired = np.array([0.0 if gi in weak else total_max * np.mean([zone_weights[z.index] for z in g])
                        / max(total_weight, 1e-12) for gi, g in enumerate(group_list)], float)
    sizes = np.array([len(g) for g in group_list], int)

    for zone in zones:
        zone.reserve = 0
    cap = int(np.floor(min(float(max_share) * total_max, total_max - min_global)))
    # Keep the most important groups whose minimum still fits under the cap.
    kept, used = [], 0
    for gi in np.argsort(-desired, kind="stable"):
        if int(gi) in weak:
            continue
        cost = min_zone * int(sizes[gi])
        if used + cost <= cap:
            kept.append(int(gi))
            used += cost
    kept.sort()
    if kept:
        want, size = desired[kept], sizes[kept]

        def total(scale: float) -> float:
            return float(np.sum(size * np.maximum(float(min_zone), scale * want)))

        scale = 1.0
        if total(1.0) > cap:          # shrink the shares above the floor to fit
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if total(mid) <= cap else (lo, mid)
            scale = lo
        exact = np.maximum(float(min_zone), scale * want)
        budgets = np.maximum(min_zone, np.floor(exact + 0.5).astype(int))
        # Rounding up must not break the ceiling: take back from the groups
        # rounded up the most (never below the floor).
        while int(np.sum(size * budgets)) > cap:
            excess = np.where(budgets > min_zone, budgets - exact, -np.inf)
            budgets[int(np.argmax(excess))] -= 1
        for gi, budget in zip(kept, budgets):
            for zone in group_list[gi]:
                zone.reserve = int(budget)
    dropped = [z.index for z in zones if z.reserve <= 0]
    if dropped:
        reason = (f"share below {int(min_useful)} primitives" if weak
                  else f"need {min_zone} primitives each")
        print(f"[DetailZones] zone(s) {dropped} left to the main fit ({reason}, budget {total_max})")
    zones = [z for z in zones if z.reserve > 0]
    global_max = total_max - int(sum(z.reserve for z in zones))
    # The main fit keeps the user's initial count: its final population grows
    # only moderately beyond the start, and the carved mesh is almost all of
    # the original, so a proportionally smaller start would starve the body.
    # ``growth`` keeps room below the maximum so SuperFit can still add
    # primitives where the main fit needs them.
    room = int(np.ceil(float(growth) * global_max))
    global_num = max(1, min(total_num, global_max - room))
    return ZonePlan(zones=list(zones), total_num=total_num, total_max=total_max,
                    global_num=global_num, global_max=global_max, dx=float(dx),
                    settings=dict(settings or {}))


def box_sdf(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance to an axis-aligned box (negative inside)."""
    p = np.asarray(points, np.float32)
    center = 0.5 * (np.asarray(lo, np.float32) + np.asarray(hi, np.float32))
    half = 0.5 * (np.asarray(hi, np.float32) - np.asarray(lo, np.float32))
    q = np.abs(p - center) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return (outside + inside).astype(np.float32)


def carve_values(points: np.ndarray, values: np.ndarray, zones: Sequence[DetailZone]):
    """Signed distances of the mesh with every zone core removed.

    ``max(sdf, -box_sdf)`` is the CSG difference "mesh minus box": the main fit
    sees each zone core as empty space, so it spends no primitives there and
    keeps its primitives out of it.  Returns (values, changed_mask).
    """
    out = np.asarray(values, np.float32).copy()
    changed = np.zeros(len(out), bool)
    for zone in zones:
        carved = -box_sdf(points, zone.core_lo, zone.core_hi)
        mask = carved > out
        out[mask] = carved[mask]
        changed |= mask
    return out, changed


def _face_depths(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(n, 6) distance to each core face (-x, -y, -z, +x, +y, +z), positive inside."""
    p = np.asarray(points, np.float32).reshape(-1, 3)
    return np.concatenate([p - np.asarray(lo, np.float32), np.asarray(hi, np.float32) - p], axis=1)


def joint_face_limits(zone: DetailZone, joints: Optional[np.ndarray], band: float) -> np.ndarray:
    """How deep the free seam band may reach behind each core face (6 values).

    A mobile joint on or just behind a face (a wrist at the hand core) must not
    have free space past it: a forearm primitive would grow across the joint at
    no cost there, and in every pose it then sticks into the bent hand.  The
    band behind that face stops at the joint; faces without a joint keep it.
    """
    limits = np.full(6, float(band), np.float32)
    if joints is None or band <= 0.0:
        return limits
    j = np.asarray(joints, np.float32).reshape(-1, 3)
    if len(j) == 0:
        return limits
    depths = _face_depths(j, zone.core_lo, zone.core_hi)
    for d in depths:
        face = int(np.argmin(d))
        others = np.delete(d, face)
        # nearest to this face, within the band of it, and not beside the box
        if -band < d[face] < band and np.all(others >= 0.0):
            limits[face] = min(limits[face], max(float(d[face]), 0.0))
    return limits


def seam_band_mask(points: np.ndarray, values: np.ndarray, zones: Sequence[DetailZone],
                   band: float, vertices: Optional[np.ndarray] = None,
                   joints: Optional[np.ndarray] = None) -> np.ndarray:
    """Samples inside a zone core that lie next to main-fit surface (the seam).

    Where the main fit's geometry (a forearm, a heel) continues into a zone
    core, the main fit should neither be pushed out of nor pulled into the
    core: its primitives then end naturally a little inside the zone and
    overlap the zone's primitives instead of leaving a gap at the seam.
    With ``vertices`` the band follows the mesh vertices that belong to no
    zone (the actual seam); without them every core face gets the band.
    ``joints`` (mobile rig joints, fit frame) cut the band off behind a joint
    that sits at a core face (:func:`joint_face_limits`).
    Only points inside the mesh are freed: sticking out of the skin stays
    penalized everywhere.
    """
    p = np.asarray(points, np.float32)
    v = np.asarray(values, np.float32)
    mask = np.zeros(len(p), bool)
    band = float(band)
    if band <= 0.0 or len(p) == 0:
        return mask
    inside_mesh = v <= 0.0
    main_vertices = None
    if vertices is not None:
        verts = np.asarray(vertices, np.float32)
        in_zone = np.zeros(len(verts), bool)
        for zone in zones:
            in_zone[np.asarray(zone.vertex_indices, np.int64)] = True
        main_vertices = verts[~in_zone]
    for zone in zones:
        depth = -box_sdf(p, zone.core_lo, zone.core_hi)      # > 0 inside the core
        candidates = np.flatnonzero((depth > 0.0) & inside_mesh)
        limits = joint_face_limits(zone, joints, band)
        if len(candidates) and np.any(limits < band):
            # behind a jointed face only as deep as the joint
            faces = _face_depths(p[candidates], zone.core_lo, zone.core_hi)
            nearest_face = np.argmin(faces, axis=1)
            candidates = candidates[depth[candidates] < limits[nearest_face]]
        if len(candidates) == 0:
            continue
        if main_vertices is None:
            mask[candidates[depth[candidates] < band]] = True
            continue
        nearby = main_vertices[np.all((main_vertices >= zone.core_lo - band)
                                      & (main_vertices <= zone.core_hi + band), axis=1)]
        if len(nearby) == 0:
            continue
        for start in range(0, len(candidates), 4096):
            chunk = candidates[start:start + 4096]
            diff = p[chunk, None, :] - nearby[None, :, :]
            nearest = np.sqrt(np.min(np.einsum("ijk,ijk->ij", diff, diff), axis=1))
            mask[chunk[nearest < band]] = True
    return mask


def carve_grid(grid: np.ndarray, origin: np.ndarray, dx: float,
               zones: Sequence[DetailZone]) -> np.ndarray:
    """``carve_values`` for a dense (nz, ny, nx) grid with voxel centres at
    ``origin + (index + 0.5) * dx``; only the slabs touching a core are visited."""
    out = np.array(grid, dtype=np.float32, copy=True)
    nz, ny, nx = out.shape
    origin = np.asarray(origin, np.float32)
    xs = origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * dx
    ys = origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * dx
    zs = origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * dx
    # max(sdf, -box_sdf) changes a voxel inside the core box, or an interior
    # voxel that is closer to the box than to the mesh surface.  The latter
    # lie within the deepest interior distance of the box.
    reach = max(0.0, -float(np.min(out))) if out.size else 0.0
    for zone in zones:
        lo = zone.core_lo - reach
        hi = zone.core_hi + reach
        ix = np.flatnonzero((xs >= lo[0]) & (xs <= hi[0]))
        iy = np.flatnonzero((ys >= lo[1]) & (ys <= hi[1]))
        iz = np.flatnonzero((zs >= lo[2]) & (zs <= hi[2]))
        if not (len(ix) and len(iy) and len(iz)):
            continue
        Z, Y, X = np.meshgrid(zs[iz], ys[iy], xs[ix], indexing="ij")
        pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        block = out[iz[0]:iz[-1] + 1, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1].reshape(-1)
        carved = -box_sdf(pts, zone.core_lo, zone.core_hi)
        out[iz[0]:iz[-1] + 1, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] = np.maximum(
            block, carved).reshape(len(iz), len(iy), len(ix))
    return out


def inside_any_core(centers: np.ndarray, zones: Sequence[DetailZone],
                    shrink: float = 0.0) -> np.ndarray:
    """Primitives whose centre lies inside a zone core (shrunk by ``shrink``)."""
    c = np.asarray(centers, np.float32).reshape(-1, 3)
    mask = np.zeros(len(c), bool)
    for zone in zones:
        mask |= np.all((c >= zone.core_lo + shrink) & (c <= zone.core_hi - shrink), axis=1)
    return mask


# ── zone fitting helpers ─────────────────────────────────────────────────────

def face_indices_in_box(vertices: np.ndarray, faces: np.ndarray,
                        lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Indices of the faces whose three vertices lie inside the box."""
    v = np.asarray(vertices, np.float32)
    f = np.asarray(faces, np.int64)
    inside = np.all((v >= lo) & (v <= hi), axis=1)
    return np.flatnonzero(inside[f].all(axis=1))


def submesh(vertices: np.ndarray, faces: np.ndarray,
            face_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The given faces, re-indexed (unreferenced vertices dropped)."""
    v = np.asarray(vertices, np.float32)
    kept = np.asarray(faces, np.int64)[np.asarray(face_indices, np.int64)]
    used = np.unique(kept)
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return v[used].copy(), remap[kept].astype(np.int32)


def zone_submesh(vertices: np.ndarray, faces: np.ndarray,
                 zone: DetailZone) -> tuple[np.ndarray, np.ndarray]:
    """Faces fully inside the zone box, re-indexed (unreferenced vertices dropped)."""
    return submesh(vertices, faces, face_indices_in_box(vertices, faces, zone.lo, zone.hi))


CLOSED_SOURCE_MARGIN_VOX = 2.0


def closed_source_faces(vertices: np.ndarray, faces: np.ndarray, zone: DetailZone,
                        dx: float) -> np.ndarray:
    """Faces the closed zone target is built from: the crop box plus a margin.

    The mesh around the zone, open only ``CLOSED_SOURCE_MARGIN_VOX`` voxels
    beyond the crop face, gives correct distances inside the crop (unlike the
    open crop itself).  Unlike the whole mesh it leaves out other body parts
    that reach into the crop box (a hand next to the thigh).
    """
    m = CLOSED_SOURCE_MARGIN_VOX * float(dx)
    return face_indices_in_box(vertices, faces, zone.lo - m, zone.hi + m)


FAR_SENTINEL = 1.0e5        # grid values at or above this mean "far, not computed"


def close_zone_target(grid: np.ndarray, origin, dx: float, samples, query: Query,
                      crop_lo: np.ndarray, crop_hi: np.ndarray, *,
                      chunk: int = 2_000_000):
    """Zone target = full mesh clipped by the crop box: ``max(sdf_full, box_sdf(crop))``.

    The cropped submesh is open where the crop cuts a limb.  Its SDF is wrong
    near that opening (winding number about 0.5, distances to the rim), so the
    zone fit ended about half a voxel before the crop face with a lumpy stub.
    The closed target has a clean flat cap instead.  ``query`` gives signed
    distances of the mesh around the zone (``closed_source_faces``) in the
    zone frame; ``grid`` (nz, ny, nx) has
    voxel centres at ``origin + (index + 0.5) * dx``.  ``samples`` (an
    ``SdfSampleSet`` or None) gets new values; samples on the cap lose their
    mesh normal.  Far voxels the crop grid left uncomputed stay as they were.
    Returns (grid, samples) as new objects.
    """
    import dataclasses
    old = np.asarray(grid, np.float32)
    nz, ny, nx = old.shape
    origin = np.asarray(origin, np.float32)
    lo = np.asarray(crop_lo, np.float32)
    hi = np.asarray(crop_hi, np.float32)
    xs = origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * np.float32(dx)
    ys = origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * np.float32(dx)
    zs = origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * np.float32(dx)
    out = np.empty_like(old)
    slab = max(1, int(chunk) // max(1, nx * ny))
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        Z, Y, X = np.meshgrid(zs[z0:z1], ys, xs, indexing="ij")
        pts = np.ascontiguousarray(np.stack([X, Y, Z], axis=-1).reshape(-1, 3))
        closed = np.maximum(np.asarray(query(pts), np.float32), box_sdf(pts, lo, hi))
        block = old[z0:z1].reshape(-1)
        far = (block >= FAR_SENTINEL) & (closed > 0.0)
        out[z0:z1] = np.where(far, block, closed).reshape(z1 - z0, ny, nx)
    if samples is None:
        return out, None
    points = np.asarray(samples.points, np.float32)
    full = np.asarray(query(np.ascontiguousarray(points)), np.float32)
    cap = box_sdf(points, lo, hi)
    values = np.maximum(full, cap).astype(np.float32)
    normals = None
    if samples.normals is not None:
        normals = np.array(samples.normals, dtype=np.float32, copy=True)
        normals[cap > full] = 0.0          # cap points have no mesh normal
    closed_samples = dataclasses.replace(
        samples, values=values, normals=normals,
        source=f"{getattr(samples, 'source', 'samples')}+closed")
    return out, closed_samples


def normalization(vertices: np.ndarray, target_scale: float = 1.0) -> tuple[np.ndarray, float]:
    """(center, scale) of ``mesh_io.normalize_mesh_capture``: p_norm = (p - center) * scale."""
    v = np.asarray(vertices, np.float64)
    center = 0.5 * (v.min(axis=0) + v.max(axis=0))
    extent = float(np.max(v.max(axis=0) - v.min(axis=0)))
    scale = (2.0 * float(target_scale) / extent) if extent > 0.0 else 1.0
    return center.astype(np.float32), float(scale)


def zone_grid_resolution(zone_vertices: np.ndarray, median_diameter: float, *,
                         voxels_per_feature: float = 8.0, n_min: int = 128,
                         n_max: int = 320, margin: float = 0.1) -> int:
    """Grid n so the zone's median feature spans ``voxels_per_feature`` voxels."""
    v = np.asarray(zone_vertices, np.float64)
    if len(v) == 0 or median_diameter <= 0.0:
        return int(n_min)
    extent = float(np.max(v.max(axis=0) - v.min(axis=0))) * (1.0 + float(margin))
    n = extent / (float(median_diameter) / float(voxels_per_feature))
    n = int(np.ceil(n / 16.0) * 16)
    return int(np.clip(n, int(n_min), max(int(n_min), int(n_max))))


def _shape_array(shape, n: int) -> Optional[np.ndarray]:
    if shape is None:
        return None
    a = np.asarray(shape, np.float32)
    return a.reshape(n, -1) if a.size else a.reshape(n, 0)


def from_normalized(params, center: np.ndarray, scale: float):
    """Map (centers, radii, rotations, shape) from a normalized zone frame back.

    Shape columns 2-3 (bend curvature of bent superquadrics, 1/length) scale
    with the inverse length factor; exponents are dimensionless.
    """
    c, r, q, shape = params
    c = np.asarray(c, np.float32) / np.float32(scale) + np.asarray(center, np.float32)
    r = np.asarray(r, np.float32) / np.float32(scale)
    shape = _shape_array(shape, len(c))
    if shape is not None and shape.shape[1] >= 4:
        shape = shape.copy()
        shape[:, 2:4] *= np.float32(scale)
    return c, r, np.asarray(q, np.float32), shape


def mirror_params(params, axis: int, plane: float):
    """Reflect primitives across the plane x[axis] = plane.

    A reflection M = diag(..-1 at axis..) maps a rotation R to M R M, whose
    quaternion keeps the ``axis`` component and negates the two others.  In
    the primitive's local frame the same axis flips, so a bend along that local
    axis (shape columns 2-3) changes sign.
    """
    c, r, q, shape = params
    c = np.asarray(c, np.float32).copy()
    c[:, axis] = 2.0 * np.float32(plane) - c[:, axis]
    q = np.asarray(q, np.float32).copy()
    for k in range(3):
        if k != axis:
            q[:, k] = -q[:, k]
    shape = _shape_array(shape, len(c))
    if shape is not None and shape.shape[1] >= 4 and axis in (0, 1):
        shape = shape.copy()
        shape[:, 2 + axis] = -shape[:, 2 + axis]
    return c, np.asarray(r, np.float32).copy(), q, shape


def merge_zone_results(global_params, keep: np.ndarray, zone_params: Sequence):
    """Global primitives outside every zone core, then each zone's primitives."""
    c, r, q, shape = global_params
    n = len(c)
    shape = _shape_array(shape, n)
    parts = [(np.asarray(c, np.float32)[keep], np.asarray(r, np.float32)[keep],
              np.asarray(q, np.float32)[keep], None if shape is None else shape[keep])]
    parts.extend(zone_params)
    centers = np.concatenate([p[0] for p in parts]).astype(np.float32)
    radii = np.concatenate([p[1] for p in parts]).astype(np.float32)
    rotations = np.concatenate([p[2] for p in parts]).astype(np.float32)
    shapes = [p[3] for p in parts]
    if all(s is None for s in shapes):
        merged_shape = None
    else:
        width = max(s.shape[1] for s in shapes if s is not None)
        filled = []
        for p, s in zip(parts, shapes):
            block = np.zeros((len(p[0]), width), np.float32)
            if width >= 2:
                block[:, :2] = 1.0       # neutral exponents for shape-less parts
            if s is not None and s.size:
                block[:, :s.shape[1]] = s
            filled.append(block)
        merged_shape = np.concatenate(filled).astype(np.float32)
    return centers, radii, rotations, merged_shape


# ── process protocol (used by detail_zone_worker / detail_zone_stage) ────────

MESSAGE_PREFIX = "@@DZ "


def pack_params(centers, radii, rotations, shape) -> dict:
    """Compact, lossless float32 encoding of one primitive population."""
    import base64
    c = np.asarray(centers, np.float32).reshape(-1, 3)
    n = len(c)
    s = _shape_array(shape, n)
    k = 0 if s is None else int(s.shape[1])
    blocks = [c, np.asarray(radii, np.float32).reshape(n, 3),
              np.asarray(rotations, np.float32).reshape(n, 4)]
    if k:
        blocks.append(s)
    data = np.concatenate(blocks, axis=1).astype(np.float32) if n else np.zeros((0, 10 + k), np.float32)
    return {"n": n, "k": k, "data": base64.b64encode(np.ascontiguousarray(data).tobytes()).decode("ascii")}


def unpack_params(message: dict):
    import base64
    n, k = int(message["n"]), int(message["k"])
    flat = np.frombuffer(base64.b64decode(message["data"]), dtype=np.float32)
    data = flat.reshape(n, 10 + k) if n else np.zeros((0, 10 + k), np.float32)
    shape = data[:, 10:10 + k].copy() if k else None
    return data[:, 0:3].copy(), data[:, 3:6].copy(), data[:, 6:10].copy(), shape


# ── zone quality check ───────────────────────────────────────────────────────

def _quat_matrices(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64).reshape(-1, 4)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def union_inside(points: np.ndarray, params, *, capsule: bool = False,
                 chunk: int = 4096) -> np.ndarray:
    """Whether each point lies inside the primitive union.

    Superquadrics use the implicit ((|x|^(2/e2) + |y|^(2/e2))^(e2/e1) + |z|^(2/e1)) < 1
    after undoing the bend (x -= kx z^2 / 2, y -= ky z^2 / 2); ellipsoids are
    exponents 1.  Capsules: radius r0 around a z segment of half-length r2.
    """
    c, r, q, shape = params
    p = np.asarray(points, np.float64)
    c = np.asarray(c, np.float64)
    r = np.maximum(np.abs(np.asarray(r, np.float64)), 1e-9)
    rot = _quat_matrices(q)
    n = len(c)
    s = _shape_array(shape, n)
    e = np.ones((n, 2)) if s is None or s.shape[1] < 2 else np.asarray(s[:, :2], np.float64)
    e = np.clip(e, 0.05, 4.0)
    k = np.zeros((n, 2)) if s is None or s.shape[1] < 4 else np.asarray(s[:, 2:4], np.float64)
    inside = np.zeros(len(p), bool)
    for start in range(0, len(p), int(chunk)):
        block = p[start:start + int(chunk)]
        local = np.einsum("nji,pnj->pni", rot, block[:, None, :] - c[None, :, :])
        if capsule:
            z = np.clip(local[..., 2], -r[:, 2], r[:, 2])
            d2 = local[..., 0] ** 2 + local[..., 1] ** 2 + (local[..., 2] - z) ** 2
            inside[start:start + len(block)] = np.any(d2 < r[:, 0] ** 2, axis=1)
            continue
        z = local[..., 2]
        x = local[..., 0] - 0.5 * k[:, 0] * z * z
        y = local[..., 1] - 0.5 * k[:, 1] * z * z
        with np.errstate(divide="ignore"):
            lx = (2.0 / e[:, 1]) * np.log(np.maximum(np.abs(x / r[:, 0]), 1e-300))
            ly = (2.0 / e[:, 1]) * np.log(np.maximum(np.abs(y / r[:, 1]), 1e-300))
            lz = (2.0 / e[:, 0]) * np.log(np.maximum(np.abs(z / r[:, 2]), 1e-300))
        lf = np.logaddexp((e[:, 1] / e[:, 0]) * np.logaddexp(lx, ly), lz)
        inside[start:start + len(block)] = np.any(lf < 0.0, axis=1)
    return inside


def surface_samples(vertices: np.ndarray, faces: np.ndarray, count: int, seed: int = 0):
    """Area-uniform surface points and their (unoriented) face normals."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    valid = area > 0
    if not np.any(valid):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(valid)[rng.choice(int(valid.sum()), size=int(count),
                                           p=area[valid] / area[valid].sum())]
    r1, r2 = rng.random(int(count)), rng.random(int(count))
    s1 = np.sqrt(r1)
    bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], axis=1)
    pts = np.einsum("pk,pkj->pj", bary, tri[idx])
    normals = cross[idx] / np.maximum(2.0 * area[idx, None], 1e-30)
    return pts.astype(np.float32), normals.astype(np.float32)


def uncovered_fraction(vertices: np.ndarray, faces: np.ndarray, query: Query, params,
                       inset: float, *, capsule: bool = False, count: int = 20000,
                       seed: int = 0) -> float:
    """Share of the surface whose point ``inset`` below the skin lies in no primitive.

    A missing finger or toe shows up as a few percent of the zone surface;
    small rounding at edges stays well below that.
    """
    pts, normals = surface_samples(vertices, faces, count, seed)
    if len(pts) == 0:
        return 0.0
    eps = np.float32(max(1e-4 * float(np.max(np.ptp(pts, axis=0))), 1e-6))
    outward = np.asarray(query(pts + eps * normals)) - np.asarray(query(pts - eps * normals))
    normals = normals * np.where(outward >= 0.0, 1.0, -1.0)[:, None].astype(np.float32)
    probe = pts - np.float32(inset) * normals
    # Only probes that are really inside the mesh can be judged.
    depth = -np.asarray(query(probe))
    valid = depth > 0.25 * float(inset)
    if not np.any(valid):
        return 0.0
    covered = union_inside(probe[valid], params, capsule=capsule)
    return float(1.0 - covered.mean())
