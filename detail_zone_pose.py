"""Detail zones in the morph-pose (pose-corrective) fits.

The base fit fits thin regions (fingers, toes) in detail zones at their own
resolution (see ``detail_zones``).  A pose fit refits every primitive against
the posed mesh on the global grid, where those regions are again thinner than
a voxel.  With a ``ZoneRecord`` from the base fit, every pose fit is split the
same way as the base fit:

* the **main primitives** (``labels == -1``) fit the posed global grid with
  every zone core carved out; the cores follow the pose as oriented boxes;
* the **primitives of each zone** fit that zone alone on its own fine grid.

Each zone moves rigidly with its *anchor bone*, the lowest common ancestor
of the bones that dominate its core vertices (the hand for the fingers, the
foot for the toes).  The zone frame maps the posed mesh back to where the
anchor bone was in the base fit, in the fit space the zone boxes were
defined in, so the crop and core boxes stay axis-aligned there and only the
finger bends differ from the base.  The frame is rigid (no scale): the
optimizer's bone-local parameterization (``center = L local + offset``,
``rotation = prefix * local``) composes with it, and radii stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import numpy as np

import detail_zones as dz
from skeleton import quat_from_matrix, quat_inverse, quat_multiply


@dataclass
class ZoneRecord:
    """Detail zones of a finished base fit, as needed by the pose fits."""

    zones: list                       # DetailZone, fit space
    labels: np.ndarray                # zone index per primitive, -1 = main fit
    dx: float                         # global grid voxel of the base fit
    jobs: dict                        # zone index -> dict(n, scale, crop_faces, source_faces)
    fit_from_rig: np.ndarray          # (4, 4) rig space -> fit space
    vertex_count: int
    margin: float = 0.1               # relative SDF grid margin of the zone fits
    anchors: dict = field(default_factory=dict)   # zone index -> anchor bone
    # zone index -> (6,) depth main primitives may reach behind each core face
    face_allowance: dict = field(default_factory=dict)

    def member_bones(self, skeleton, zone_index: int) -> set:
        """The zone's anchor bone (hand, foot) and every bone below it."""
        anchor = self.anchors.get(int(zone_index))
        if anchor is None or skeleton is None:
            return set()
        parents = [b.parent_index for b in skeleton.bones]
        members = {int(anchor)}
        changed = True
        while changed:
            changed = False
            for i, parent in enumerate(parents):
                if parent in members and i not in members:
                    members.add(i)
                    changed = True
        return members

    def outside_primitives(self, skeleton, assignments, zone_index: Optional[int] = None) -> np.ndarray:
        """Primitives that must stay out of the zone cores (bool per primitive).

        Main-fit primitives always; a zone's own primitives when their bone is
        not the zone's anchor or below it (a forearm stub of the hand zone).
        ``zone_index`` limits the zone primitives to that zone.
        """
        bones = np.asarray(assignments, np.int64).reshape(-1)
        labels = np.asarray(self.labels, np.int64).reshape(-1)
        out = labels < 0
        for zi in self.zone_indices():
            if zone_index is not None and int(zi) != int(zone_index):
                continue
            members = self.member_bones(skeleton, zi)
            if not members:
                continue
            own = labels == int(zi)
            out |= own & ~np.isin(bones, sorted(members))
        if zone_index is not None:
            out &= labels == int(zone_index)
        return out

    def zone_cores(self, frames: dict) -> list:
        """Posed cores for the main part's intrusion penalty: [(frame, lo, hi, allowance)]."""
        band = 3.0 * float(self.dx)          # detail_zone_stage.SEAM_BAND_VOX
        return [(np.asarray(frames[z.index], np.float64), np.asarray(z.core_lo, np.float32),
                 np.asarray(z.core_hi, np.float32),
                 np.asarray(self.face_allowance.get(int(z.index), np.full(6, band)), np.float32))
                for z in self.zones if z.index in frames]

    def zone_indices(self) -> list:
        return sorted({int(i) for i in np.unique(self.labels) if i >= 0})

    def usable_for(self, primitive_count: int, vertex_count: int) -> bool:
        return (len(self.labels) == int(primitive_count)
                and int(self.vertex_count) == int(vertex_count)
                and bool(self.zone_indices()))


# ── rigid helpers ────────────────────────────────────────────────────────────

def rigid(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


def apply(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, np.float64).reshape(-1, 3)
    return (p @ m[:3, :3].T + m[:3, 3]).astype(np.float32)


def fit_from_rig(angles, pivot) -> np.ndarray:
    """Rig space -> fit space for a fit that ran on the display-rotated mesh.

    Inverse of ``MainWindow._fitted_parameters_in_rig_space``:
    ``rig = M^T (fit - pivot) + pivot``.
    """
    if angles is None or not any(float(a) for a in angles):
        return np.eye(4)
    from mesh_settings import rotation_matrix
    m = np.asarray(rotation_matrix(*angles), np.float64)
    pivot = np.asarray(pivot, np.float64)
    return rigid(m, pivot - m @ pivot)


def _orthonormal(m: np.ndarray) -> np.ndarray:
    u, _s, vt = np.linalg.svd(np.asarray(m, np.float64)[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def anchor_bone(skeleton, skin_joints: np.ndarray, skin_weights: np.ndarray,
                vertex_indices: np.ndarray) -> int:
    """Lowest common ancestor of the bones dominating the given vertices."""
    idx = np.asarray(vertex_indices, np.int64)
    joints = np.asarray(skin_joints)[idx]
    weights = np.asarray(skin_weights)[idx]
    dominant = joints[np.arange(len(idx)), np.argmax(weights, axis=1)]
    bones, counts = np.unique(dominant, return_counts=True)
    # ignore stray bones that dominate under 2 % of the vertices
    bones = [int(b) for b, c in zip(bones, counts) if c >= 0.02 * len(idx)] or [int(bones[np.argmax(counts)])]

    def chain(b):
        out = []
        while b >= 0:
            out.append(b)
            b = int(skeleton.bones[b].parent_index)
        return out
    common = chain(bones[0])
    for b in bones[1:]:
        ancestors = set(chain(b))
        common = [a for a in common if a in ancestors]
    return int(common[0]) if common else int(bones[0])


def zone_frame(record: ZoneRecord, zone_index: int, skeleton, base_pose, pose) -> np.ndarray:
    """(4, 4) rigid map posed rig space -> zone frame (fit space of the base)."""
    b = int(record.anchors[zone_index])
    base_world = skeleton.compute_world_transforms(base_pose)[b]
    pose_world = skeleton.compute_world_transforms(pose)[b]
    # rigid motion of the anchor bone from the pose back to the base pose
    r_base, r_pose = _orthonormal(base_world), _orthonormal(pose_world)
    rot = r_base @ r_pose.T
    back = rigid(rot, base_world[:3, 3] - rot @ pose_world[:3, 3])
    return np.asarray(record.fit_from_rig, np.float64) @ back


def frame_parameterization(linear, offset, prefix, frame: np.ndarray):
    """Compose the bone-local -> world map with the rigid world -> frame map."""
    r = np.asarray(frame, np.float64)[:3, :3]
    t = np.asarray(frame, np.float64)[:3, 3]
    lin = np.einsum("ij,njk->nik", r, np.asarray(linear, np.float64)).astype(np.float32)
    off = (np.asarray(offset, np.float64) @ r.T + t).astype(np.float32)
    qr = quat_from_matrix(r)
    pre = np.array([quat_multiply(qr, q) for q in np.asarray(prefix, np.float64)], np.float32)
    return lin, off, pre


def frame_to_world(frame: np.ndarray, centers, rotations):
    """Map frame-space centers/rotations back to world (radii are unchanged)."""
    inv = np.linalg.inv(np.asarray(frame, np.float64))
    c = apply(inv, centers)
    qi = quat_inverse(quat_from_matrix(np.asarray(frame, np.float64)[:3, :3]))
    q = np.array([quat_multiply(qi, x) for x in np.asarray(rotations, np.float64)], np.float32)
    return c, q


# ── targets ──────────────────────────────────────────────────────────────────

def carve_posed_grid(grid: np.ndarray, origin, dx: float, boxes) -> np.ndarray:
    """``dz.carve_grid`` with oriented boxes: ``boxes`` = [(lo, hi, frame)].

    ``frame`` maps world points into the box frame (rigid), where the box is
    axis-aligned, so ``-box_sdf(frame(p))`` is the exact carve value.
    """
    out = np.array(grid, dtype=np.float32, copy=True)
    nz, ny, nx = out.shape
    origin = np.asarray(origin, np.float64)
    reach = max(0.0, -float(np.min(out))) if out.size else 0.0
    for lo, hi, frame in boxes:
        inv = np.linalg.inv(np.asarray(frame, np.float64))
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])], np.float64)
        world = apply(inv, corners)
        wlo, whi = world.min(axis=0) - reach, world.max(axis=0) + reach
        i0 = np.clip(np.floor((wlo - origin) / dx - 0.5).astype(int), 0, [nx, ny, nz])
        i1 = np.clip(np.ceil((whi - origin) / dx - 0.5).astype(int) + 1, 0, [nx, ny, nz])
        if np.any(i1 <= i0):
            continue
        xs = origin[0] + (np.arange(i0[0], i1[0]) + 0.5) * dx
        ys = origin[1] + (np.arange(i0[1], i1[1]) + 0.5) * dx
        zs = origin[2] + (np.arange(i0[2], i1[2]) + 0.5) * dx
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        carved = -dz.box_sdf(apply(frame, pts), lo, hi)
        block = out[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]]
        out[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]] = np.maximum(block, carved.reshape(block.shape))
    return out


def posed_zone_target(record: ZoneRecord, zone_index: int, posed_vertices: np.ndarray,
                      faces: np.ndarray, frame: np.ndarray, *, device=None, progress_cb=None):
    """Fine SDF target of one zone in its frame: an object with grid/origin/dx/n."""
    from sdf_compute import SdfComputer
    job = record.jobs[zone_index]
    zone = next(z for z in record.zones if z.index == zone_index)
    v = apply(frame, posed_vertices)
    crop_v, crop_f = dz.submesh(v, faces, job["crop_faces"])
    computer = SdfComputer(device=device)
    computer.set_mesh(crop_v, crop_f)
    result = computer.compute_voxel_grid(n=int(job["n"]), margin=float(job.get("margin", record.margin)),
                                         compute_thickness=False, progress_cb=progress_cb)
    grid = np.asarray(result.grid, np.float32)
    if job.get("source_faces") is not None:
        src_v, src_f = dz.submesh(v, faces, job["source_faces"])
        source = SdfComputer(device=device)
        source.set_mesh(src_v, src_f)
        # the crop box, grown where bent fingers left it
        lo = np.minimum(zone.lo, crop_v.min(axis=0))
        hi = np.maximum(zone.hi, crop_v.max(axis=0))
        grid, _ = dz.close_zone_target(
            grid, result.origin, float(result.dx), None,
            lambda pts: source.query_points(np.ascontiguousarray(pts, np.float32)), lo, hi)
    return SimpleNamespace(grid=grid, origin=result.origin, dx=float(result.dx), n=int(result.n),
                           thickness=None, computer=computer)


def build_record(zones, labels, dx: float, jobs: dict, vertices: np.ndarray, faces: np.ndarray,
                 fit_from_rig_matrix: np.ndarray, margin: float, closed: bool,
                 skeleton=None, skin_joints=None, skin_weights=None,
                 face_allowance: Optional[dict] = None) -> ZoneRecord:
    """Record for the pose fits; ``jobs`` maps source zone index -> its base job."""
    by_index = {z.index: z for z in zones}
    entries = {}
    for zone in zones:
        source = zone.index if zone.mirror_of is None else zone.mirror_of
        job = jobs.get(source)
        if job is None:
            continue
        entry = dict(n=int(job["n"]), scale=float(job["scale"]),
                     margin=float(job.get("margin", margin)),
                     crop_faces=dz.face_indices_in_box(vertices, faces, zone.lo, zone.hi),
                     source_faces=None)
        if closed and zone.limb_seam:
            entry["source_faces"] = dz.closed_source_faces(vertices, faces, zone, dx)
        entries[zone.index] = entry
    record = ZoneRecord(zones=[by_index[i] for i in sorted(entries)], labels=np.asarray(labels, np.int32),
                        dx=float(dx), jobs=entries, fit_from_rig=np.asarray(fit_from_rig_matrix),
                        vertex_count=len(vertices), margin=float(margin),
                        face_allowance={int(k): np.asarray(v, np.float32)
                                        for k, v in (face_allowance or {}).items()})
    if skeleton is not None:
        for zone in record.zones:
            core = np.flatnonzero(np.all((vertices >= zone.core_lo) & (vertices <= zone.core_hi), axis=1))
            if len(core) == 0:
                core = np.asarray(zone.vertex_indices)
            record.anchors[zone.index] = anchor_bone(skeleton, skin_joints, skin_weights, core)
    return record


def subset_lr_scale(record: ZoneRecord, zone_index: int) -> float:
    """Center learning-rate factor: the base zone fit ran in a frame scaled by ``scale``."""
    return 1.0 / max(float(record.jobs[zone_index]["scale"]), 1e-6)


def main_carve_boxes(record: ZoneRecord, frames: dict) -> list:
    return [(z.core_lo, z.core_hi, frames[z.index]) for z in record.zones if z.index in frames]


def labels_for(record: ZoneRecord, zone_index: Optional[int]) -> np.ndarray:
    target = -1 if zone_index is None else int(zone_index)
    return np.flatnonzero(record.labels == target)
