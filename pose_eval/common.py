"""Shared loading, models, test poses and metrics of the pose-model evaluation."""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from animation_preview import random_multi_axis_poses  # noqa: E402
from approx_bench.core.mesh import TriMesh  # noqa: E402
from approx_bench.core.meshquery import MeshQuery  # noqa: E402
from approx_bench.core.primitives import PrimitiveSet, outer_surface, union_log_g  # noqa: E402
from approx_bench.core.sampling import sample_surface  # noqa: E402
from direct_morph_fit import BURIED_OFFSET, default_scale, outward_face_signs  # noqa: E402
from native_morph import MorphSettings, NativeMorphDriver  # noqa: E402
from native_morph_io import load_native_morph_fit  # noqa: E402
from rig_loader import load_rigged_mesh  # noqa: E402
from rig_world_transform import RigWorldTransform  # noqa: E402
from sdf_compute import SdfComputer  # noqa: E402
from skeleton import Pose  # noqa: E402
from skinning import deform_mesh  # noqa: E402

MESH = ROOT / "meshes" / "T-Pose.fbx"
OUT_ROOT = Path(__file__).resolve().parent / "out"

# ── body regions (dominant skin bone of a triangle) ─────────────────────────
REGIONS = ["Head/neck", "Torso", "Shoulder/upper arm", "Forearm/elbow", "Hand", "Thigh/hip",
           "Shin/knee", "Foot"]


def region_of_bone(name: str) -> int:
    n = name.split(":")[-1]
    if re.search(r"Head|Neck|Eye", n):
        return 0
    if re.search(r"Hand|Thumb|Index|Middle|Ring|Pinky", n):
        return 4
    if "ForeArm" in n:
        return 3
    if re.search(r"Shoulder|Arm", n):
        return 2
    if re.search(r"Foot|Toe", n):
        return 7
    if "UpLeg" in n:
        return 5
    if "Leg" in n:
        return 6
    return 1                                        # Hips, Spine*


# ── data ─────────────────────────────────────────────────────────────────────

def load_rig(spec: str):
    """A rigged mesh from a mesh.txt entry: a file in meshes/ or ``smplx:<gender>:<b0>,<b1>,...``
    (an SMPL-X body built by smplx_body, the same as EllipSDF's SMPL-X tab: mirror-symmetric
    joints and skin weights; ``smplx:<gender>:<betas>:model`` keeps SMPL-X's own values)."""
    if spec.startswith("smplx:"):
        import smplx_body
        _, gender, betas, *flags = spec.split(":")
        return smplx_body.build_rig(gender, [float(b) for b in betas.split(",")],
                                    symmetric="model" not in flags)
    return load_rigged_mesh(ROOT / "meshes" / spec)


class Setup:
    """Rig, morph library (base + keys) and per-face constants of one run."""

    def __init__(self, run: str):
        self.run = run
        self.dir = OUT_ROOT / run
        mesh_file = self.dir / "mesh.txt"
        spec = mesh_file.read_text(encoding="utf-8").strip() if mesh_file.exists() else MESH.name
        self.rig = load_rig(spec)
        self.skeleton = self.rig.skeleton
        if (self.dir / "morph_fit.json").exists():
            self.library = load_native_morph_fit(self.rig, self.dir / "morph_fit.json")
            self.base = self.library.base
            self.base_pose = self.library.base_pose if self.library.base_pose is not None else Pose.t_pose()
        else:                                   # base-only run (ablations)
            from primitive_set_io import load_primitive_set
            self.library = None
            self.base = load_primitive_set(self.rig, self.dir / "base_primitive_set.json").base
            self.base_pose = Pose.t_pose()
        self.faces = np.asarray(self.rig.faces, np.int64)
        self.vertices = np.asarray(self.rig.vertices, np.float64)
        self.height = float(np.ptp(self.vertices[:, 1]))
        self.h = default_scale(self.vertices)              # voxel of a 256³ grid (thesis h)
        self.transform = RigWorldTransform(self.skeleton, self.base)
        joints, weights = np.asarray(self.rig.skin_joints), np.asarray(self.rig.skin_weights)
        dominant = joints[np.arange(len(joints)), np.argmax(weights, axis=1)]
        bone_region = np.array([region_of_bone(b.name) for b in self.skeleton.bones])
        vertex_region = bone_region[dominant]
        # Region of a face: majority of its vertices (ties: first vertex).
        fr = vertex_region[self.faces]
        self.face_region = np.where(fr[:, 1] == fr[:, 2], fr[:, 1], fr[:, 0])
        self.sdf = SdfComputer(winding_sign=True)
        self.sdf.set_mesh(self.vertices.astype(np.float32), self.faces.astype(np.int32))
        self.face_sign, _ = outward_face_signs(self.sdf, self.vertices, self.faces)

    def library_locked(self):
        """Second key set (centres locked) on the same base, if it was fitted."""
        path = self.dir / "morph_fit_locked.json"
        if not path.exists():
            return None
        lib = load_native_morph_fit(self.rig, path)
        if not (np.allclose(lib.base.local_centers, self.base.local_centers)
                and np.allclose(lib.base.local_radii, self.base.local_radii)):
            raise ValueError("morph_fit_locked.json does not share the base")
        return lib

    def skinned(self, pose) -> np.ndarray:
        rig = self.rig
        return np.asarray(deform_mesh(self.vertices, np.asarray(rig.skin_joints), np.asarray(rig.skin_weights),
                                      self.skeleton.compute_skin_matrices(pose)), np.float64)

    def world_primitives(self, local, pose) -> PrimitiveSet:
        c, r, q = self.transform.apply(local, self.transform.pose_map(pose))
        eps = (np.ones((local.num_ellipsoids, 2)) if local.shape_exponents is None
               else np.asarray(local.shape_exponents))
        return PrimitiveSet("superquadric", np.asarray(c), np.asarray(r), np.asarray(q), eps)


# ── test poses ───────────────────────────────────────────────────────────────

def random_test_poses(skeleton, count=150, seed=9001, coverage=0.9):
    """Same distribution as the direct-fit training poses, other seeds."""
    full = random_multi_axis_poses(skeleton, count * 2 // 3, move_probability=1.0, coverage=coverage, seed=seed)
    part = random_multi_axis_poses(skeleton, count - len(full), move_probability=.5, coverage=coverage,
                                   seed=seed + 1)
    return full + part


def extrapolation_poses(skeleton, count=60, seed=9100):
    """Every joint moves over its full range (training covers the central 90 %)."""
    return random_multi_axis_poses(skeleton, count, move_probability=1.0, coverage=1.0, seed=seed)


def animation_poses(skeleton, fbx_name: str, fps: float = 30.0):
    """Frames of a Mixamo clip, transferred by bone rotations relative to the bind pose.

    The root is left in its bind transform: it only places the whole body,
    which moves every primitive rigidly and does not change any error.
    Returns (poses, dt).
    """
    from fbx_parser import extract_rig_data
    path = ROOT / "meshes" / fbx_name
    data = extract_rig_data(path)
    duration = max((float(ac.times[-1]) for ac in data.anim_curves if len(ac.times)), default=0.0)
    frames = max(2, int(round(duration * fps)) + 1)
    src = load_rigged_mesh(path, animation_samples=frames)
    # The Mixamo clips belong to the same character: same bones and bind
    # pose, so the local transforms carry over unchanged (checked: skinned
    # frames match the source to 3e-7 after rigid alignment).
    same = (len(src.skeleton.bones) == len(skeleton.bones) and all(
        a.name == b.name and np.allclose(a.local_bind_transform, b.local_bind_transform, atol=1e-6)
        for a, b in zip(src.skeleton.bones, skeleton.bones)))
    if not same:
        raise ValueError(f"{fbx_name}: skeleton or bind pose differs from the evaluated rig")
    poses = []
    for k, sp in enumerate(src.poses):
        locals_ = {i: np.asarray(m, np.float64).copy() for i, m in sp.bone_locals.items()
                   if skeleton.bones[i].parent_index >= 0}
        poses.append(Pose(name=f"{fbx_name} frame {k}", bone_locals=locals_))
    return poses, duration / (frames - 1)


# ── models ───────────────────────────────────────────────────────────────────

class MorphModel:
    """Morph targets: blend of the six nearest keys per bone (``NativeMorphDriver``)."""

    def __init__(self, skeleton, library, settings: MorphSettings | None = None):
        self.driver = NativeMorphDriver(skeleton, library, settings or MorphSettings())

    def evaluate(self, pose, dt=None):
        if dt is None:
            self.driver.reset()
        return self.driver.evaluate(pose, dt)


class RigidModel:
    def __init__(self, base):
        self.base = base

    def evaluate(self, pose, dt=None):
        return self.base


# ── geometric metric (thesis Sec. 6.1) ───────────────────────────────────────

@dataclass
class PoseTarget:
    vertices: np.ndarray
    query: MeshQuery
    mesh_points: np.ndarray        # visible skin samples (M)
    mesh_regions: np.ndarray
    buried_share: float


def pose_target(setup: Setup, pose, M: int, rng) -> PoseTarget:
    v = setup.skinned(pose)
    mesh = TriMesh(v, setup.faces)
    query = MeshQuery(mesh, winding=False)
    setup.sdf.set_mesh(v.astype(np.float32), setup.faces.astype(np.int32))
    pts, faces = sample_surface(mesh, int(M * 1.15) + 64, rng)
    normals = mesh.face_normals()[faces] * setup.face_sign[faces, None]
    probe = pts + np.float32(BURIED_OFFSET * setup.h) * normals
    visible = setup.sdf.query_points(probe.astype(np.float32)) >= 0
    buried = 1.0 - float(visible.mean())
    keep = np.flatnonzero(visible)[:M]
    return PoseTarget(v, query, pts[keep], setup.face_region[faces[keep]], buried)


def composition_metrics(setup: Setup, target: PoseTarget, prims: PrimitiveSet, M: int, rng,
                        subdiv: int = 4) -> dict:
    """Symmetric Chamfer and RMS between visible skin and the outer surface of the union."""
    surf = outer_surface(prims, subdiv=subdiv)
    comp_query = MeshQuery(surf, winding=False)
    d_m2c, _, _ = comp_query.closest(target.mesh_points)
    # Samples on the outer surface; drop the rare ones inside another primitive
    # (outer_surface keeps triangles that cross another primitive's surface).
    pts, _ = sample_surface(surf, int(M * 1.3) + 64, rng)
    lg = union_log_g(prims, pts)
    pts = pts[lg > -2e-3][:M]
    d_c2m, face, _ = target.query.closest(pts)
    d_m2c, d_c2m = d_m2c.astype(np.float64), d_c2m.astype(np.float64)
    comp_regions = setup.face_region[face]
    out = {
        "completeness": float(d_m2c.mean()),              # skin -> composition (gaps)
        "accuracy": float(d_c2m.mean()),                  # composition -> skin (protrusions)
        "chamfer": 0.5 * (float(d_m2c.mean()) + float(d_c2m.mean())),
        "rms": float(np.sqrt(0.5 * (np.mean(d_m2c ** 2) + np.mean(d_c2m ** 2)))),
        "hd95": float(max(np.percentile(d_m2c, 95), np.percentile(d_c2m, 95))),
        "n_comp": int(len(d_c2m)),
        # protrusion tail: composition surface far from the visible skin
        "c2m_p999": float(np.percentile(d_c2m, 99.9)),
        "c2m_max": float(d_c2m.max()),
    }
    for r in range(len(REGIONS)):
        a, b = d_m2c[target.mesh_regions == r], d_c2m[comp_regions == r]
        out[f"r{r}_sum_m2c"], out[f"r{r}_n_m2c"] = float(a.sum()), int(len(a))
        out[f"r{r}_sum_c2m"], out[f"r{r}_n_c2m"] = float(b.sum()), int(len(b))
    return out


def timed(fn, *args, repeat=1, **kwargs):
    t = time.perf_counter()
    for _ in range(repeat):
        result = fn(*args, **kwargs)
    return result, (time.perf_counter() - t) / repeat


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")
