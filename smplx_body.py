"""SMPL-X bodies as EllipSDF rigs (and plain meshes for the benchmark).

SMPL-X (Pavlakos et al., CVPR 2019, smpl-x.is.tue.mpg.de; registration and a
non-commercial research licence) is a parametric body: shape ``betas``, 55
joints (body, jaw, eyes, 2 x 15 finger joints) and linear blend skinning plus
pose-corrective blend shapes.  This module turns one body into a
:class:`rig_loader.RiggedMesh` in the same normalized frame as an FBX rig:

* bind mesh: the shaped template in the rest pose (T-pose, flat hands);
* skeleton: the 55 joints with identity bind rotations at the regressed joint
  positions, named like Mixamo bones (``Hips``, ``LeftArm``, ...) so the
  humanoid joint limits and name-based tools recognize them;
* skin: the model's LBS weights, reduced to the 4 largest per vertex;
* poses: a few presets (A-pose, arms down, walk, sit, fist, ...).

Symmetry: the SMPL-X mesh is mirror-symmetric (left/right, to 1e-8), its joints
and skin weights are not: the joint regressor puts joints up to 0.8 % of the
height off their mirror position (feet, arms; Spine1 and Neck off the midline),
and ~9 % of the vertices carry other weights than their mirror vertex (Spine1 /
Spine2 swapped at the waist).  Posed bodies then differ left/right, and fits
learn left/right differences.  ``build_rig`` therefore averages every joint
with its mirrored twin (midline joints onto the plane) and every vertex's
weights with its mirror vertex's (left/right bones swapped) by default
(``symmetric=False``: the model's own values).

The rig reproduces SMPL-X's LBS exactly; the pose-corrective blend shapes are
not part of it (they are a model of what LBS gets wrong).  The two eyeballs
(separate shells) are dropped and the open mouth is closed with a fan, so the
mesh is watertight.

Needs the PyPI package ``smplx`` and ``SMPLX_{NEUTRAL,MALE,FEMALE}.npz`` in
``<model_dir>/smplx/``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "approx_bench" / "third_party" / "smplx" / "models"
GENDERS = ("neutral", "male", "female")
NUM_BETAS = 10

# SMPL-X kinematic joints (smplx.joint_names.JOINT_NAMES[:55]) -> Mixamo names.
_SIDES = (("left", "Left"), ("right", "Right"))
JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw",
    "left_eye_smplhf", "right_eye_smplhf",
] + [f"{side}_{finger}{k}" for side, _ in _SIDES
     for finger in ("index", "middle", "pinky", "ring", "thumb") for k in (1, 2, 3)]
_MIXAMO = {"pelvis": "Hips", "spine1": "Spine", "spine2": "Spine1", "spine3": "Spine2",
           "neck": "Neck", "head": "Head", "jaw": "Jaw"}
for _s, _S in _SIDES:
    _MIXAMO.update({f"{_s}_hip": f"{_S}UpLeg", f"{_s}_knee": f"{_S}Leg",
                    f"{_s}_ankle": f"{_S}Foot", f"{_s}_foot": f"{_S}ToeBase",
                    f"{_s}_collar": f"{_S}Shoulder", f"{_s}_shoulder": f"{_S}Arm",
                    f"{_s}_elbow": f"{_S}ForeArm", f"{_s}_wrist": f"{_S}Hand",
                    f"{_s}_eye_smplhf": f"{_S}Eye"})
    for _f in ("index", "middle", "pinky", "ring", "thumb"):
        for _k in (1, 2, 3):
            _MIXAMO[f"{_s}_{_f}{_k}"] = f"{_S}Hand{_f.capitalize()}{_k}"
BONE_NAMES = [_MIXAMO[n] for n in JOINT_NAMES]
JOINT_MIRROR = np.array([JOINT_NAMES.index(n.replace("left_", "#").replace("right_", "left_")
                                           .replace("#", "right_")) for n in JOINT_NAMES])
BODY_JOINTS = JOINT_NAMES[1:22]                  # SMPL-X body_pose order
MIRROR_TOLERANCE = 1e-4                          # of the body size: mirror vertex match of the bind mesh
HAND_SLICES = {"left": slice(25, 40), "right": slice(40, 55)}

# Axis-angle rotations (radians) in the model frame: Y up, the body faces +Z,
# its left arm points along +X in the rest (T) pose.  Rotating the left
# shoulder by -a about Z lowers the left arm; the right side mirrors the sign.
POSES: dict[str, dict[str, tuple[float, float, float]]] = {
    "t_pose": {},
    "a_pose": {"left_shoulder": (0, 0, -0.7), "right_shoulder": (0, 0, 0.7)},
    "arms_down": {"left_shoulder": (0, 0, -1.25), "right_shoulder": (0, 0, 1.25)},
    "arms_forward": {"left_shoulder": (0, 0, -0.7), "right_shoulder": (0, 0, 0.7),
                     "left_elbow": (0, -1.2, 0), "right_elbow": (0, 1.2, 0)},
    "walk": {"left_hip": (-0.45, 0, 0), "right_hip": (0.3, 0, 0),
             "left_knee": (0.25, 0, 0), "right_knee": (0.7, 0, 0),
             "left_shoulder": (0.35, 0, -1.2), "right_shoulder": (-0.35, 0, 1.2),
             "left_elbow": (0, -0.3, 0), "right_elbow": (0, 0.3, 0)},
    "sit": {"left_hip": (-1.5, 0, 0), "right_hip": (-1.5, 0, 0),
            "left_knee": (1.5, 0, 0), "right_knee": (1.5, 0, 0),
            "left_shoulder": (0, 0, -1.1), "right_shoulder": (0, 0, 1.1),
            "left_elbow": (0, -0.6, 0), "right_elbow": (0, 0.6, 0)},
}
POSE_LABELS = {"t_pose": "T-Pose", "a_pose": "A-Pose", "arms_down": "Arms down",
               "arms_forward": "Arms forward", "walk": "Walk", "sit": "Sit"}
# Named body shapes (betas) for the SMPL-X tab's preset list.  Exact values;
# the tab shows and uses them rounded to three decimals, like typed betas.
BETA_PRESETS = {
    "NOA": (0.5938547, -0.0605865, -1.0419961, -0.09146766, 0.20920765,
            0.42644984, 0.01209542, 0.08338758, 0.09670408, 0.13208485),
}
HANDS = {"relaxed": 1.0, "flat": 0.0, "fist": 2.2}   # multiple of the mean hand pose


# ── model ────────────────────────────────────────────────────────────────────

def model_available(model_dir: Path | str = DEFAULT_MODEL_DIR, gender: str = "neutral") -> bool:
    return (Path(model_dir) / "smplx" / f"SMPLX_{gender.upper()}.npz").is_file()


@lru_cache(maxsize=3)
def _load_model(model_dir: str, gender: str):
    """SMPL-X layer with flat hands as the zero pose (loads ~100 MB once)."""
    import smplx
    if not model_available(model_dir, gender):
        raise FileNotFoundError(
            f"SMPL-X model not found: {Path(model_dir) / 'smplx' / f'SMPLX_{gender.upper()}.npz'}")
    model = smplx.create(model_dir, model_type="smplx", gender=gender, ext="npz",
                         num_betas=NUM_BETAS, use_pca=False, flat_hand_mean=True)
    data = np.load(Path(model_dir) / "smplx" / f"SMPLX_{gender.upper()}.npz", allow_pickle=True)
    hand_mean = {"left": np.asarray(data["hands_meanl"], np.float64).reshape(15, 3),
                 "right": np.asarray(data["hands_meanr"], np.float64).reshape(15, 3)}
    return model, hand_mean


def full_pose(pose: str = "t_pose", hands: str = "flat", hand_mean=None) -> np.ndarray:
    """(55, 3) axis-angle per joint for a preset body pose and hand state."""
    aa = np.zeros((55, 3), np.float64)
    for joint, rot in POSES[pose].items():
        aa[JOINT_NAMES.index(joint)] = rot
    if hand_mean is not None:
        for side, sl in HAND_SLICES.items():
            aa[sl] = HANDS[hands] * hand_mean[side]
    return aa


def evaluate(gender: str = "neutral", betas=None, aa: np.ndarray | None = None,
             model_dir: Path | str = DEFAULT_MODEL_DIR):
    """SMPL-X forward pass: (vertices, faces, rest joints (55, 3)) in metres.

    ``aa`` is (55, 3) axis-angle (``None`` = rest pose); the vertices include
    the pose-corrective blend shapes.
    """
    import torch
    model, _ = _load_model(str(model_dir), gender)
    b = torch.zeros(1, NUM_BETAS)
    if betas is not None:
        values = np.asarray(betas, np.float32)[:NUM_BETAS]
        b[0, :len(values)] = torch.as_tensor(values)
    with torch.no_grad():
        rest = model(betas=b, return_verts=True)
        out = rest
        if aa is not None:
            a = torch.as_tensor(np.asarray(aa, np.float32))
            out = model(betas=b, global_orient=a[0:1].reshape(1, 3), body_pose=a[1:22].reshape(1, -1),
                        jaw_pose=a[22:23].reshape(1, 3), leye_pose=a[23:24].reshape(1, 3),
                        reye_pose=a[24:25].reshape(1, 3), left_hand_pose=a[25:40].reshape(1, -1),
                        right_hand_pose=a[40:55].reshape(1, -1), return_verts=True)
    return (out.vertices[0].numpy().astype(np.float64), model.faces.astype(np.int64),
            rest.joints[0, :55].numpy().astype(np.float64))


# ── mesh cleanup ─────────────────────────────────────────────────────────────

def largest_component(vertices: np.ndarray, faces: np.ndarray):
    """Keep the connected component with the most faces.

    Returns ``(vertices, faces, kept_vertex_indices, component_count)``.
    """
    parent = np.arange(len(vertices))

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for a, b in np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(vertices))])
    face_root = roots[faces[:, 0]]
    labels, counts = np.unique(face_root, return_counts=True)
    keep = face_root == labels[np.argmax(counts)]
    used = np.unique(faces[keep])
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces[keep]], used, len(labels)


def close_holes(vertices: np.ndarray, faces: np.ndarray):
    """Fan-fill every boundary loop around its centroid (SMPL-X: the open mouth).

    A boundary half-edge a->b belongs to an existing face, so the new face
    runs b->a to keep the orientation consistent.  Returns
    ``(vertices, faces, loops)``; ``loops[k]`` lists the boundary vertices
    whose centroid became new vertex ``len(input vertices) + k``.
    """
    n = len(vertices)
    he = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    boundary = he[~np.isin(he[:, 0] * n + he[:, 1], he[:, 1] * n + he[:, 0])]
    nxt = {int(a): int(b) for a, b in boundary}
    loops, new_f, seen = [], [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, a = [], start
        while a not in seen:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        c = n + len(loops)
        loops.append(loop)
        new_f += [(nxt[a], a, c) for a in loop]
    if not loops:
        return vertices, faces, []
    centroids = np.array([vertices[loop].mean(axis=0) for loop in loops])
    return np.vstack([vertices, centroids]), np.vstack([faces, np.array(new_f, np.int64)]), loops


def clean_body(vertices: np.ndarray, faces: np.ndarray):
    """Drop the eyeballs, close the mouth.  Returns (vertices, faces, kept, loops)."""
    kept, f, loops = _clean_topology(np.ascontiguousarray(faces, np.int64).tobytes())
    return _clean_vertices(vertices, kept, loops), f, kept, loops


@lru_cache(maxsize=2)
def _clean_topology(face_bytes: bytes):
    """Cleanup depends only on the topology, which all SMPL-X bodies share."""
    faces = np.frombuffer(face_bytes, np.int64).reshape(-1, 3)
    n = int(faces.max()) + 1
    dummy = np.zeros((n, 3))
    _, f, kept, _ = largest_component(dummy, faces)
    _, f, loops = close_holes(dummy[kept], f)
    return kept, f, loops


def _clean_vertices(vertices: np.ndarray, kept, loops) -> np.ndarray:
    v = vertices[kept]
    if not loops:
        return v
    return np.vstack([v, np.array([v[loop].mean(axis=0) for loop in loops])])


def normalize(vertices: np.ndarray, target_scale: float = 1.0):
    """Centre the bounding box and scale the longest side to 2 * target_scale
    (rig_loader._normalize_mesh_np).  Returns (vertices, center, scale)."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center = 0.5 * (lo + hi)
    extent = float((hi - lo).max())
    scale = 2.0 * target_scale / extent if extent > 0 else 1.0
    return (vertices - center) * scale, center, scale


def preview_body(gender: str = "neutral", betas=None, model_dir: Path | str = DEFAULT_MODEL_DIR,
                 symmetric: bool = True) -> dict:
    """Fast bind mesh + joints for live display (no rig, ~5 ms).

    ``vertices`` and ``joints`` are in the normalized frame :func:`build_rig`
    uses; ``height_m`` / ``span_m`` are the body's real size in metres.
    """
    model, _ = _load_model(str(model_dir), gender)
    verts, faces, joints = evaluate(gender, betas, None, model_dir)
    verts, faces, _, _ = clean_body(verts, faces)
    if symmetric:
        joints, _, _ = symmetrize(verts, joints)
    v_norm, center, scale = normalize(verts)
    return {"vertices": v_norm.astype(np.float32), "faces": faces.astype(np.int32),
            "joints": ((joints - center) * scale).astype(np.float32),
            "parents": model.parents.detach().numpy().astype(np.int32),
            "names": list(BONE_NAMES),
            "height_m": float(np.ptp(verts[:, 1])), "span_m": float(np.ptp(verts[:, 0]))}


# ── symmetry ─────────────────────────────────────────────────────────────────

_MIRROR_MAPS: dict[int, np.ndarray] = {}


def _nearest(points: np.ndarray, cloud: np.ndarray):
    index = np.empty(len(points), np.int64)
    distance = np.empty(len(points))
    for start in range(0, len(points), 1024):
        d = ((points[start:start + 1024, None, :] - cloud[None]) ** 2).sum(-1)
        index[start:start + 1024] = d.argmin(1)
        distance[start:start + 1024] = np.sqrt(d[np.arange(len(d)), index[start:start + 1024]])
    return index, distance


def mirror_vertices(vertices: np.ndarray):
    """(mirror vertex per vertex, plane x, worst mismatch / body size) about x = AABB centre.

    The map depends only on the topology, which all SMPL-X bodies share: it is
    computed once and then only verified.
    """
    v = np.asarray(vertices, np.float64)
    lo, hi = v.min(0), v.max(0)
    plane = 0.5 * float(lo[0] + hi[0])
    size = float(np.ptp(v, axis=0).max()) or 1.0
    image = v.copy()
    image[:, 0] = 2.0 * plane - image[:, 0]
    index = _MIRROR_MAPS.get(len(v))
    if index is not None:
        worst = float(np.linalg.norm(image - v[index], axis=1).max()) / size
        if worst <= MIRROR_TOLERANCE:
            return index, plane, worst
    index, distance = _nearest(image, v)
    worst = float(distance.max()) / size
    if worst <= MIRROR_TOLERANCE and np.array_equal(index[index], np.arange(len(v))):
        _MIRROR_MAPS[len(v)] = index
    return index, plane, worst


def symmetrize(vertices: np.ndarray, joints: np.ndarray, weights: np.ndarray | None = None):
    """Mirror-averaged joints (55, 3) and skin weights (V, 55) of a symmetric bind mesh.

    Returns ``(joints, weights, worst)``; unchanged (and ``worst`` above
    ``MIRROR_TOLERANCE``) when the mesh itself is not mirror-symmetric.
    """
    index, plane, worst = mirror_vertices(vertices)
    if worst > MIRROR_TOLERANCE:
        return joints, weights, worst
    twin = np.asarray(joints, np.float64)[JOINT_MIRROR].copy()
    twin[:, 0] = 2.0 * plane - twin[:, 0]
    joints = 0.5 * (np.asarray(joints, np.float64) + twin)
    if weights is not None:
        weights = np.asarray(weights, np.float64)
        weights = 0.5 * (weights + weights[index][:, JOINT_MIRROR])
    return joints, weights, worst


# ── rig ──────────────────────────────────────────────────────────────────────

def _rot4(aa: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(aa))
    m = np.eye(4)
    if angle > 1e-12:
        k = np.asarray(aa, np.float64) / angle
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        m[:3, :3] = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return m


def build_rig(gender: str = "neutral", betas=None, target_scale: float = 1.0,
              model_dir: Path | str = DEFAULT_MODEL_DIR, max_influences: int = 4, symmetric: bool = True):
    """A :class:`rig_loader.RiggedMesh` for one SMPL-X body (see module doc; ``symmetric``:
    mirror-averaged joints and skin weights)."""
    from rig_loader import RiggedMesh
    from skeleton import Bone, Pose, Skeleton

    model, hand_mean = _load_model(str(model_dir), gender)
    verts, faces, joints = evaluate(gender, betas, None, model_dir)
    weights = model.lbs_weights.detach().numpy().astype(np.float64)       # (V, 55)
    parents = model.parents.detach().numpy().astype(np.int64)

    verts, faces, kept, loops = clean_body(verts, faces)
    weights = weights[kept]
    if loops:   # the mouth centroid follows the lips
        weights = np.vstack([weights] + [weights[loop].mean(axis=0, keepdims=True) for loop in loops])
    if symmetric:
        joints, weights, _ = symmetrize(verts, joints, weights)

    # Same normalization as rig_loader._normalize_mesh_np, applied to the bones too.
    v_norm, center, scale = normalize(verts, target_scale)
    norm = np.eye(4)
    norm[:3, :3] *= scale
    norm[:3, 3] = -center * scale
    world = []
    for j in range(55):
        t = np.eye(4)
        t[:3, 3] = joints[j]
        world.append(norm @ t)
    bones = []
    for j in range(55):
        p = int(parents[j])
        local = world[j] if p < 0 else np.linalg.inv(world[p]) @ world[j]
        bones.append(Bone(name=BONE_NAMES[j], index=j, parent_index=p,
                          local_bind_transform=local, inverse_bind_matrix=np.linalg.inv(world[j])))
    skeleton = Skeleton(bones)

    # Equal weights: break ties by the joint pair, not the joint index, so a vertex
    # and its mirror vertex keep the same (mirrored) influences.
    tie = np.minimum(np.arange(55), JOINT_MIRROR) * 1e-12 if symmetric else 0.0
    top = np.argsort(-(weights - tie), axis=1, kind="stable")[:, :max_influences]
    w = np.take_along_axis(weights, top, axis=1)
    if symmetric:
        # A left/right joint pair of equal weight that the cut splits (midline
        # vertices: LeftFoot = RightFoot) keeps neither, as its mirror vertex does.
        twin = JOINT_MIRROR[top]
        cut = (twin != top) & ~(twin[:, :, None] == top[:, None, :]).any(-1)             & (np.take_along_axis(weights, twin, axis=1) >= w - 1e-12)
        w = np.where(cut, 0.0, w)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    def pose(name, label, hands="relaxed"):
        aa = full_pose(name, hands, hand_mean)
        return Pose(name=label, bone_locals={
            j: bones[j].local_bind_transform @ _rot4(aa[j])
            for j in range(55) if np.any(aa[j] != 0.0)})

    poses = [Pose.t_pose()]
    poses += [pose(k, POSE_LABELS[k]) for k in ("a_pose", "arms_down", "arms_forward", "walk", "sit")]
    poses += [pose("t_pose", "Hands relaxed"), pose("a_pose", "Fist", hands="fist")]

    rig = RiggedMesh(vertices=v_norm.astype(np.float32), faces=faces.astype(np.int32),
                     skeleton=skeleton, skin_weights=w.astype(np.float32),
                     skin_joints=top.astype(np.int32), poses=poses,
                     mesh_name=body_id(gender, betas))
    complete_joint_limits(rig.skeleton)
    return rig


# Bones the T-pose humanoid profile does not cover (RiggedMesh applies it on
# construction).  Without limits EllipSDF's pose samplers (bone motion, joint
# functions, systematic fit) rotate them through +-180 deg on every axis, which
# tears the face open at the jaw.  Angles in degrees about the bone's bind axes,
# which for SMPL-X are the world axes: X lateral (left), Y up, Z forward.
EXTRA_JOINT_LIMITS = {
    # Locked: jaw and eye motion does not matter for body shapes, and the eye
    # bones carry no skin weight at all.
    "Jaw": None, "LeftEye": None, "RightEye": None,
    # Ankle: +X lowers the toes (plantar flexion), -X raises them.
    "LeftFoot": ((-25, 45), (-15, 15), (-20, 20)),
    "RightFoot": ((-25, 45), (-15, 15), (-20, 20)),
    # Thumbs: their flexion axis is oblique to the world axes, so allow a
    # moderate range on all three instead of one hinge.
    **{f"{side}HandThumb{k}": ((-30, 30), (-30, 30), (-30, 30))
       for side in ("Left", "Right") for k in (1, 2, 3)},
}


def complete_joint_limits(skeleton) -> int:
    """Give the bones the humanoid profile skipped explicit limits; return count.

    Only bones still at the unedited default (all axes enabled, +-180 deg)
    are changed.
    """
    changed = 0
    for name, limits in EXTRA_JOINT_LIMITS.items():
        if name not in skeleton._name_to_idx:
            continue
        dof = skeleton.bones[skeleton.bone_index(name)].joint_dof
        if not (np.all(dof.enabled) and np.all(dof.minimum == -180.0)
                and np.all(dof.maximum == 180.0)):
            continue
        for axis in range(3):
            if limits is None:
                dof.set_axis(axis, False, 0.0, 0.0)
            else:
                dof.set_axis(axis, True, float(limits[axis][0]), float(limits[axis][1]))
        changed += 1
    return changed


def _rounded_betas(betas) -> np.ndarray:
    b = np.zeros(NUM_BETAS)
    if betas is not None:
        values = np.asarray(betas, np.float64)[:NUM_BETAS]
        b[:len(values)] = values
    # Three decimals, as the SMPL-X panel's number fields; for slider values
    # (multiples of 0.01) this gives the same floats, hence the same ids, as
    # the former two-decimal rounding.
    return np.round(b, 3)


def body_id(gender: str, betas=None) -> str:
    """File-safe name (no dots or spaces): it ends up in saved file names."""
    b = _rounded_betas(betas)
    if not np.any(b):
        return f"smplx_{gender}_mean"
    import hashlib
    digest = hashlib.sha1(b.tobytes()).hexdigest()[:6]
    return f"smplx_{gender}_{digest}"


def body_label(gender: str, betas=None) -> str:
    """Display name for the mesh selector."""
    b = _rounded_betas(betas)
    nonzero = [f"β{i} {v:+.2f}" if round(v, 2) == v else f"β{i} {v:+.3f}"
               for i, v in enumerate(b) if v != 0.0]
    shape = ", ".join(nonzero[:3]) + (" …" if len(nonzero) > 3 else "")
    return f"SMPL-X {gender}" + (f" ({shape})" if shape else " (mean)")
