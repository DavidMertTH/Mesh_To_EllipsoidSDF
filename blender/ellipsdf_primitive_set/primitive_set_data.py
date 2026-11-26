"""Read and validate an EllipSDF primitive set (format "ellipsdf-primitive-set").

Pure Python + NumPy (no ``bpy``), so the add-on's file handling can be tested
outside Blender.  The checks follow the app's ``primitive_set_io`` loader and
Unity's ``EllipSDFPrimitiveSet``: the same file opens in all three places.

File conventions: matrices are row-major 4x4 lists, quaternions ``[x, y, z, w]``,
primitive parameters are bone-local (centres in the bone's own units, radii in
model units), the coordinate system is ``right_hand_y_up`` (app) or
``unity_world`` (left-handed, from the Unity connector).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

FORMAT = "ellipsdf-primitive-set"
SUPPORTED_FORMAT_VERSION = 1
CURVE_MODEL = "joint_quaternion_polynomial"
SUPPORTED_CURVE_MODEL_VERSION = 2
# Same features, then one tanh layer per function ("neural" joint functions).
CURVE_MODEL_MLP = "joint_quaternion_mlp"
SUPPORTED_CURVE_MODEL_MLP_VERSION = 1
FEATURES_PER_JOINT = 13
OUTPUTS = 11            # centre/size (3), log radii (3), rotation log (3), log exponents (2)
COORDINATE_SYSTEMS = ("right_hand_y_up", "unity_world")
EPS_MIN, EPS_MAX = 0.1, 2.0


class PrimitiveSetError(ValueError):
    """The file is not a usable primitive set."""


@dataclass
class Curve:
    """Joint function of one primitive: deltas = clip(x @ weights + bias).

    ``x`` = features[joints] (polynomial), or ``tanh(features[joints] @
    hidden_weights + hidden_bias)`` for a neural function.
    """

    joints: np.ndarray          # (J,) file bone indices, evaluation order
    outputs: np.ndarray         # (O,) output indices 0..10
    weights: np.ndarray         # (J * 13, O); neural: (H, O)
    bias: np.ndarray            # (O,)
    low: np.ndarray             # (11,)
    high: np.ndarray            # (11,)
    size: float
    hidden_weights: np.ndarray | None = None    # (J * 13, H), neural only
    hidden_bias: np.ndarray | None = None       # (H,), neural only

    def inputs(self, features: np.ndarray) -> np.ndarray:
        """Input row of the output layer for the flat joint features ``(J * 13,)``."""
        if self.hidden_bias is None:
            return features
        return np.tanh(features @ self.hidden_weights + self.hidden_bias)


@dataclass
class PrimitiveSetData:
    """A validated primitive set in the file's own convention."""

    coordinate_system: str
    primitive_type: str                 # "ellipsoid" or "superquadric"
    base_pose: str                      # "bind" or "custom"
    mesh_name: str
    bone_names: list[str]
    bone_parents: np.ndarray            # (B,) file parent index, -1 for roots
    bind_world: np.ndarray              # (B, 4, 4) bone -> model space, file units
    bind_local: np.ndarray              # (B, 4, 4) bone -> parent
    bind_local_rotation: np.ndarray     # (B, 4) xyzw
    curve_base_rotation: np.ndarray     # (B, 4) xyzw, the rotations the curves are measured from
    names: list[str]                    # (N,) primitive names
    primary: np.ndarray                 # (N,) primary bone index
    attachment_joints: np.ndarray       # (N, K) bone indices (padded with the primary bone)
    attachment_weights: np.ndarray      # (N, K) normalized weights (padding 0)
    centers: np.ndarray                 # (N, 3) bone-local
    radii: np.ndarray                   # (N, 3) model units
    rotations: np.ndarray               # (N, 4) xyzw, bone-local
    exponents: np.ndarray               # (N, 2) superquadric exponents [eps1, eps2]
    curves: list[Curve] | None
    explained_variance: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.names)

    @property
    def bone_count(self) -> int:
        return len(self.bone_names)

    @property
    def has_curves(self) -> bool:
        return bool(self.curves)

    def summary(self) -> str:
        neural = bool(self.curves) and any(c.hidden_bias is not None for c in self.curves)
        curves = (f"{len(self.curves)} {'neural ' if neural else ''}curves" if self.curves else "no curves")
        return (f"{self.count} {self.primitive_type} primitives · {curves} · {self.bone_count} bones · "
                f"saved from '{self.mesh_name or 'unknown mesh'}' ({self.coordinate_system})")


def canonical_bone_name(name: str) -> str:
    """Name without namespace prefix ("mixamorig1:Hips" -> "hips"), as the app and Unity match."""
    name = str(name or "")
    return name.rsplit(":", 1)[-1].lower()


def unit_quaternions(values) -> np.ndarray:
    q = np.asarray(values, dtype=np.float64)
    scale = np.max(np.abs(q), axis=-1, keepdims=True)
    if np.any(scale == 0) or not np.isfinite(q).all():
        raise PrimitiveSetError("Rotations must be finite, nonzero quaternions")
    q = q / scale
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# ── parsing helpers ─────────────────────────────────────────────────────────

def _numeric(values, shape, label) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PrimitiveSetError(f"Invalid {label}") from exc
    if array.shape != tuple(shape) or not np.isfinite(array).all():
        raise PrimitiveSetError(f"Invalid {label}: expected finite values of shape {tuple(shape)}")
    return array


def _integer(value, label) -> int:
    if type(value) is not int:
        raise PrimitiveSetError(f"Invalid {label}: expected an integer")
    return value


def _objects(value, label) -> list:
    if not isinstance(value, list) or any(not isinstance(e, dict) for e in value):
        raise PrimitiveSetError(f"Invalid {label}: expected a list of objects")
    return value


# ── public API ──────────────────────────────────────────────────────────────

def load_primitive_set_text(text: str) -> PrimitiveSetData:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PrimitiveSetError(f"Not a JSON file: {exc}") from exc
    return parse_primitive_set(data)


def load_primitive_set_file(path) -> PrimitiveSetData:
    with open(path, "r", encoding="utf-8") as stream:
        return load_primitive_set_text(stream.read())


def parse_primitive_set(data) -> PrimitiveSetData:
    try:
        return _parse(data)
    except PrimitiveSetError:
        raise
    except (KeyError, TypeError, IndexError, OverflowError, ValueError) as exc:
        raise PrimitiveSetError(f"Malformed primitive set: {exc}") from exc


def _parse(data) -> PrimitiveSetData:
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise PrimitiveSetError("Not an EllipSDF primitive set (saved with 'Save primitive set' "
                                "in the EllipSDF app)")
    version = data.get("format_version")
    if type(version) is not int or not 1 <= version <= SUPPORTED_FORMAT_VERSION:
        raise PrimitiveSetError(f"Primitive set version {version!r} is not supported; update the add-on")
    if data.get("quaternion_convention", "xyzw") != "xyzw":
        raise PrimitiveSetError("Primitive set rotations must use xyzw quaternions")
    if data.get("matrix_layout", "row_major_4x4") != "row_major_4x4":
        raise PrimitiveSetError("Primitive set matrices must be row-major 4x4")
    coordinate_system = data.get("coordinate_system", "right_hand_y_up")
    if coordinate_system not in COORDINATE_SYSTEMS:
        raise PrimitiveSetError(f"Unsupported coordinate system {coordinate_system!r}")

    # ── skeleton ──
    bones = _objects(data.get("bones"), "bones")
    if not bones:
        raise PrimitiveSetError("The primitive set has no skeleton")
    indices = [_integer(entry.get("index", i), "bone index") for i, entry in enumerate(bones)]
    if sorted(indices) != list(range(len(bones))):
        raise PrimitiveSetError("Bone indices must be complete and unique")
    bones = [bones[indices.index(i)] for i in range(len(bones))]
    names = []
    for entry in bones:
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise PrimitiveSetError("Bone names must be nonempty strings")
        names.append(name)
    if len(set(names)) != len(names):
        raise PrimitiveSetError("Bone names must be unique")
    by_name = {name: i for i, name in enumerate(names)}
    count_bones = len(bones)
    parents = np.full(count_bones, -1, dtype=np.int64)
    for i, entry in enumerate(bones):
        parent_name = entry.get("parent")
        if isinstance(parent_name, str) and parent_name in by_name:
            parents[i] = by_name[parent_name]
        else:
            parent = entry.get("parent_index", -1)
            parent = -1 if parent is None else _integer(parent, "bone parent")
            if not -1 <= parent < count_bones or parent == i:
                raise PrimitiveSetError(f"Bone {names[i]!r} has an invalid parent")
            parents[i] = parent
    bind_world = np.array([_numeric(e["bind_world"], (16,), "bone bind matrix").reshape(4, 4) for e in bones])
    bind_local = np.array([_numeric(e.get("bind_local", np.eye(4).ravel()), (16,),
                                    "bone local bind matrix").reshape(4, 4) for e in bones])
    bind_rotation = unit_quaternions(np.array([_numeric(e["bind_local_rotation"], (4,), "bone rotation")
                                               for e in bones]))
    curve_base = unit_quaternions(np.array([_numeric(e.get("curve_base_rotation", e["bind_local_rotation"]),
                                                     (4,), "curve base rotation") for e in bones]))

    def bone_ref(name, index, label):
        if isinstance(name, str) and name in by_name:
            return by_name[name]
        index = _integer(index, label)
        if not 0 <= index < count_bones:
            raise PrimitiveSetError(f"{label} refers to a missing bone")
        return index

    # ── primitives ──
    entries = _objects(data.get("ellipsoids"), "primitives")
    count = len(entries)
    if count < 1:
        raise PrimitiveSetError("The primitive set contains no primitives")
    ids = [_integer(e.get("id", i), "primitive id") for i, e in enumerate(entries)]
    if sorted(ids) != list(range(count)):
        raise PrimitiveSetError("Primitive ids must be complete and unique")
    entries = [entries[ids.index(i)] for i in range(count)]
    primitive_type = str(data.get("primitive_type", "ellipsoid")).strip().lower()
    if primitive_type not in ("ellipsoid", "superquadric"):
        raise PrimitiveSetError(f"Unsupported primitive type {primitive_type!r}")
    if any(str(e.get("primitive_type", primitive_type)).strip().lower() != primitive_type for e in entries):
        raise PrimitiveSetError("Mixed primitive types are not supported in one set")

    primary = np.array([bone_ref(e.get("bone"), e.get("bone_index", -1), "primitive bone")
                        for e in entries], dtype=np.int64)
    centers = _numeric([e["local_center"] for e in entries], (count, 3), "primitive centres")
    radii = _numeric([e["radii"] for e in entries], (count, 3), "primitive radii")
    if np.any(radii <= 0):
        raise PrimitiveSetError("Primitive radii must be positive")
    rotations = unit_quaternions(_numeric([e["local_rotation"] for e in entries], (count, 4),
                                          "primitive rotations"))
    exponents = _numeric([e.get("shape_exponents") or [1.0, 1.0] for e in entries], (count, 2),
                         "shape exponents")
    if primitive_type == "superquadric":
        exponents = np.clip(exponents, EPS_MIN, EPS_MAX)
    else:
        exponents = np.ones((count, 2))

    attachments = []
    for i, entry in enumerate(entries):
        weights = entry.get("attachment_weights")
        joints = []
        values = []
        if isinstance(weights, list) and weights:
            bone_names = entry.get("attachment_bones")
            bone_indices = entry.get("attachment_bone_indices")
            for a, weight in enumerate(weights):
                name = bone_names[a] if isinstance(bone_names, list) and a < len(bone_names) else None
                index = bone_indices[a] if isinstance(bone_indices, list) and a < len(bone_indices) else -1
                joint = bone_ref(name, index, "attachment bone")
                weight = float(weight)
                if not np.isfinite(weight):
                    raise PrimitiveSetError("Attachment weights must be finite")
                if weight > 1e-8:
                    joints.append(joint)
                    values.append(weight)
        total = float(sum(values))
        if not joints or total <= 1e-12:
            joints, values, total = [int(primary[i])], [1.0], 1.0
        attachments.append((joints, [v / total for v in values]))
    stride = max(len(j) for j, _w in attachments)
    attachment_joints = np.repeat(primary[:, None], stride, axis=1)
    attachment_weights = np.zeros((count, stride))
    for i, (joints, weights) in enumerate(attachments):
        attachment_joints[i, :len(joints)] = joints
        attachment_weights[i, :len(weights)] = weights

    # ── curves ──
    curves = None
    explained = 0.0
    raw = data.get("curves")
    if raw is not None:
        curves, explained = _parse_curves(raw, count, count_bones, by_name)

    base_pose = data.get("base_pose", "bind")
    if base_pose not in ("bind", "custom"):
        raise PrimitiveSetError("Unknown base pose kind")
    model = data.get("model") if isinstance(data.get("model"), dict) else {}
    return PrimitiveSetData(
        coordinate_system=coordinate_system, primitive_type=primitive_type, base_pose=base_pose,
        mesh_name=str(model.get("mesh_name", "") or ""),
        bone_names=names, bone_parents=parents, bind_world=bind_world, bind_local=bind_local,
        bind_local_rotation=bind_rotation, curve_base_rotation=curve_base,
        names=[str(e.get("name") or f"Primitive_{i}") for i, e in enumerate(entries)],
        primary=primary, attachment_joints=attachment_joints, attachment_weights=attachment_weights,
        centers=centers, radii=radii, rotations=rotations, exponents=exponents,
        curves=curves, explained_variance=explained)


def _parse_curves(raw, count, count_bones, by_name):
    known = {CURVE_MODEL: SUPPORTED_CURVE_MODEL_VERSION, CURVE_MODEL_MLP: SUPPORTED_CURVE_MODEL_MLP_VERSION}
    if not isinstance(raw, dict) or raw.get("model") not in known:
        raise PrimitiveSetError("Unsupported curve model in the primitive set")
    neural = raw["model"] == CURVE_MODEL_MLP
    model_version = raw.get("model_version", 1)
    if type(model_version) is not int or not 1 <= model_version <= known[raw["model"]]:
        raise PrimitiveSetError("Unsupported curve model version; update the add-on")
    if raw.get("features_per_joint", FEATURES_PER_JOINT) != FEATURES_PER_JOINT \
            or raw.get("outputs", OUTPUTS) != OUTPUTS:
        raise PrimitiveSetError("Curve feature layout is not supported")
    functions = _objects(raw.get("functions"), "curves")
    if not functions:
        return None, 0.0
    ids = [_integer(f.get("id", i), "curve id") for i, f in enumerate(functions)]
    if len(functions) != count or sorted(ids) != list(range(count)):
        raise PrimitiveSetError("There must be exactly one curve per primitive")
    curves = []
    for i in range(count):
        entry = functions[ids.index(i)]
        raw_joints = entry.get("joints", [])
        joint_names = entry.get("joint_names")
        if not isinstance(raw_joints, list):
            raise PrimitiveSetError(f"Curve {i}: joints must be a list")
        if isinstance(joint_names, list) and len(joint_names) == len(raw_joints) \
                and all(isinstance(n, str) and n in by_name for n in joint_names):
            joints = [by_name[n] for n in joint_names]
        else:
            joints = [_integer(j, f"curve {i} joint") for j in raw_joints]
        if any(not 0 <= j < count_bones for j in joints) or len(set(joints)) != len(joints):
            raise PrimitiveSetError(f"Curve {i}: invalid input joints")
        active = entry.get("outputs", [])
        if (not isinstance(active, list) or any(type(o) is not int for o in active)
                or len(set(active)) != len(active) or any(not 0 <= o < OUTPUTS for o in active)):
            raise PrimitiveSetError(f"Curve {i}: invalid output list")
        shape = (len(joints) * FEATURES_PER_JOINT, len(active))
        hidden_weights = hidden_bias = None
        if neural and entry.get("hidden_bias") is not None:
            raw_bias = entry["hidden_bias"]
            units = len(raw_bias) if isinstance(raw_bias, list) else 0
            if units < 1:
                raise PrimitiveSetError(f"Curve {i}: hidden_bias must be a non-empty list")
            hidden_bias = _numeric(raw_bias, (units,), f"curve {i} hidden bias")
            hidden_weights = _numeric(entry.get("hidden_weights", []), (shape[0] * units,),
                                      f"curve {i} hidden weights").reshape(shape[0], units)
            shape = (units, len(active))
        weights = _numeric(entry.get("weights", []), (shape[0] * shape[1],),
                           f"curve {i} coefficients").reshape(shape)
        bias = np.zeros(len(active))
        if entry.get("bias") is not None:
            bias = _numeric(entry["bias"], (len(active),), f"curve {i} bias")
        low = _numeric(entry["low"], (OUTPUTS,), f"curve {i} lower bounds")
        high = _numeric(entry["high"], (OUTPUTS,), f"curve {i} upper bounds")
        if np.any(low > high):
            raise PrimitiveSetError(f"Curve {i}: lower bound above upper bound")
        size = float(entry["size"])
        if not np.isfinite(size) or size <= 0:
            raise PrimitiveSetError(f"Curve {i}: size must be positive")
        curves.append(Curve(joints=np.asarray(joints, dtype=np.int64),
                            outputs=np.asarray(active, dtype=np.int64),
                            weights=weights, bias=bias, low=low, high=high, size=size,
                            hidden_weights=hidden_weights, hidden_bias=hidden_bias))
    explained = raw.get("explained_variance", 0.0)
    return curves, float(explained) if isinstance(explained, (int, float)) else 0.0
