"""Save and open a primitive set: bone-local primitives plus their joint curves.

A primitive set is one self-contained JSON file:

* ``bones``: the skeleton the primitives belong to (names, hierarchy, bind
  matrices and the rotations the curves are measured against);
* ``ellipsoids``: the fitted base primitives in bone-local space, with the same
  fields as the Unity export (protocol v4), so older importers can read them;
* ``curves``: one joint function per primitive (the quaternion polynomial of
  ``morph_function.JointFunctionModel``), or ``null`` when no curves exist.
  Model ``joint_quaternion_mlp`` adds a tanh layer per function
  (``hidden_weights``, ``hidden_bias``): ``delta = tanh(x·A + b)·W + bias``.
  It has its own model name, so readers without that layer refuse the file
  instead of evaluating only part of it.

The curves need no morph keys at runtime, so a set is about 1 MB instead of
the 40-60 MB of a morph fit with all pose keys.  Unity's ``EllipSDFPrimitiveSet``
component reads the same file, places the primitives on the skinned mesh and
evaluates the curves from the live joint rotations.

Matrices are row-major 4x4 lists.  Quaternions are ``[x, y, z, w]``.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bone_ellipsoid_mapper import BoneLocalEllipsoids
from morph_function import FEATURES_PER_JOINT, OUTPUTS, JointFunctionModel
from native_morph import _pose_rotations, _unit_quaternions
from native_morph_io import _canonical_name, _geometry_digest
from pose_correctives import PoseCorrectiveLibrary
from rig_ingest import attachment_entry_fields, sphere_name
from skeleton import Pose

FORMAT = "ellipsdf-primitive-set"
FORMAT_VERSION = 1
ENTRY_PROTOCOL = 4          # per-primitive fields of ellipsoid_exporter / EllipsoidImporter
CURVE_MODEL = "joint_quaternion_polynomial"
CURVE_MODEL_VERSION = 2          # 2: per-output constant term "bias"
CURVE_MODEL_MLP = "joint_quaternion_mlp"
CURVE_MODEL_MLP_VERSION = 1
FEATURE_NAMES = ("x", "y", "z", "w-1", "x*x", "y*y", "z*z", "x*y", "x*z", "y*z",
                 "x^3", "y^3", "z^3")
OUTPUT_NAMES = ("center_x/size", "center_y/size", "center_z/size",
                "log_radius_x", "log_radius_y", "log_radius_z",
                "rotation_log_x", "rotation_log_y", "rotation_log_z",
                "log_exponent_1", "log_exponent_2")
COORDINATE_SYSTEMS = ("right_hand_y_up", "unity_world")
UNITY_LIVE_MESH_NAME = "Unity (live)"

DEFAULT_PRIMITIVE_SET_DIR = Path(__file__).parent / "primitive_sets"
FILE_FILTER = "EllipSDF primitive sets (*.json);;All files (*)"
OPEN_FILE_FILTER = "EllipSDF primitive sets (*.json *.ellipsdf);;All files (*)"


@dataclass
class PrimitiveSet:
    """A loaded primitive set, remapped onto the current skeleton."""

    base: BoneLocalEllipsoids
    base_pose: Pose | None
    curves: JointFunctionModel | None
    library: PoseCorrectiveLibrary
    coordinate_system: str = "right_hand_y_up"
    mesh_name: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return self.base.num_ellipsoids


def default_primitive_set_path(mesh_name, directory=None) -> Path:
    stem = Path(str(mesh_name or "")).stem or "model"
    stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem) or "model"
    return Path(directory or DEFAULT_PRIMITIVE_SET_DIR) / f"{stem}_primitive_set.json"


def coordinate_system_for(rigged) -> str:
    """Rigs posted by the Unity connector live in Unity's left-handed world."""
    return "unity_world" if getattr(rigged, "mesh_name", "") == UNITY_LIVE_MESH_NAME else "right_hand_y_up"


# ── numbers ─────────────────────────────────────────────────────────────────

def _floats(values, digits=9):
    """Finite floats with float32 round-trip precision (9 significant digits)."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError("Primitive set values must be finite")
    return [float(f"{v:.{digits}g}") for v in array]


def _matrix(values):
    return _floats(np.asarray(values, dtype=np.float64).reshape(4, 4))


def _dump(value, indent=0):
    """Indented JSON whose numeric lists stay on one line (≈1 MB, still readable)."""
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(str(k), ensure_ascii=False)}: {_dump(v, indent + 1)}"
                 for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if all(isinstance(v, (int, float, str, bool)) or v is None for v in value):
            return json.dumps(list(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return "[\n" + ",\n".join(inner + _dump(v, indent + 1) for v in value) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


# ── save ────────────────────────────────────────────────────────────────────

def primitive_set_to_json(rigged, base: BoneLocalEllipsoids, *, base_pose: Pose | None = None,
                          curves: JointFunctionModel | None = None,
                          coordinate_system: str | None = None) -> dict:
    """Serialize *base* (and optional *curves*) for *rigged*'s skeleton."""
    skeleton = rigged.skeleton
    if base is None or base.num_ellipsoids < 1:
        raise ValueError("There are no primitives to save")
    if curves is not None and curves._base.num_ellipsoids != base.num_ellipsoids:
        raise ValueError("The curves belong to another primitive population")
    coordinate_system = coordinate_system or coordinate_system_for(rigged)
    if coordinate_system not in COORDINATE_SYSTEMS:
        raise ValueError(f"Unsupported coordinate system: {coordinate_system!r}")
    count, bones = base.num_ellipsoids, skeleton.num_bones
    assignments = np.asarray(base.bone_assignments, dtype=np.int64)
    if assignments.shape != (count,) or np.any(assignments < 0) or np.any(assignments >= bones):
        raise ValueError("A primitive refers to a missing bone")
    if len({bone.name for bone in skeleton.bones}) != bones:
        raise ValueError("Saving a primitive set requires unique bone names")

    world = skeleton.compute_world_transforms(None)
    bind_rotations = _pose_rotations(skeleton, None)
    if curves is not None:
        curve_base = _unit_quaternions(np.asarray(curves._bind_inverse) * [-1, -1, -1, 1])
    else:
        curve_base = _pose_rotations(skeleton, base_pose)
    custom_base = base_pose is not None and bool(base_pose.bone_locals)
    bone_entries = []
    for index, bone in enumerate(skeleton.bones):
        entry = {
            "index": index,
            "name": bone.name,
            "parent_index": int(bone.parent_index),
            "parent": skeleton.bones[bone.parent_index].name if bone.parent_index >= 0 else None,
            "bind_local": _matrix(bone.local_bind_transform),
            "bind_world": _matrix(world[index]),
            "bind_local_rotation": _floats(bind_rotations[index]),
            "curve_base_rotation": _floats(curve_base[index]),
        }
        if custom_base:
            entry["base_local"] = _matrix(base_pose.bone_locals.get(index, bone.local_bind_transform))
        bone_entries.append(entry)

    primitive_type = str(getattr(base, "primitive_type", "ellipsoid") or "ellipsoid")
    exponents = (np.ones((count, 2)) if base.shape_exponents is None
                 else np.asarray(base.shape_exponents, dtype=np.float64).reshape(count, 2))
    per_bone = {}
    entries = []
    for i in range(count):
        bone_name = skeleton.bones[int(assignments[i])].name
        local_index = per_bone.get(bone_name, 0)
        per_bone[bone_name] = local_index + 1
        entries.append({
            "id": i,
            "name": sphere_name(bone_name, local_index),
            "bone": bone_name,
            "bone_index": int(assignments[i]),
            "primitive_type": primitive_type,
            "shape_exponents": _floats(exponents[i]),
            "local_center": _floats(base.local_centers[i]),
            "radii": _floats(base.local_radii[i]),
            "local_rotation": _floats(_unit_quaternions(base.local_rotations[i])),
            **attachment_entry_fields(base, i, skeleton),
        })

    data = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "version": ENTRY_PROTOCOL,
        "generator": "EllipSDF Mesh_To_EllipsoidSDF",
        "saved_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "coordinate_system": coordinate_system,
        "quaternion_convention": "xyzw",
        "matrix_layout": "row_major_4x4",
        "primitive_type": primitive_type,
        "count": count,
        "model": {
            "mesh_name": str(getattr(rigged, "mesh_name", "") or ""),
            "vertex_count": int(len(rigged.vertices)),
            "face_count": int(len(rigged.faces)),
            "geometry_digest": _geometry_digest(rigged),
        },
        "base_pose": "custom" if custom_base else "bind",
        "bones": bone_entries,
        "ellipsoids": entries,
        "curves": None if curves is None else _curves_to_json(curves, skeleton),
    }
    return data


def _curves_to_json(model: JointFunctionModel, skeleton) -> dict:
    functions = []
    hidden_layers = getattr(model, "_hidden", None) or [None] * len(model.contexts)
    for i, (joints, active, weights) in enumerate(zip(model.contexts, model._outputs, model._weights)):
        joints = [int(j) for j in joints]
        active = [int(o) for o in np.asarray(active, dtype=np.int64).reshape(-1)]
        weights = np.asarray(weights, dtype=np.float64)
        hidden = hidden_layers[i]
        rows = len(joints) * FEATURES_PER_JOINT
        if hidden is not None:
            first, offset = np.asarray(hidden[0], np.float64), np.asarray(hidden[1], np.float64)
            if first.shape != (rows, len(offset)) or weights.shape != (len(offset), len(active)):
                raise ValueError(f"Curve {i} has inconsistent network weights")
        elif weights.shape != (rows, len(active)):
            raise ValueError(f"Curve {i} has inconsistent coefficients")
        entry = {
            "id": i,
            "joints": joints,
            "joint_names": [skeleton.bones[j].name for j in joints],
            "outputs": active,
        }
        if hidden is not None:
            # Row-major (len(joints) * 13) x hidden units; "weights" is then hidden units x outputs.
            entry["hidden_weights"] = _floats(first)
            entry["hidden_bias"] = _floats(offset)
        entry.update({
            # Row-major (len(joints) * 13) x len(outputs); feature rows per joint in order.
            "weights": _floats(weights),
            # Constant term per listed output, added before clamping (version 2).
            "bias": _floats(np.asarray(getattr(model, "_bias", np.zeros((len(model.contexts), OUTPUTS))))[i, active]),
            "low": _floats(model._low[i]),
            "high": _floats(model._high[i]),
            "size": float(f"{float(model._size[i]):.9g}"),
        })
        functions.append(entry)
    neural = any(h is not None for h in hidden_layers)
    header = ({"model": CURVE_MODEL_MLP, "model_version": CURVE_MODEL_MLP_VERSION,
               "hidden_units": int(model.hidden_units), "activation": "tanh",
               "evaluation": ("x = features of the listed joints; for functions with hidden_weights "
                              "x = tanh(x * hidden_weights + hidden_bias); "
                              "delta[outputs] = x * weights + bias; clamp delta to [low, high]")}
              if neural else {"model": CURVE_MODEL, "model_version": CURVE_MODEL_VERSION})
    hidden_count = sum(np.asarray(h[0]).size + np.asarray(h[1]).size for h in hidden_layers if h is not None)
    return {
        **header,
        "features_per_joint": FEATURES_PER_JOINT,
        "feature_names": list(FEATURE_NAMES),
        "outputs": OUTPUTS,
        "output_names": list(OUTPUT_NAMES),
        "joint_input": ("q = inverse(curve_base_rotation) * current local joint rotation, "
                        "canonical w >= 0; features of q"),
        "sample_count": int(getattr(model, "sample_count", 0)),
        "coefficient_count": int(getattr(model, "coefficient_count", 0)
                                 or sum(np.asarray(w).size for w in model._weights) + hidden_count),
        "explained_variance": float(f"{float(getattr(model, 'explained_variance', 0.0)):.6g}"),
        "functions": functions,
    }


def save_primitive_set(path, rigged, base: BoneLocalEllipsoids, *, base_pose: Pose | None = None,
                       curves: JointFunctionModel | None = None,
                       coordinate_system: str | None = None) -> Path:
    """Validate, then write atomically; an existing file is only replaced on success."""
    data = primitive_set_to_json(rigged, base, base_pose=base_pose, curves=curves,
                                 coordinate_system=coordinate_system)
    primitive_set_from_json(rigged, data)          # the file must reopen before it is written
    return write_text_atomic(path, _dump(data) + "\n")


def write_text_atomic(path, text: str) -> Path:
    """Write *text* to *path*; an existing file is only replaced on success."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent,
                                         prefix=f".{out.name}.", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, out)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return out


# ── open ────────────────────────────────────────────────────────────────────

def load_primitive_set(rigged, path) -> PrimitiveSet:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Not a JSON file: {exc}") from exc
    return primitive_set_from_json(rigged, data)


def primitive_set_from_json(rigged, data) -> PrimitiveSet:
    """Validate completely and remap onto *rigged*; never mutates the rig."""
    try:
        return _primitive_set_from_json(rigged, data)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Malformed primitive set: {exc}") from exc


def _numeric(values, shape, label):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {label}: expected finite values of shape {shape}")
    return array


def _integer(value, label):
    if type(value) is not int:
        raise ValueError(f"Invalid {label}: expected an integer")
    return value


def _objects(value, label):
    if not isinstance(value, list) or any(not isinstance(e, dict) for e in value):
        raise ValueError(f"Invalid {label}: expected a list of objects")
    return value


def _primitive_set_from_json(rigged, data) -> PrimitiveSet:
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Select an EllipSDF primitive set (.json saved with 'Save primitive set')")
    version = data.get("format_version")
    if type(version) is not int or not 1 <= version <= FORMAT_VERSION:
        raise ValueError(f"Unsupported primitive set version {version!r}; update the app")
    if data.get("quaternion_convention", "xyzw") != "xyzw":
        raise ValueError("Primitive set rotations must use xyzw quaternions")
    coordinate_system = data.get("coordinate_system", "right_hand_y_up")
    if coordinate_system not in COORDINATE_SYSTEMS:
        raise ValueError(f"Unsupported coordinate system: {coordinate_system!r}")
    skeleton = rigged.skeleton
    exact = {bone.name: i for i, bone in enumerate(skeleton.bones)}
    if len(exact) != skeleton.num_bones or not exact:
        raise ValueError("Opening a primitive set requires unique skeleton bone names")
    short = {}
    for name, index in exact.items():
        short.setdefault(_canonical_name(name), []).append(index)

    def bone_index(name):
        if not isinstance(name, str) or not name:
            raise ValueError("Bone names must be nonempty strings")
        if name in exact:
            return exact[name]
        matches = short.get(_canonical_name(name), [])
        if len(matches) != 1:
            raise ValueError(f"The loaded rig has no bone {name!r}; this set belongs to another skeleton")
        return matches[0]

    # Skeleton: same bones, hierarchy and bind transforms (bone-local values depend on them).
    bones = _objects(data.get("bones"), "bones")
    if len(bones) != skeleton.num_bones:
        raise ValueError(f"The set has {len(bones)} bones, the loaded rig {skeleton.num_bones}; "
                         "this set belongs to another skeleton")
    file_to_rig = {}
    for ordinal, entry in enumerate(bones):
        file_index = _integer(entry.get("index", ordinal), "bone index")
        if file_index in file_to_rig:
            raise ValueError("Duplicate bone index in the primitive set")
        file_to_rig[file_index] = bone_index(entry["name"])
    if sorted(file_to_rig.values()) != list(range(skeleton.num_bones)):
        raise ValueError("The set's bones do not map one-to-one onto the loaded rig")
    for entry in bones:
        index = bone_index(entry["name"])
        parent = entry.get("parent")
        expected = bone_index(parent) if parent is not None else -1
        if expected != skeleton.bones[index].parent_index:
            raise ValueError(f"Bone hierarchy differs at {entry['name']!r}; this set belongs to another skeleton")
        saved = _numeric(entry["bind_local"], (16,), "bind transform").reshape(4, 4)
        current = np.asarray(skeleton.bones[index].local_bind_transform, dtype=np.float64)
        tolerance = 1e-5 * max(1.0, float(np.abs(current).max()))
        if not np.allclose(saved, current, rtol=1e-5, atol=tolerance):
            raise ValueError(f"Bind pose differs at {entry['name']!r} (another model or model scale); "
                             "load the model the set was saved from")

    def remap_bone(value, label):
        index = _integer(value, label)
        if index not in file_to_rig:
            raise ValueError(f"{label} refers to a missing bone")
        return file_to_rig[index]

    # Primitives, ordered by their stable ids.
    entries = _objects(data.get("ellipsoids"), "primitives")
    count = len(entries)
    if count < 1 or _integer(data.get("count", count), "primitive count") != count:
        raise ValueError("The primitive set contains no primitives")
    ids = [_integer(e.get("id", i), "primitive id") for i, e in enumerate(entries)]
    if sorted(ids) != list(range(count)):
        raise ValueError("Primitive ids must be complete and unique")
    entries = [entries[ids.index(i)] for i in range(count)]
    primitive_type = str(data.get("primitive_type", "ellipsoid")).strip().lower()
    if primitive_type not in ("ellipsoid", "superquadric"):
        raise ValueError(f"Unsupported primitive type {primitive_type!r}")
    if any(str(e.get("primitive_type", primitive_type)).strip().lower() != primitive_type for e in entries):
        raise ValueError("Mixed primitive types are not supported in one set")
    assignments = np.array([bone_index(e["bone"]) if isinstance(e.get("bone"), str)
                            else remap_bone(e["bone_index"], "primitive bone") for e in entries], np.int32)
    centers = _numeric([e["local_center"] for e in entries], (count, 3), "primitive centers")
    radii = _numeric([e["radii"] for e in entries], (count, 3), "primitive radii")
    if np.any(radii <= 0):
        raise ValueError("Primitive radii must be positive")
    rotations = _unit_quaternions(_numeric([e["local_rotation"] for e in entries], (count, 4),
                                           "primitive rotations"))
    exponents = _numeric([e.get("shape_exponents", [1, 1]) for e in entries], (count, 2),
                         "shape exponents")
    if primitive_type == "superquadric" and (np.any(exponents < .1) or np.any(exponents > 2)):
        raise ValueError("Superquadric exponents must be inside [0.1, 2]")
    attachments = []
    for i, entry in enumerate(entries):
        names, joints, weights = (entry.get("attachment_bones"), entry.get("attachment_bone_indices"),
                                  entry.get("attachment_weights"))
        if weights is None:
            attachments.append(([int(assignments[i])], [1.0]))
            continue
        if names is not None:
            if not isinstance(names, list):
                raise ValueError("Attachment bone names must be a list")
            joints = [bone_index(n) for n in names]
        elif joints is not None:
            joints = [remap_bone(j, "attachment") for j in joints]
        if joints is None or len(joints) != len(weights) or not len(joints):
            raise ValueError("Attachment arrays do not match")
        w = _numeric(weights, (len(joints),), "attachment weights")
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Invalid attachment weights")
        attachments.append((joints, w / w.sum()))
    stride = max(len(j) for j, _w in attachments)
    attachment_joints = np.repeat(assignments[:, None], stride, axis=1).astype(np.int32)
    attachment_weights = np.zeros((count, stride), dtype=np.float32)
    for i, (joints, weights) in enumerate(attachments):
        attachment_joints[i, :len(joints)] = joints
        attachment_weights[i, :len(weights)] = weights
    base = BoneLocalEllipsoids(
        local_centers=centers.astype(np.float32), local_radii=radii.astype(np.float32),
        local_rotations=rotations.astype(np.float32), bone_assignments=assignments,
        attachment_joints=attachment_joints, attachment_weights=attachment_weights,
        primitive_type=primitive_type,
        shape_exponents=(exponents.astype(np.float32) if primitive_type == "superquadric" else None))

    # The pose the curves are relative to.
    base_pose = None
    if data.get("base_pose", "bind") == "custom":
        locals_ = {}
        for entry in bones:
            locals_[bone_index(entry["name"])] = _numeric(entry["base_local"], (16,), "base pose").reshape(4, 4)
        base_pose = Pose(name="Primitive-set base", bone_locals=locals_)
    elif data.get("base_pose", "bind") != "bind":
        raise ValueError("Unknown base pose kind")

    library = PoseCorrectiveLibrary(base=base, keys=[], base_pose=base_pose or Pose.t_pose())
    curves = None
    if data.get("curves") is not None:
        curves = _curves_from_json(skeleton, library, data["curves"], remap_bone, bone_index)

    warnings = []
    model = data.get("model") if isinstance(data.get("model"), dict) else {}
    digest = model.get("geometry_digest")
    if digest and digest != _geometry_digest(rigged):
        warnings.append("The mesh differs from the one the set was saved with (same skeleton).")
    return PrimitiveSet(base=base, base_pose=library.base_pose, curves=curves, library=library,
                        coordinate_system=coordinate_system,
                        mesh_name=str(model.get("mesh_name", "") or ""), warnings=warnings)


def _curves_from_json(skeleton, library, curves, remap_bone, bone_index) -> JointFunctionModel:
    known = {CURVE_MODEL: CURVE_MODEL_VERSION, CURVE_MODEL_MLP: CURVE_MODEL_MLP_VERSION}
    if not isinstance(curves, dict) or curves.get("model") not in known:
        raise ValueError("Unsupported curve model in the primitive set")
    neural = curves["model"] == CURVE_MODEL_MLP
    model_version = curves.get("model_version", 1)
    if type(model_version) is not int or not 1 <= model_version <= known[curves["model"]]:
        raise ValueError("Unsupported curve model version; update the app")
    if curves.get("features_per_joint", FEATURES_PER_JOINT) != FEATURES_PER_JOINT \
            or curves.get("outputs", OUTPUTS) != OUTPUTS:
        raise ValueError("Curve feature layout does not match this app")
    base = library.base
    count = base.num_ellipsoids
    functions = _objects(curves.get("functions"), "curves")
    ids = [_integer(f.get("id", i), "curve id") for i, f in enumerate(functions)]
    if len(functions) != count or sorted(ids) != list(range(count)):
        raise ValueError("There must be exactly one curve per primitive")
    contexts, outputs, weights, hidden = [], [], [], []
    low, high, size = np.zeros((count, OUTPUTS)), np.zeros((count, OUTPUTS)), np.zeros(count)
    bias = np.zeros((count, OUTPUTS))
    for i in range(count):
        entry = functions[ids.index(i)]
        names = entry.get("joint_names")
        raw = entry.get("joints", [])
        if not isinstance(raw, list):
            raise ValueError(f"Curve {i}: joints must be a list")
        joints = ([bone_index(n) for n in names] if isinstance(names, list) and len(names) == len(raw)
                  else [remap_bone(j, f"Curve {i} joint") for j in raw])
        if len(set(joints)) != len(joints):
            raise ValueError(f"Curve {i}: duplicate input joints")
        active = entry.get("outputs", [])
        if (not isinstance(active, list) or any(type(o) is not int for o in active)
                or len(set(active)) != len(active) or any(not 0 <= o < OUTPUTS for o in active)):
            raise ValueError(f"Curve {i}: invalid output list")
        shape = (len(joints) * FEATURES_PER_JOINT, len(active))
        layer = None
        if neural and entry.get("hidden_bias") is not None:
            raw_offset = entry["hidden_bias"]
            units = len(raw_offset) if isinstance(raw_offset, list) else 0
            if units < 1:
                raise ValueError(f"Curve {i}: hidden_bias must be a non-empty list")
            offset = _numeric(raw_offset, (units,), f"curve {i} hidden bias")
            first = _numeric(entry.get("hidden_weights", []), (shape[0] * units,), f"curve {i} hidden weights")
            layer = (first.reshape(shape[0], units), offset)
            shape = (units, len(active))
        hidden.append(layer)
        matrix = _numeric(entry.get("weights", []), (shape[0] * shape[1],), f"curve {i} coefficients")
        if entry.get("bias") is not None:
            bias[i, active] = _numeric(entry["bias"], (len(active),), f"curve {i} bias")
        low[i] = _numeric(entry["low"], (OUTPUTS,), f"curve {i} lower bounds")
        high[i] = _numeric(entry["high"], (OUTPUTS,), f"curve {i} upper bounds")
        if np.any(low[i] > high[i]):
            raise ValueError(f"Curve {i}: lower bound above upper bound")
        size[i] = float(entry["size"])
        if not np.isfinite(size[i]) or size[i] <= 0:
            raise ValueError(f"Curve {i}: size must be positive")
        # Joints are stored in the saved skeleton's order; keep the evaluation order.
        contexts.append(joints)
        outputs.append(np.asarray(active, dtype=np.int64))
        weights.append(matrix.reshape(shape))
    model = _function_model_from_state(skeleton, library, contexts, outputs, weights, low, high, size, bias,
                                       hidden=hidden if neural else None)
    model.sample_count = int(curves.get("sample_count", 0) or 0)
    explained = curves.get("explained_variance", 0.0)
    model.explained_variance = float(explained) if isinstance(explained, (int, float)) else 0.0
    model.evaluate(library.base_pose)                # smoke test of the complete runtime
    return model


def _function_model_from_state(skeleton, library, contexts, outputs, weights, low, high, size, bias=None,
                               hidden=None):
    """A ``JointFunctionModel`` with stored coefficients, without refitting.

    *hidden*: per primitive ``None`` (polynomial) or its tanh layer ``(A, b)``.
    """
    base = library.base
    count = base.num_ellipsoids
    model = JointFunctionModel.__new__(JointFunctionModel)
    model.skeleton, model.library = skeleton, library
    model._base = base
    model._size = np.asarray(size, dtype=np.float64)
    model._base_q = _unit_quaternions(base.local_rotations)
    model._base_log_radii = np.log(np.asarray(base.local_radii, dtype=np.float64))
    exponents = (np.ones((count, 2)) if base.shape_exponents is None
                 else np.asarray(base.shape_exponents, dtype=np.float64))
    model._base_log_exponents = np.log(np.clip(exponents, .1, 2))
    model._bind_inverse = _unit_quaternions(_pose_rotations(skeleton, library.base_pose)) * [-1, -1, -1, 1]
    model.contexts, model._outputs, model._weights = contexts, outputs, weights
    model._hidden = list(hidden) if hidden is not None else [None] * count
    model._low, model._high = np.asarray(low, np.float64), np.asarray(high, np.float64)
    model._bias = np.zeros((count, OUTPUTS)) if bias is None else np.asarray(bias, np.float64)
    model.disabled = np.zeros(count, dtype=bool)
    model.gated_outputs, model.fitted_outputs = 0, 0
    model.sample_count = 0
    # A loaded set has no training keys; inspection views see an empty training set.
    model.key_indices = []
    model._train_logs = np.zeros((0, skeleton.num_bones, 3))
    model._train_targets = np.zeros((0, count, OUTPUTS))
    model.coefficient_count = int(sum(w.size for w in weights) + sum(len(a) for a in outputs)
                                  + sum(h[0].size + h[1].size for h in model._hidden if h is not None))
    model.explained_variance = 0.0
    model.fit_seconds = 0.0
    return model
