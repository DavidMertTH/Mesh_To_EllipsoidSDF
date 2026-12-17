"""Authored rotational allowances calibrated to the shipped T-Pose skeleton.

The profile uses bind-local axes, not animation Euler channels or Unity muscle
axes. Equivalent rigs are matched by names and bind frames; axis permutations
and signs are transferred explicitly. These settings describe the joint viewer
and do not clamp skinning, animation or pose-corrective fitting.

Rigs with another naming scheme are matched through a *dialect* (a name map
onto the profile, used only when its marker bones are all present).  A bone
whose bind direction differs from the reference T-pose (an A-pose arm) is
matched after swinging the reference frame onto it, and its range is shifted
by that swing so the anatomical range stays the same.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
import re

import numpy as np

from joint_dof import joint_rotation_frames


PROFILE_PATH = Path(__file__).parent / "assets" / "joint_limits" / "t_pose.json"

# Swing between reference and bind direction that is compensated (degrees).
_MIN_SWING_DEG = 5.0
_MAX_SWING_DEG = 150.0
# Range given to a dialect bone whose axes match no profile frame.
_UNCERTAIN_RANGE_DEG = 20.0


def _bone_key(name: str) -> str:
    """Ignore exporter namespaces and harmless name separators."""
    return re.sub(r"[^a-z0-9]", "", str(name).rsplit(":", 1)[-1].lower())


@lru_cache(maxsize=1)
def _profile() -> dict:
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


def _sided(mapping: dict) -> dict:
    """Expand ``{"{s}_x": ("{S}Y", scale)}`` for both sides (``s``=Left/Right)."""
    out = {}
    for key, value in mapping.items():
        for side in ("Left", "Right"):
            target = None if value is None else (value[0].format(S=side), value[1])
            out[_bone_key(key.format(s=side))] = target
    return out


# A dialect maps bone keys to (profile entry, range scale); None locks the
# joint.  Several segments sharing one profile joint split its range.
_DIALECTS = (
    {
        # "Female Mannequin": Joint root, Pelvis + four spine segments, two neck
        # segments, twist helpers, a metacarpal before the three finger joints.
        "name": "Mannequin humanoid",
        "markers": ("Left_thigh", "Left_shin", "Right_thigh", "Right_shin",
                    "Spine3", "Neck1"),
        "map": {
            **{_bone_key(k): v for k, v in {
                "Joint": ("Hips", 1.0),
                "Pelvis": ("Spine", 0.5),
                "Spine": ("Spine", 0.75), "Spine1": ("Spine1", 0.75),
                "Spine2": ("Spine2", 0.75), "Spine3": ("Spine2", 0.75),
                "Neck": ("Neck", 0.5), "Neck1": ("Neck", 0.5),
                "Head": ("Head", 1.0), "Head_Tip": None,
                "jaw": None, "jaw_Tip": None,
            }.items()},
            **_sided({
                "{s}_Shoulder": ("{S}Shoulder", 1.0),
                "{s}_Arm": ("{S}Arm", 1.0), "{s}_Arm_middle": None,
                "{s}_ForeArm": ("{S}ForeArm", 1.0), "{s}_ForeArm_middie": None,
                "{s}_Hand": ("{S}Hand", 1.0),
                "{s}_HandThumb1": ("{S}HandThumb1", 1.0),
                "{s}_HandThumb2": ("{S}HandThumb2", 1.0),
                "{s}_HandThumb3": ("{S}HandThumb3", 1.0),
                "{s}_HandThumb_Tip": None,
                **{f"{{s}}_Hand{d}{k}": (None if k == 1 else (f"{{S}}Hand{d}{k - 1}", 1.0))
                   for d in ("Index", "Middle", "Ring", "Pinky") for k in (1, 2, 3, 4)},
                **{f"{{s}}_Hand{d}_Tip": None for d in ("Index", "Middle", "Ring", "Pinky")},
                "{s}_Pectoral": None,
                "{s}_thigh": ("{S}UpLeg", 1.0), "{s}_thigh1": None,
                "{s}_shin": ("{S}Leg", 1.0),
                "{s}_ankle": ("{S}Foot", 1.0),
                "{s}_toe": ("{S}ToeBase", 1.0), "{s}_toe_Tip": None,
                "{s}_Heel": None,
            }),
        },
        # Exporter leaf markers ("..._end") carry no skin: locked.
        "lock_suffixes": ("end",),
    },
)


def _resolve(names: dict, profile: dict):
    """``(dialect, {bone index: (entry or None, scale)}, {profile name: bone})``."""
    entries = {e["name"]: e for e in profile["bones"]}
    for dialect in _DIALECTS:
        if not all(_bone_key(m) in names for m in dialect["markers"]):
            continue
        plan, anchors = {}, {}
        for key, bone in names.items():
            if key in dialect["map"]:
                target = dialect["map"][key]
            elif any(key.endswith(s) for s in dialect.get("lock_suffixes", ())):
                target = None
            else:
                continue
            if target is None:
                plan[bone.index] = (None, 1.0)
                continue
            name, scale = target
            plan[bone.index] = (entries[name], float(scale))
            # Anchor = the bone standing for the profile joint (an unscaled
            # one when several segments share it).
            if name not in anchors or scale == 1.0:
                anchors[name] = bone
        return dialect, plan, anchors
    plan = {names[_bone_key(e["name"])].index: (e, 1.0)
            for e in profile["bones"] if _bone_key(e["name"]) in names}
    anchors = {e["name"]: names[_bone_key(e["name"])]
               for e in profile["bones"] if _bone_key(e["name"]) in names}
    return None, plan, anchors


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def apply_humanoid_joint_limits(skeleton, reference_world=None) -> int:
    """Initialize unedited joints on a T-Pose-equivalent rig; return count.

    Reference worlds must be bind transforms, even when a Unity snapshot is
    currently posed. Unrecognized rigs and uncertain axis matches stay as-is
    (in a dialect they get a small symmetric range instead of +-180 deg).
    """
    names = {}
    for bone in skeleton.bones:
        key = _bone_key(bone.name)
        if key in names:
            return 0  # Ambiguous names cannot safely identify fixed joints.
        names[key] = bone
    profile = _profile()
    dialect, plan, anchors = _resolve(names, profile)
    if not all(name in anchors for name in profile["required_bones"]):
        return 0
    if reference_world is None:
        reference_world = skeleton.compute_world_transforms(None)
    frames = joint_rotation_frames(reference_world)
    if len(frames) != skeleton.num_bones:
        raise ValueError("Joint-limit reference must match the skeleton")
    root = anchors[profile["reference_bone"]]
    # Anatomical directions come from the bind geometry, so a different root
    # axis convention or a globally rotated model does not change the limits.
    positions = np.asarray(reference_world, dtype=np.float64)[:, :3, 3]
    up = positions[anchors["Head"].index] - positions[root.index]
    lateral = (positions[anchors["LeftUpLeg"].index]
               - positions[anchors["RightUpLeg"].index])
    up_length = np.linalg.norm(up)
    if up_length < 1e-9:
        return 0
    up /= up_length
    lateral -= np.dot(lateral, up) * up
    lateral_length = np.linalg.norm(lateral)
    if lateral_length < 1e-9:
        return 0
    lateral /= lateral_length
    body_frame = np.column_stack((lateral, up, np.cross(lateral, up)))
    scale_ref = float(np.ptp(positions, axis=0).max()) or 1.0
    children: dict[int, list[int]] = {}
    for bone in skeleton.bones:
        if bone.parent_index >= 0:
            children.setdefault(bone.parent_index, []).append(bone.index)
    depth = {}
    for bone in skeleton.bones:
        d, parent = 0, bone.parent_index
        while parent >= 0 and d <= len(skeleton.bones):
            d, parent = d + 1, skeleton.bones[parent].parent_index
        depth[bone.index] = d
    # Swing applied to each matched bone (body frame); children start from
    # their parent's swing, so an A-pose shoulder does not shift the wrist.
    swing_of: dict[int, np.ndarray] = {}

    def _inherited(index: int) -> np.ndarray:
        parent = skeleton.bones[index].parent_index
        while parent >= 0:
            if parent in swing_of:
                return swing_of[parent]
            parent = skeleton.bones[parent].parent_index
        return np.eye(3)

    applied = 0
    for index in sorted(plan, key=lambda i: (depth[i], i)):
        entry, range_scale = plan[index]
        bone = skeleton.bones[index]
        dof = bone.joint_dof
        # Never overwrite settings already supplied or edited by the user.
        if not (np.all(dof.enabled) and np.all(dof.minimum == -180.0)
                and np.all(dof.maximum == 180.0)):
            continue
        if entry is None:                       # locked helper / end marker
            for axis in range(3):
                dof.set_axis(axis, False, 0.0, 0.0)
            applied += 1
            continue
        reference = np.asarray(entry["axes"], dtype=np.float64)
        target = body_frame.T @ frames[index]
        minimum = np.asarray(entry["minimum"], dtype=np.float64) * range_scale
        maximum = np.asarray(entry["maximum"], dtype=np.float64) * range_scale
        enabled = [bool(e) for e in entry["enabled"]]
        inherited = _inherited(index)
        # (frame, minimum, maximum, swing): the plain reference frame, the one
        # carried along by the parent's swing, and below the bone's own swing.
        candidates = [(reference, minimum, maximum, np.eye(3))]
        if not np.allclose(inherited, np.eye(3)):
            candidates.append((inherited @ reference, minimum, maximum, inherited))
        # Swing the reference frame onto this bone's bind direction (A-pose
        # arms) and shift the range by the bone's own part of the swing; used
        # only when it matches the bone's axes better than the other frames.
        kids = [c for c in children.get(index, [])
                if np.linalg.norm(positions[c] - positions[index]) > 1e-6 * scale_ref]
        if kids and any(enabled) and "direction" in entry:
            # Body-frame direction from the reference joint to its child.
            ref_dir = inherited @ np.asarray(entry["direction"], dtype=np.float64)
            ref_dir /= np.linalg.norm(ref_dir)
            # The child this bone points at: the one along one of its own
            # local axes (a hand also has the thumb, a spine end the shoulders).
            dirs = [(positions[c] - positions[index])
                    / np.linalg.norm(positions[c] - positions[index]) for c in kids]
            direction = body_frame.T @ max(
                dirs, key=lambda d: float(np.abs(frames[index].T @ d).max()))
            angle = float(np.arccos(np.clip(ref_dir @ direction, -1.0, 1.0)))
            if np.radians(_MIN_SWING_DEG) < angle < np.radians(_MAX_SWING_DEG):
                axis = np.cross(ref_dir, direction)
                axis /= np.linalg.norm(axis)
                own = _rotation(axis, angle)
                base = inherited @ reference
                # The bind sits this far along each reference axis; keep the
                # range anatomical (and containing the bind) on enabled axes.
                offset = np.where(enabled, np.degrees(angle) * (base.T @ axis), 0.0)
                candidates.append((own @ base,
                                   np.clip(minimum - offset, -180.0, 0.0),
                                   np.clip(maximum - offset, 0.0, 180.0),
                                   own @ inherited))

        def _match(frame):
            alignment = target.T @ frame
            assignment = max(permutations(range(3)), key=lambda axes: sum(
                abs(alignment[axes[source], source]) for source in range(3)))
            quality = min(abs(alignment[assignment[source], source]) for source in range(3))
            return quality, alignment, assignment

        matches = [(_match(c[0]), c) for c in candidates]
        (quality, alignment, assignment), (reference, minimum, maximum, swing) = max(
            matches, key=lambda m: m[0][0])
        # Do not silently interpret a substantially different joint orientation
        # as the authored hinge axis. Locked end markers need no axis matching.
        # A dialect rig's own bone roll may differ more from the reference.
        if any(enabled) and quality < (0.9 if dialect is None else 0.8):
            if dialect is not None:
                for axis in range(3):
                    dof.set_axis(axis, True, -_UNCERTAIN_RANGE_DEG, _UNCERTAIN_RANGE_DEG)
                applied += 1
            continue
        swing_of[index] = swing
        for source, axis in enumerate(assignment):
            low, high = float(minimum[source]), float(maximum[source])
            if alignment[axis, source] < 0.0:
                low, high = -high, -low
            dof.set_axis(axis, enabled[source], low, high)
        applied += 1
    if applied:
        skeleton.joint_limit_profile = (profile["name"] if dialect is None
                                        else f"{profile['name']} ({dialect['name']})")
    return applied
