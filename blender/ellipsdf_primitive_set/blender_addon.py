"""Blender side: objects, superquadric shape, animation handlers, bake, UI.

One imported set is one collection with the ``ellipsdf`` settings below and
one object per primitive.  The objects are children of the armature object,
so their location/rotation/scale are in armature space; a Geometry Nodes
modifier turns a unit superquadric with the primitive's exponents into the
shape and the object scale gives the radii.

While *Follow Animation* is on, ``frame_change_post`` and
``depsgraph_update_post`` re-evaluate the set from the evaluated armature
pose (actions, NLA, constraints, drivers and hand posing all count).  *Bake*
writes the same values as keyframes and switches following off, for renders
and exports that should not depend on the add-on.

The material comes from an object-linked material slot (one material per
set, editable like any other).  A set can also own its animation: the action
then plays through one NLA strip on the armature, shifted by the set's time
offset, so duplicated figures can show different moments of one animation.
*Load Animation* takes the action out of an FBX (e.g. a Mixamo download) and
renames its bone channels to the armature's bone names.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix

from . import figure_data as fd
from . import primitive_runtime as rt
from . import recording_data as rd
from . import primitive_colors as pc
from .primitive_set_data import PrimitiveSetError, canonical_bone_name, load_primitive_set_text

NODE_GROUP = "EllipSDF Superquadric"
NODE_GROUP_VERSION = 2              # 1 set the material inside the group; 2 leaves it to the material slot
NLA_TRACK = "EllipSDF Animation"
_BONE_PATH = re.compile(r'pose\.bones\["(.+?)"\](.*)')
SPHERE_NODE = "EllipSDF UV Sphere"
MATERIAL = "EllipSDF Primitive"
BASE_MESH = "EllipSDF Primitive Base"
MODIFIER = "EllipSDF Shape"
EXPONENT_SOCKETS = ("Exponent 1", "Exponent 2")
AUTO_ARMATURE = "__AUTO__"

CONVERSION_ITEMS = [
    ("AUTO", "Auto", "Measure from the skeleton whether the file must be mirrored (Unity files are left-handed)"),
    ("MIRROR_X", "Mirror X", "The file is left-handed (saved in Unity space)"),
    ("NONE", "None", "The file is right-handed (saved by the EllipSDF app)"),
]

# Bindings per set collection (session_uid -> (key, Binding)); pure NumPy, no Blender pointers.
_bindings: dict[int, tuple[tuple, rt.Binding]] = {}
_errors: dict[int, str] = {}
_updating = False


# ── settings ────────────────────────────────────────────────────────────────

def _settings_changed(self, context):
    collection = self.id_data
    _bindings.pop(collection.session_uid, None)
    _errors.pop(collection.session_uid, None)
    if self.is_set and self.live and context is not None and context.scene is not None:
        try:
            update_set(collection, context.evaluated_depsgraph_get())
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            _errors[collection.session_uid] = str(exc)


def _material_changed(self, context):
    if self.is_set:
        assign_material(self.id_data)


def _animation_changed(self, context):
    collection = self.id_data
    if not self.is_set:
        return
    scene = context.scene if context is not None else None
    try:
        apply_animation(collection, scene)
        if self.live and scene is not None:
            update_set(collection, context.evaluated_depsgraph_get())
    except Exception as exc:  # noqa: BLE001 - shown in the panel
        _errors[collection.session_uid] = str(exc)


def _armature_poll(self, obj):
    return obj.type == 'ARMATURE'


def _resolution_changed(self, context):
    group = bpy.data.node_groups.get(NODE_GROUP)
    if group is not None:
        set_resolution(group, self.ellipsdf_resolution)


class EllipSDFSetSettings(bpy.types.PropertyGroup):
    is_set: BoolProperty(default=False, options={'HIDDEN'})
    armature: PointerProperty(name="Armature", type=bpy.types.Object, poll=_armature_poll,
                              update=_settings_changed,
                              description="Armature the primitives follow")
    source: PointerProperty(name="Source", type=bpy.types.Text,
                            description="The primitive set JSON, stored in the .blend")
    filepath: StringProperty(name="File", subtype='FILE_PATH',
                             description="File the set was imported from (used by Reload)")
    live: BoolProperty(name="Follow Animation", default=True, update=_settings_changed,
                       description="Re-evaluate the primitives on every frame and pose change")
    apply_curves: BoolProperty(name="Joint Curves", default=True, update=_settings_changed,
                               description="Reshape the primitives from the joint rotations "
                                           "(centre, radii, rotation and exponents)")
    smooth_attachments: BoolProperty(name="Smooth Attachments", default=True, update=_settings_changed,
                                     description="Blend multi-bone primitives between their attachment "
                                                 "bones like skinned vertices; off: follow only the own bone")
    conversion: EnumProperty(name="Handedness", items=CONVERSION_ITEMS, default="AUTO",
                             update=_settings_changed)
    material: PointerProperty(name="Material", type=bpy.types.Material, update=_material_changed,
                              description="Material of all primitives of this set (select a primitive "
                                          "to edit it in the Material tab or the Shader Editor)")
    action: PointerProperty(name="Animation", type=bpy.types.Action, update=_animation_changed,
                            description="Animation of this figure; plays as an NLA strip on the armature, "
                                        "shifted by the time offset (empty: the armature's own animation)")
    time_offset: IntProperty(name="Time Offset", default=0, update=_animation_changed,
                             description="Frames this figure runs ahead of the timeline")
    loop: BoolProperty(name="Loop", default=True, update=_animation_changed,
                       description="Repeat the animation, so every time offset stays in motion")
    summary: StringProperty(options={'HIDDEN'})
    report: StringProperty(options={'HIDDEN'})


# ── shape: Geometry Nodes superquadric ─────────────────────────────────────

def set_resolution(group, segments):
    node = group.nodes.get(SPHERE_NODE)
    if node is not None:
        node.inputs["Segments"].default_value = int(segments)
        node.inputs["Rings"].default_value = max(3, int(segments) // 2)


def ensure_node_group(segments=24):
    """Unit superquadric ``(|x|^(2/e2) + |y|^(2/e2))^(e2/e1) + |z|^(2/e1) = 1`` (radii from the object scale)."""
    group = bpy.data.node_groups.get(NODE_GROUP)
    if group is not None and group.bl_idname == 'GeometryNodeTree':
        if group.get("ellipsdf_version") == NODE_GROUP_VERSION:
            return group
        if group.get("ellipsdf_version") == 1:
            migrate_node_group(group)       # in place: keeps the sockets the modifiers store values under
            return group
    if group is None or group.bl_idname != 'GeometryNodeTree':
        group = bpy.data.node_groups.new(NODE_GROUP, 'GeometryNodeTree')
    group.nodes.clear()
    group.interface.clear()
    group["ellipsdf_version"] = NODE_GROUP_VERSION
    interface = group.interface
    interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    for name in EXPONENT_SOCKETS:
        socket = interface.new_socket(name, in_out='INPUT', socket_type='NodeSocketFloat')
        socket.default_value, socket.min_value, socket.max_value = 1.0, 0.1, 2.0
    interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    nodes, links = group.nodes, group.links
    group_in = nodes.new('NodeGroupInput')
    group_out = nodes.new('NodeGroupOutput')
    e1, e2 = group_in.outputs[EXPONENT_SOCKETS[0]], group_in.outputs[EXPONENT_SOCKETS[1]]
    sphere = nodes.new('GeometryNodeMeshUVSphere')
    sphere.name = sphere.label = SPHERE_NODE
    sphere.inputs["Radius"].default_value = 1.0
    set_resolution(group, segments)

    position = nodes.new('GeometryNodeInputPosition')
    split = nodes.new('ShaderNodeSeparateXYZ')
    links.new(position.outputs[0], split.inputs[0])
    x, y, z = split.outputs[0], split.outputs[1], split.outputs[2]
    planar = nodes.new('ShaderNodeCombineXYZ')
    links.new(x, planar.inputs[0])
    links.new(y, planar.inputs[1])
    length = nodes.new('ShaderNodeVectorMath')
    length.operation = 'LENGTH'
    links.new(planar.outputs[0], length.inputs[0])
    cos_eta = length.outputs["Value"]

    def math(operation, a, b=None):
        node = nodes.new('ShaderNodeMath')
        node.operation = operation
        links.new(a, node.inputs[0])
        if b is not None:
            links.new(b, node.inputs[1])
        return node.outputs[0]

    def signed_power(value, exponent):
        return math('MULTIPLY', math('SIGN', value), math('POWER', math('ABSOLUTE', value), exponent))

    # Parametric form on the unit sphere: eta = latitude, omega = longitude
    # (Math DIVIDE returns 0 at the poles, where cos(eta) = 0).
    ring = math('POWER', cos_eta, e1)
    out_x = math('MULTIPLY', ring, signed_power(math('DIVIDE', x, cos_eta), e2))
    out_y = math('MULTIPLY', ring, signed_power(math('DIVIDE', y, cos_eta), e2))
    out_z = signed_power(z, e1)
    combine = nodes.new('ShaderNodeCombineXYZ')
    links.new(out_x, combine.inputs[0])
    links.new(out_y, combine.inputs[1])
    links.new(out_z, combine.inputs[2])

    set_position = nodes.new('GeometryNodeSetPosition')
    links.new(sphere.outputs["Mesh"], set_position.inputs["Geometry"])
    links.new(combine.outputs[0], set_position.inputs["Position"])
    smooth = nodes.new('GeometryNodeSetShadeSmooth')
    links.new(set_position.outputs["Geometry"], smooth.inputs["Geometry"])
    links.new(smooth.outputs["Geometry"], group_out.inputs[0])     # material: the object's slot

    # Readable layout.
    for column, node in enumerate([group_in, sphere, position, split, planar, length, combine,
                                   set_position, smooth, group_out]):
        node.location = (column * 200.0, 0.0)
    return group


def migrate_node_group(group):
    """Version 1 → 2: drop the Set Material node, so the objects' material slots decide."""
    for node in list(group.nodes):
        if node.bl_idname != 'GeometryNodeSetMaterial':
            continue
        incoming = node.inputs["Geometry"].links
        source = incoming[0].from_socket if incoming else None
        targets = [link.to_socket for link in node.outputs["Geometry"].links]
        group.nodes.remove(node)
        if source is not None:
            for target in targets:
                group.links.new(source, target)
    group["ellipsdf_version"] = NODE_GROUP_VERSION


def exponent_identifiers(group):
    items = {item.name: item for item in group.interface.items_tree
             if getattr(item, "in_out", None) == 'INPUT'}
    return tuple(items[name].identifier for name in EXPONENT_SOCKETS)


def ensure_material():
    material = bpy.data.materials.get(MATERIAL)
    if material is not None:
        return material
    material = bpy.data.materials.new(MATERIAL)
    material.use_nodes = True
    tree = material.node_tree
    bsdf = next((n for n in tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if bsdf is not None:
        info = tree.nodes.new('ShaderNodeObjectInfo')
        info.location = (bsdf.location.x - 250, bsdf.location.y)
        tree.links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Alpha"].default_value = 0.6
        bsdf.inputs["Roughness"].default_value = 0.5
    material.diffuse_color = (0.85, 0.5, 0.25, 0.6)
    if hasattr(material, "surface_render_method"):
        material.surface_render_method = 'DITHERED'
    else:
        material.blend_method = 'HASHED'
    return material


def ensure_base_mesh():
    mesh = bpy.data.meshes.get(BASE_MESH)
    if mesh is None:
        mesh = bpy.data.meshes.new(BASE_MESH)     # empty: the modifier creates the geometry
    if len(mesh.materials) == 0:
        mesh.materials.append(ensure_material())  # one slot; each object overrides it (link 'OBJECT')
    return mesh


def assign_material(collection):
    """Put the set's material into every primitive's (object-linked) material slot."""
    material = collection.ellipsdf.material or ensure_material()
    ensure_base_mesh()
    for obj in set_objects(collection).values():
        if len(obj.material_slots) == 0:
            obj.data.materials.append(ensure_material())
        slot = obj.material_slots[0]
        if slot.link != 'OBJECT':
            slot.link = 'OBJECT'
        if slot.material != material:
            slot.material = material


def migrate_file():
    """Bring sets made by older versions of the add-on up to date (node group, material slots)."""
    sets = set_collections()
    group = bpy.data.node_groups.get(NODE_GROUP)
    if group is not None and group.get("ellipsdf_version") == 1:
        migrate_node_group(group)
    for collection in sets:
        settings = collection.ellipsdf
        if settings.material is None:
            settings.material = ensure_material()      # the update callback fills the slots
        else:
            assign_material(collection)


# ── armature access ─────────────────────────────────────────────────────────

def armature_rest(armature):
    bones = armature.data.bones
    names = [bone.name for bone in bones]
    rest = np.array([bone.matrix_local for bone in bones], dtype=np.float64).reshape(-1, 4, 4)
    return names, rest


def pose_matrices(armature, depsgraph, names):
    evaluated = armature.evaluated_get(depsgraph) if depsgraph is not None else armature
    bones = evaluated.pose.bones
    return np.array([bones[name].matrix for name in names], dtype=np.float64).reshape(-1, 4, 4)


def find_armature(context, data):
    """The active armature (or the armature of the active mesh), else the best name match."""
    active = context.active_object
    if active is not None:
        if active.type == 'ARMATURE':
            return active
        if active.parent is not None and active.parent.type == 'ARMATURE':
            return active.parent
        for modifier in getattr(active, "modifiers", []):
            if modifier.type == 'ARMATURE' and modifier.object is not None:
                return modifier.object
    wanted = {canonical_bone_name(name) for name in data.bone_names}
    best, best_score = None, 0
    for obj in context.scene.objects:
        if obj.type != 'ARMATURE':
            continue
        score = sum(canonical_bone_name(bone.name) in wanted for bone in obj.data.bones)
        if score > best_score:
            best, best_score = obj, score
    if best is None:
        raise rt.BindingError("No armature with matching bones in the scene; import the model "
                              "(FBX) the set was saved from first")
    return best


# ── runtime ─────────────────────────────────────────────────────────────────

def set_collections(scene=None):
    if scene is None:
        return [c for c in bpy.data.collections if c.ellipsdf.is_set]
    return [c for c in scene.collection.children_recursive if c.ellipsdf.is_set]


def set_objects(collection):
    """Primitive id -> object (looked up each time: no Blender pointers survive undo in a cache)."""
    return {obj.ellipsdf_primitive_id: obj for obj in collection.objects if obj.ellipsdf_primitive_id >= 0}


def get_binding(collection, rest=None) -> rt.Binding:
    settings = collection.ellipsdf
    armature = settings.armature
    if armature is None or armature.type != 'ARMATURE':
        raise rt.BindingError("Choose the armature the primitives follow")
    if settings.source is None:
        raise PrimitiveSetError("The set's JSON text is missing; use Reload with the file path")
    names, current_rest = armature_rest(armature) if rest is None else rest
    key = (settings.source.name, armature.name, settings.conversion)
    cached = _bindings.get(collection.session_uid)
    if cached is not None and cached[0] == key and not cached[1].rest_changed(current_rest) \
            and cached[1].blender_names == names:
        return cached[1]
    data = load_primitive_set_text(settings.source.as_string())
    binding = rt.Binding(data, names, current_rest, settings.conversion)
    _bindings[collection.session_uid] = (key, binding)
    settings.summary = data.summary()
    settings.report = "\n".join(binding.report.lines())
    return binding


def _differs(current, target, tolerance=1e-7):
    return any(abs(a - b) > tolerance for a, b in zip(current, target))


def write_primitives(collection, binding, centers, rotations, radii, exponents):
    """Write only what changed: every write sends Blender a notifier (836 objects add up)."""
    group = bpy.data.node_groups.get(NODE_GROUP)
    identifiers = exponent_identifiers(group) if group is not None else None
    for index, obj in set_objects(collection).items():
        if index >= len(centers):
            continue
        center = tuple(float(v) for v in centers[index])
        if _differs(obj.location, center):
            obj.location = center
        x, y, z, w = (float(v) for v in rotations[index])
        if _differs(obj.rotation_quaternion, (w, x, y, z)):
            obj.rotation_quaternion = (w, x, y, z)
        scale = tuple(float(v) for v in radii[index])
        if _differs(obj.scale, scale):
            obj.scale = scale
        modifier = obj.modifiers.get(MODIFIER)
        if modifier is not None and identifiers is not None:
            changed = False
            for identifier, value in zip(identifiers, exponents[index]):
                value = float(value)
                if abs(float(modifier.get(identifier, 1.0)) - value) > 1e-6:
                    modifier[identifier] = value
                    changed = True
            if changed:
                obj.update_tag()


def evaluate_set(collection, depsgraph):
    settings = collection.ellipsdf
    armature = settings.armature
    binding = get_binding(collection)
    matrices = pose_matrices(armature, depsgraph, binding.blender_names)
    return binding, binding.evaluate(matrices, apply_curves=settings.apply_curves,
                                     smooth_attachments=settings.smooth_attachments)


def update_set(collection, depsgraph):
    settings = collection.ellipsdf
    armature = settings.armature
    if armature is None or armature.mode == 'EDIT':
        return
    binding, result = evaluate_set(collection, depsgraph)
    write_primitives(collection, binding, *result)
    _errors.pop(collection.session_uid, None)


def update_sets(scene, depsgraph, armatures=None):
    global _updating
    if _updating:
        return
    _updating = True
    try:
        for collection in set_collections(scene):
            settings = collection.ellipsdf
            if not settings.live or settings.armature is None:
                continue
            if armatures is not None and settings.armature not in armatures:
                continue
            uid = collection.session_uid
            try:
                update_set(collection, depsgraph)
            except Exception as exc:  # noqa: BLE001 - handlers must never raise
                if _errors.get(uid) != str(exc):
                    print(f"[EllipSDF] {collection.name}: {exc}")
                _errors[uid] = str(exc)
    finally:
        _updating = False


@persistent
def _on_frame_change(scene, depsgraph=None):
    update_sets(scene, depsgraph if depsgraph is not None else bpy.context.evaluated_depsgraph_get())


@persistent
def _on_depsgraph_update(scene, depsgraph):
    """Pose changes outside playback (hand posing, constraints, drivers).

    Writing object properties from inside this handler crashed Blender 4.5
    (notifier queue corrupted while the window manager refreshes the
    depsgraph), so in the UI the update runs from a timer right afterwards.
    """
    if _updating:
        return
    armatures = set()
    for update in depsgraph.updates:
        item = update.id
        if isinstance(item, bpy.types.Object) and item.type == 'ARMATURE':
            armatures.add(item.original)
        elif isinstance(item, bpy.types.Armature):
            armatures.update(o for o in scene.objects if o.type == 'ARMATURE' and o.data == item.original)
    if not armatures:
        return
    if bpy.app.background:                       # no window manager loop: timers would never run
        update_sets(scene, depsgraph, armatures)
        return
    _pending_armatures.update(a.session_uid for a in armatures)
    if not bpy.app.timers.is_registered(_deferred_update):
        bpy.app.timers.register(_deferred_update, first_interval=0.0)


_pending_armatures: set[int] = set()


def _deferred_update():
    uids = set(_pending_armatures)
    _pending_armatures.clear()
    window_manager = bpy.context.window_manager
    if not uids or window_manager is None:
        return None
    done = set()
    for window in window_manager.windows:
        scene, view_layer = window.scene, window.view_layer
        if scene is None or view_layer is None or (scene.name, view_layer.name) in done:
            continue
        done.add((scene.name, view_layer.name))
        armatures = {o for o in scene.objects if o.type == 'ARMATURE' and o.session_uid in uids}
        if not armatures:
            continue
        try:
            with bpy.context.temp_override(window=window, scene=scene, view_layer=view_layer):
                depsgraph = bpy.context.evaluated_depsgraph_get()
            update_sets(scene, depsgraph, armatures)
        except Exception as exc:  # noqa: BLE001 - timers must never raise
            print(f"[EllipSDF] update failed: {exc}")
    return None


@persistent
def _on_load(*_args):
    _bindings.clear()
    _errors.clear()
    _pending_armatures.clear()
    try:
        migrate_file()
    except Exception as exc:  # noqa: BLE001 - handlers must never raise
        print(f"[EllipSDF] could not update the sets of this file: {exc}")


def _migrate_after_register():
    try:
        migrate_file()
    except Exception as exc:  # noqa: BLE001
        print(f"[EllipSDF] could not update the sets of this file: {exc}")
    return None


# ── animation ───────────────────────────────────────────────────────────────

class AnimationImportError(Exception):
    pass


def action_span(action):
    """(first frame, length in frames) of *action*."""
    start, end = action.frame_range
    return float(start), max(float(end) - float(start), 1.0)


def _channelbags(action):
    bags = []
    for layer in getattr(action, "layers", ()):
        for strip in layer.strips:
            bags.extend(getattr(strip, "channelbags", ()))
    return bags


def action_fcurves(action):
    bags = _channelbags(action)
    if bags:
        return [curve for bag in bags for curve in bag.fcurves]
    return list(action.fcurves)


def remap_action_bones(action, armature):
    """Point the action's pose-bone channels at *armature*'s bone names.

    Mixamo names the bones ``mixamorig:Hips``, ``mixamorig1:Hips``, … depending on
    the download; bones are matched by their name after the last ``:``.
    Returns (bone channels, renamed channels, sorted names without a match).
    """
    names = {bone.name for bone in armature.data.bones}
    by_canonical = {canonical_bone_name(name): name for name in names}
    count, renamed, unmatched = 0, 0, set()
    for curve in action_fcurves(action):
        match = _BONE_PATH.match(curve.data_path)
        if match is None:
            continue
        count += 1
        bone = match.group(1)
        if bone in names:
            continue
        target = by_canonical.get(canonical_bone_name(bone))
        if target is None:
            unmatched.add(bone)
            continue
        curve.data_path = f'pose.bones["{target}"]{match.group(2)}'
        renamed += 1
    groups = [group for bag in _channelbags(action) for group in bag.groups] \
        or list(getattr(action, "groups", ()))
    for group in groups:                      # channel groups carry the bone names too
        target = by_canonical.get(canonical_bone_name(group.name))
        if group.name not in names and target is not None:
            group.name = target
    return count, renamed, sorted(unmatched)


def _same_skeleton(a, b):
    if a.data == b.data:
        return True
    return {canonical_bone_name(x.name) for x in a.data.bones} == \
        {canonical_bone_name(x.name) for x in b.data.bones}


def _assign_slot(owner, action):
    """Blender 4.4+: make sure the strip/animation data uses one of the action's slots."""
    if not hasattr(owner, "action_slot") or len(getattr(action, "slots", ())) == 0:
        return
    if owner.action_slot is None:
        try:
            owner.action_slot = action.slots[0]
        except (AttributeError, TypeError, RuntimeError):
            pass


def apply_animation(collection, scene):
    """Play the set's action on its armature through one NLA strip, shifted by the time offset.

    At timeline frame f the figure shows action frame ``first + (f - scene start + offset)``,
    wrapped into the action while *Loop* is on.  Without an action the armature keeps
    whatever animation it has.
    """
    settings = collection.ellipsdf
    armature = settings.armature
    if armature is None:
        return
    animation = armature.animation_data
    if animation is not None:
        for track in list(animation.nla_tracks):
            if track.name == NLA_TRACK:
                animation.nla_tracks.remove(track)
    action = settings.action
    if action is None:
        return
    if animation is None:
        animation = armature.animation_data_create()
    if animation.action is not None:            # it would play over the strip
        animation.action.use_fake_user = True   # keep it in the file
        animation.action = None
    first, length = action_span(action)
    scene_start = scene.frame_start if scene is not None else int(first)
    scene_end = scene.frame_end if scene is not None else int(first + length)
    offset = settings.time_offset
    if settings.loop:
        offset %= max(int(round(length)), 1)
    strip_start = int(scene_start - offset)
    track = animation.nla_tracks.new()
    track.name = NLA_TRACK
    strip = track.strips.new(action.name, strip_start, action)
    _assign_slot(strip, action)
    strip.extrapolation = 'HOLD'
    if settings.loop:
        # Cover the scene with room to spare (Update refits after the frame range grows).
        needed = (max(scene_end, scene_start) - strip_start + 1) / length
        strip.repeat = float(min(1000, max(1, math.ceil(needed) + 20)))


def import_fbx_action(context, filepath, armature):
    """Import *filepath*, keep only its animation (renamed to the file name) and remove the rest.

    Returns (action, info) with info = dict(channels, renamed, unmatched, fps_changed).
    """
    kinds = ("objects", "meshes", "armatures", "materials", "images", "textures", "actions",
             "cameras", "lights", "curves", "node_groups")
    before = {kind: {item.as_pointer() for item in getattr(bpy.data, kind)} for kind in kinds}
    view_layer = context.view_layer
    active = view_layer.objects.active
    selected = [obj for obj in view_layer.objects if obj.select_get()]
    fps = (context.scene.render.fps, context.scene.render.fps_base)
    try:
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    except RuntimeError as exc:
        raise AnimationImportError(f"Could not import {Path(filepath).name}: {exc}") from exc
    created = [item for kind in kinds for item in getattr(bpy.data, kind)
               if item.as_pointer() not in before[kind]]
    action = None
    try:
        objects = [item for item in created if isinstance(item, bpy.types.Object)]
        for obj in objects:
            if obj.type == 'ARMATURE' and obj.animation_data is not None and obj.animation_data.action:
                action = obj.animation_data.action
                break
        if action is None:
            actions = [item for item in created if isinstance(item, bpy.types.Action)]
            action = max(actions, key=lambda a: len(action_fcurves(a)), default=None)
        if action is None:
            raise AnimationImportError(f"{Path(filepath).name} contains no animation")
        channels, renamed, unmatched = remap_action_bones(action, armature)
        if channels == 0 or len(unmatched) * 2 > channels:
            raise AnimationImportError(
                f"The bones of {Path(filepath).name} do not match '{armature.name}' "
                f"({len(unmatched)} unknown, e.g. {', '.join(unmatched[:3])})")
    except Exception:
        action = None
        raise
    finally:
        keep = action.as_pointer() if action is not None else None
        bpy.data.batch_remove([item for item in created if item.as_pointer() != keep])
        for obj in view_layer.objects:
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active
    action.name = Path(filepath).stem
    action.use_fake_user = True
    fps_changed = fps != (context.scene.render.fps, context.scene.render.fps_base)
    return action, dict(channels=channels, renamed=renamed, unmatched=unmatched, fps_changed=fps_changed)


def load_animation(context, collection, filepath, all_figures=True, frame_range=True):
    """Give the animation of an FBX to the set (and every figure with the same skeleton)."""
    scene = context.scene
    armature = collection.ellipsdf.armature
    if armature is None:
        raise rt.BindingError("Choose the armature the primitives follow")
    action, info = import_fbx_action(context, filepath, armature)
    targets = [collection]
    if all_figures:
        targets += [c for c in set_collections(scene) if c != collection and c.ellipsdf.armature is not None
                    and _same_skeleton(c.ellipsdf.armature, armature)]
    _, new_length = action_span(action)
    for target in targets:
        settings = target.ellipsdf
        old = settings.action
        if old is not None and old != action:
            old.use_fake_user = True
            _, old_length = action_span(old)
            settings.time_offset = int(round(settings.time_offset * new_length / old_length))
        settings.action = action
    if frame_range:
        first, length = action_span(action)
        scene.frame_start = int(round(first))
        scene.frame_end = int(round(first + length))
        for target in targets:                   # the strips' repeats depend on the frame range
            apply_animation(target, scene)
        scene.frame_set(scene.frame_start)
    return action, info, targets


# ── duplicate figures ───────────────────────────────────────────────────────

def figure_meshes(armature, scene):
    """The model's meshes: children of the armature or deformed by it (not the primitives)."""
    return [obj for obj in scene.objects
            if obj.type == 'MESH' and obj.ellipsdf_primitive_id < 0
            and (obj.parent == armature
                 or any(m.type == 'ARMATURE' and m.object == armature for m in obj.modifiers))]


def auto_spacing(armature):
    heads = np.array([armature.matrix_world @ bone.head_local for bone in armature.data.bones])
    extent = np.ptp(heads, axis=0)
    return float(max(extent[0], extent[1]) * 1.15) or 1.0


def _parent_collections(scene, collection):
    parents = [c for c in bpy.data.collections if collection.name in c.children]
    if collection.name in scene.collection.children:
        parents.append(scene.collection)
    return parents or [scene.collection]


def duplicate_figure(context, collection, copies=3, spacing=0.0, stagger=True, center=True):
    """Copy armature, model meshes and primitives *copies* times in a row along world X.

    The copies share the armature, mesh and material data with the original.  With
    *stagger* the time offsets spread the figures evenly over the animation.
    Returns all figures' set collections, the original first.
    """
    scene = context.scene
    settings = collection.ellipsdf
    armature = settings.armature
    if armature is None:
        raise rt.BindingError("Choose the armature the primitives follow")
    if settings.source is None:
        raise PrimitiveSetError("The set's JSON text is missing; use Reload with the file path")
    if settings.action is None and armature.animation_data is not None and armature.animation_data.action:
        settings.action = armature.animation_data.action      # from now on played by the set's strip
    if settings.material is None:
        settings.material = ensure_material()
    data = load_primitive_set_text(settings.source.as_string())
    spacing = float(spacing) or auto_spacing(armature)
    meshes = figure_meshes(armature, scene)
    movers = [armature] + [m for m in meshes if m.parent != armature]
    parents = _parent_collections(scene, collection)
    figures = [collection]
    for k in range(1, copies + 1):
        shift = Matrix.Translation((spacing * k, 0.0, 0.0))
        copy = armature.copy()
        copy.animation_data_clear()
        for owner in armature.users_collection:
            owner.objects.link(copy)
        copy.hide_set(armature.hide_get())           # hidden in the view layer like the original
        copy.matrix_world = shift @ armature.matrix_world
        movers.append(copy)
        for mesh in meshes:
            mesh_copy = mesh.copy()
            for owner in mesh.users_collection:
                owner.objects.link(mesh_copy)
            mesh_copy.hide_set(mesh.hide_get())
            if mesh.parent == armature:
                mesh_copy.parent = copy               # the copied parent inverse keeps the placement
            else:
                mesh_copy.matrix_world = shift @ mesh.matrix_world
                movers.append(mesh_copy)
            for modifier in mesh_copy.modifiers:
                if modifier.type == 'ARMATURE' and modifier.object == armature:
                    modifier.object = copy
        new = bpy.data.collections.new(f"{collection.name} {k + 1}")
        for parent in parents:
            parent.children.link(new)
        target = new.ellipsdf
        for name in ("source", "filepath", "conversion", "apply_curves", "smooth_attachments", "live",
                     "material", "action", "time_offset", "loop"):
            setattr(target, name, getattr(settings, name))
        target.armature = copy
        target.is_set = True                         # last: the update callbacks only run for complete sets
        build_objects(new, data, scene.ellipsdf_resolution)
        apply_animation(new, scene)
        figures.append(new)
    if stagger and settings.action is not None:
        _, length = action_span(settings.action)
        for index, figure in enumerate(figures):
            figure.ellipsdf.time_offset = int(round(index * length / len(figures)))
    if center:
        back = Matrix.Translation((-spacing * copies / 2.0, 0.0, 0.0))
        for obj in movers:
            obj.matrix_world = back @ obj.matrix_world
    for figure in figures:
        apply_animation(figure, scene)
    depsgraph = context.evaluated_depsgraph_get()
    for figure in figures:
        update_set(figure, depsgraph)
    return figures


# ── import / objects ────────────────────────────────────────────────────────

def build_objects(collection, data, segments):
    """(Re)create one object per primitive in *collection*."""
    for obj in list(collection.objects):
        if obj.ellipsdf_primitive_id >= 0:
            bpy.data.objects.remove(obj, do_unlink=True)
    group = ensure_node_group(segments)
    identifiers = exponent_identifiers(group)
    mesh = ensure_base_mesh()
    armature = collection.ellipsdf.armature
    bones = [data.bone_names[int(b)] for b in data.primary]
    bind = data.bind_world[data.primary]                       # bone-local -> model (bind pose)
    model_centers = np.einsum("nij,nj->ni", bind[:, :3, :3], data.centers) + bind[:, :3, 3]
    partners = pc.mirror_partners(model_centers, data.radii, bones)
    colors = pc.primitive_colors(partners)
    for index in range(data.count):
        obj = bpy.data.objects.new(data.names[index], mesh)
        collection.objects.link(obj)
        obj.parent = armature
        obj.rotation_mode = 'QUATERNION'
        obj.ellipsdf_primitive_id = index
        obj["ellipsdf_bone"] = data.bone_names[int(data.primary[index])]
        obj.color = tuple(float(v) for v in colors[index])
        if partners[index] >= 0:
            obj["ellipsdf_mirror"] = str(data.names[int(partners[index])])
        modifier = obj.modifiers.new(MODIFIER, 'NODES')
        modifier.node_group = group
        for identifier, value in zip(identifiers, data.exponents[index]):
            modifier[identifier] = float(value)
    assign_material(collection)


def _without_figure(text, raw):
    """*text* without its last top-level ``figure`` block, in the file's own line layout.

    The set text is kept in a Blender text block, which slows down quadratically
    with line length: a one-line JSON dump of a set takes minutes to store.
    """
    marker = text.rfind('"figure":')
    head = text[:marker].rstrip() if marker > 0 else ""
    if head.endswith(","):
        candidate = head[:-1] + "\n}\n"
        try:
            if json.loads(candidate) == raw:
                return candidate
        except ValueError:
            pass
    return json.dumps(raw, indent=1)


def set_text_of(text):
    """``(set dict, set text, figure block or None)`` of a primitive-set or ``.ellipsdf`` file text."""
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise PrimitiveSetError(f"Not a JSON file: {exc}") from exc
    if isinstance(raw, dict) and "figure" in raw:
        block = raw.pop("figure")
        return raw, _without_figure(text, raw), block
    return raw, text, None


def import_primitive_set(context, filepath, armature=None, conversion="AUTO", apply_curves=True,
                         smooth_attachments=True, live=True, text=None):
    """Import *filepath* (or its already read set *text*) onto *armature* (None: find it)."""
    if text is None:
        text = set_text_of(Path(filepath).read_text(encoding="utf-8"))[1]
    data = load_primitive_set_text(text)
    if armature is None:
        armature = find_armature(context, data)
    names, rest = armature_rest(armature)
    binding = rt.Binding(data, names, rest, conversion)        # validate before creating anything

    stem = Path(filepath).stem
    source = bpy.data.texts.new(Path(filepath).name)
    source.from_string(text)
    collection = bpy.data.collections.new(f"EllipSDF {stem}")
    context.scene.collection.children.link(collection)
    settings = collection.ellipsdf
    settings.source = source
    settings.filepath = str(filepath)
    settings.conversion = conversion
    settings.apply_curves = apply_curves
    settings.smooth_attachments = smooth_attachments
    settings.live = live
    settings.material = ensure_material()
    settings.armature = armature
    settings.is_set = True              # last: the update callbacks only run for complete sets
    build_objects(collection, data, context.scene.ellipsdf_resolution)
    _bindings[collection.session_uid] = ((source.name, armature.name, conversion), binding)
    settings.summary = data.summary()
    settings.report = "\n".join(binding.report.lines())
    update_set(collection, context.evaluated_depsgraph_get())
    return collection


def reload_primitive_set(context, collection):
    settings = collection.ellipsdf
    path = bpy.path.abspath(settings.filepath)
    text = set_text_of(Path(path).read_text(encoding="utf-8"))[1]
    data = load_primitive_set_text(text)
    names, rest = armature_rest(settings.armature)
    rt.Binding(data, names, rest, settings.conversion)
    if settings.source is None:
        settings.source = bpy.data.texts.new(Path(path).name)
    settings.source.from_string(text)
    _bindings.pop(collection.session_uid, None)
    build_objects(collection, data, context.scene.ellipsdf_resolution)
    update_set(collection, context.evaluated_depsgraph_get())


# ── figures (.ellipsdf: character + motion + primitives) ────────────────────

FIGURE_TAG = "ellipsdf_figure"


def _ensure_object_mode(context):
    active = context.view_layer.objects.active
    if active is not None and active.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')


def matching_armature(context, data):
    """The selected character the set fits (active armature or its mesh), else None.

    Figures imported from an ``.ellipsdf`` file never count: dropping a file again
    brings its own character instead of stacking two sets on one figure.
    """
    active = context.active_object
    if active is None or not active.select_get():
        return None
    candidates = []
    if active.type == 'ARMATURE':
        candidates.append(active)
    if active.parent is not None and active.parent.type == 'ARMATURE':
        candidates.append(active.parent)
    candidates += [m.object for m in getattr(active, "modifiers", [])
                   if m.type == 'ARMATURE' and m.object is not None]
    wanted = {canonical_bone_name(name) for name in data.bone_names}
    for armature in candidates:
        if armature.get(FIGURE_TAG):
            continue
        names = {canonical_bone_name(bone.name) for bone in armature.data.bones}
        if wanted and len(names & wanted) >= 0.5 * len(wanted):
            return armature
    return None


def _write_pose_channel(armature, bone, attribute, index, frames, values):
    path = f'pose.bones["{bpy.utils.escape_identifier(bone)}"].{attribute}'
    _write_channel(armature, path, index, frames, values)


def build_figure(context, figure, stem):
    """Armature, skinned mesh and motion action of *figure*; returns (armature, action)."""
    _ensure_object_mode(context)
    rest = fd.rest_matrices(figure)
    lengths = fd.bone_lengths(figure, rest)
    collection = bpy.data.collections.new(stem)
    context.scene.collection.children.link(collection)
    armature_data = bpy.data.armatures.new(stem)
    armature = bpy.data.objects.new(stem, armature_data)
    collection.objects.link(armature)
    armature[FIGURE_TAG] = stem
    armature.rotation_mode = 'XYZ'
    armature.rotation_euler = (math.pi / 2, 0.0, 0.0)       # the file is Y up, Blender Z up
    armature.location = context.scene.cursor.location
    for obj in context.selected_objects:
        obj.select_set(False)
    context.view_layer.objects.active = armature
    armature.select_set(True)

    bpy.ops.object.mode_set(mode='EDIT')
    edit_bones = []
    for index, name in enumerate(figure.names):
        bone = armature_data.edit_bones.new(name)
        bone.head = (0.0, 0.0, 0.0)
        bone.tail = (0.0, float(lengths[index]), 0.0)
        bone.matrix = Matrix(rest[index].tolist())
        edit_bones.append(bone)
    for index, parent in enumerate(figure.parents):
        if parent >= 0:
            edit_bones[index].parent = edit_bones[parent]
            edit_bones[index].use_connect = False
    names = [bone.name for bone in edit_bones]           # Blender may shorten long names
    bpy.ops.object.mode_set(mode='OBJECT')

    mesh = bpy.data.meshes.new(f"{stem} body")
    mesh.from_pydata(figure.positions.tolist(), [], figure.triangles.tolist())
    mesh.validate()
    if hasattr(mesh, "shade_smooth"):
        mesh.shade_smooth()
    else:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    body = bpy.data.objects.new(f"{stem} body", mesh)
    collection.objects.link(body)
    body.parent = armature
    groups = [body.vertex_groups.new(name=name) for name in names]
    for vertex, (joints, weights) in enumerate(zip(figure.joints, figure.weights)):
        for joint, weight in zip(joints, weights):
            if weight > 0.0:
                groups[int(joint)].add([vertex], float(weight), 'ADD')
    body.modifiers.new("Armature", 'ARMATURE').object = armature

    action = None
    if figure.frame_count > 1:
        scene = context.scene
        scene_fps = scene.render.fps / scene.render.fps_base
        frames = scene.frame_start + np.arange(figure.frame_count) * (scene_fps / figure.fps)
        location, rotation, scale = fd.basis_channels(fd.pose_bases(figure))
        for index, name in enumerate(names):
            armature.pose.bones[name].rotation_mode = 'QUATERNION'
            channels = (("location", location[:, index], 0.0),
                        ("rotation_quaternion", rotation[:, index], (1.0, 0.0, 0.0, 0.0)),
                        ("scale", scale[:, index], 1.0))
            for attribute, values, identity in channels:
                if np.allclose(values, identity, atol=1e-6):
                    continue                                 # the rest pose already shows it
                for axis in range(values.shape[1]):
                    _write_pose_channel(armature, name, attribute, axis, frames, values[:, axis])
        if armature.animation_data is not None and armature.animation_data.action is not None:
            action = armature.animation_data.action
            action.name = figure.clip_name
        # The last frame repeats the first: play up to the one before it, then loop.
        scene.frame_end = max(scene.frame_start + 1, int(round(frames[-1])) - 1)
    return armature, action


def import_figure(context, filepath, onto_selected=True):
    """Import an ``.ellipsdf`` file (or a primitive-set JSON); returns the set collection.

    With a matching character selected (and *onto_selected*), only the primitives
    go onto it.  Otherwise the file's own character is built: armature, skinned
    mesh and motion, with the primitives on it.
    """
    path = Path(filepath)
    raw, text, block = set_text_of(path.read_text(encoding="utf-8"))
    data = load_primitive_set_text(text)
    armature = matching_armature(context, data) if onto_selected else None
    action = None
    if armature is None:
        if block is None:
            armature = find_armature(context, data)
        else:
            figure = fd.parse_figure({**raw, "figure": block})
            armature, action = build_figure(context, figure, path.stem)
    collection = import_primitive_set(context, str(path), armature, "AUTO", True, True, True, text=text)
    if action is not None:
        settings = collection.ellipsdf
        settings.loop = True
        settings.action = action                             # plays through the set's NLA strip
    context.scene.frame_set(context.scene.frame_start)
    return collection




# ── Unity scene recordings (.ellipsdfrec) ───────────────────────────────────

RECORDING_CACHE_MODIFIER = "EllipSDF Recording"
RECORDING_KIND_LABELS = {"body": "Bodies", "simulation": "Simulation", "primitives": "Primitives"}


def _recording_cache_dir(path: Path) -> Path:
    """PC2 caches live next to the take (``<stem>_cache``); the temp folder when that is read-only."""
    preferred = path.with_name(path.stem + "_cache")
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.write_bytes(b"")
        probe.unlink()
        return preferred
    except OSError:
        fallback = Path(bpy.app.tempdir or ".") / (path.stem + "_cache")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _recording_material(name, color, texture):
    """One material per Unity material name, reused when the same take is imported again."""
    name = name or "Unity Material"
    material = bpy.data.materials.get(name)
    if material is not None and material.get("ellipsdf_recording"):
        return material
    material = bpy.data.materials.new(name)
    material["ellipsdf_recording"] = True
    linear = [float(v) for v in rd.srgb_to_linear(color[:3])] + [float(color[3]) if len(color) > 3 else 1.0]
    material.diffuse_color = linear
    material.use_nodes = True
    tree = material.node_tree
    bsdf = next((n for n in tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = linear
        bsdf.inputs["Roughness"].default_value = 0.7
        if texture and Path(texture).is_file():
            try:
                image = bpy.data.images.load(texture, check_existing=True)
                node = tree.nodes.new('ShaderNodeTexImage')
                node.image = image
                node.location = (bsdf.location.x - 320, bsdf.location.y)
                mix = tree.nodes.new('ShaderNodeMix')
                mix.data_type = 'RGBA'
                mix.blend_type = 'MULTIPLY'
                mix.inputs["Factor"].default_value = 1.0
                mix.location = (bsdf.location.x - 160, bsdf.location.y + 40)
                tree.links.new(node.outputs["Color"], mix.inputs[6])
                mix.inputs[7].default_value = linear
                tree.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            except RuntimeError:
                pass                                    # unreadable image: plain colour
    return material


def _face_color_material(attribute):
    """Material that shows a per-face colour attribute (reused for the same attribute name)."""
    name = f"EllipSDF {attribute}"
    material = bpy.data.materials.get(name)
    if material is not None and material.get("ellipsdf_face_colors"):
        return material
    material = bpy.data.materials.new(name)
    material["ellipsdf_face_colors"] = True
    material.use_nodes = True
    tree = material.node_tree
    bsdf = next((n for n in tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if bsdf is not None:
        bsdf.inputs["Roughness"].default_value = 0.8
        node = tree.nodes.new('ShaderNodeVertexColor')
        node.layer_name = attribute
        node.location = (bsdf.location.x - 260, bsdf.location.y)
        tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    return material


def _child_collection(parent, name):
    collection = bpy.data.collections.new(name)
    parent.children.link(collection)
    return collection


def _build_recording_mesh(recording, mesh, collection, cache_dir, frame_start):
    rest = recording.blender_mesh_frames(mesh, 0, 1)[0]
    triangles = mesh.triangles.astype(np.int32)
    data = bpy.data.meshes.new(mesh.name)
    data.vertices.add(mesh.vertex_count)
    data.vertices.foreach_set("co", rest.ravel())
    count = len(triangles)
    data.loops.add(3 * count)
    data.loops.foreach_set("vertex_index", triangles.ravel())
    data.polygons.add(count)
    data.polygons.foreach_set("loop_start", np.arange(0, 3 * count, 3, dtype=np.int32))
    if hasattr(data.polygons, "foreach_set") and count:
        try:
            data.polygons.foreach_set("loop_total", np.full(count, 3, dtype=np.int32))
        except (AttributeError, TypeError, RuntimeError):
            pass                                        # read-only since Blender 4.0 (derived from loop_start)
    data.polygons.foreach_set("material_index", mesh.triangle_materials())
    data.polygons.foreach_set("use_smooth", np.ones(count, dtype=bool))
    if mesh.uv is not None and count:
        layer = data.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", mesh.uv[triangles.ravel()].astype(np.float32).ravel())
    if mesh.colors is not None:
        attribute = data.color_attributes.new("Color", 'BYTE_COLOR', 'POINT')
        attribute.data.foreach_set("color_srgb", np.clip(mesh.colors, 0, 1).astype(np.float32).ravel())
    face_name = None
    if mesh.face_colors is not None and len(mesh.face_colors) == count:
        # One colour per triangle (e.g. the self-collision patches of SelfCcdPatchView), linear like on screen.
        face_name = mesh.face_colors_name or "FaceColor"
        attribute = data.color_attributes.new(face_name, 'FLOAT_COLOR', 'FACE')
        attribute.data.foreach_set("color", np.clip(mesh.face_colors, 0, None).astype(np.float32).ravel())
        try:
            data.color_attributes.active_color_name = face_name
            data.color_attributes.render_color_index = data.color_attributes.find(face_name)
        except (AttributeError, TypeError):
            pass
    data.update()
    data.validate(clean_customdata=False)
    for sub in mesh.submeshes:
        data.materials.append(_recording_material(sub.get("material", ""), sub.get("color", [1, 1, 1, 1]),
                                                  sub.get("texture", "")))
    if face_name:
        # Shown with its own material; the Unity materials stay in the other slots.
        data.materials.append(_face_color_material(face_name))
        data.polygons.foreach_set("material_index", np.full(count, len(data.materials) - 1, dtype=np.int32))
        data.update()
    obj = bpy.data.objects.new(mesh.name, data)
    collection.objects.link(obj)
    obj["ellipsdf_recording"] = str(recording.path)
    obj["ellipsdf_kind"] = mesh.kind
    if mesh.path:
        obj["unity_path"] = mesh.path
    if recording.frame_count > 1:
        cache = rd.write_pc2(cache_dir / (_safe_file_name(mesh.name) + ".pc2"), recording, mesh)
        modifier = obj.modifiers.new(RECORDING_CACHE_MODIFIER, 'MESH_CACHE')
        modifier.cache_format = 'PC2'
        modifier.filepath = str(cache)
        modifier.frame_start = float(frame_start)
        modifier.forward_axis, modifier.up_axis = 'POS_Y', 'POS_Z'      # the cache is already in Blender space
    return obj


def _safe_file_name(name):
    return re.sub(r'[\\/:*?"<>|]+', "_", name).strip() or "mesh"


def _build_recording_primitives(recording, collection, frame_start, segments):
    group = ensure_node_group(segments)
    identifiers = exponent_identifiers(group)
    base = ensure_base_mesh()
    material = ensure_material()
    location, rotation, scale, exponents = recording.blender_primitives()
    frames = np.arange(recording.frame_count, dtype=np.float64) + frame_start
    names = [str(item.get("name", f"Primitive {i}")) for i, item in enumerate(recording.primitive_items)]
    partners = pc.recording_partners(recording.primitive_items, recording.primitive_frames())
    colors = pc.primitive_colors(partners)
    objects = []
    for index, item in enumerate(recording.primitive_items):
        obj = bpy.data.objects.new(str(item.get("name", f"Primitive {index}")), base)
        collection.objects.link(obj)
        obj.rotation_mode = 'QUATERNION'
        obj["ellipsdf_recording"] = str(recording.path)
        obj["ellipsdf_bone"] = str(item.get("bone", ""))
        if item.get("path"):
            obj["unity_path"] = str(item["path"])
        obj.color = tuple(float(v) for v in colors[index])
        if partners[index] >= 0:
            obj["ellipsdf_mirror"] = names[int(partners[index])]
        if len(obj.material_slots) == 0:
            obj.data.materials.append(material)
        obj.material_slots[0].link = 'OBJECT'
        obj.material_slots[0].material = material
        modifier = obj.modifiers.new(MODIFIER, 'NODES')
        modifier.node_group = group
        for column, identifier in enumerate(identifiers):
            modifier[identifier] = float(exponents[0, index, column])
        obj.location = location[0, index]
        obj.rotation_quaternion = rotation[0, index]
        obj.scale = scale[0, index]
        if recording.frame_count > 1:
            for axis in range(3):
                _write_channel(obj, "location", axis, frames, location[:, index, axis])
                _write_channel(obj, "scale", axis, frames, scale[:, index, axis])
            for axis in range(4):
                _write_channel(obj, "rotation_quaternion", axis, frames, rotation[:, index, axis])
            if np.ptp(exponents[:, index], axis=0).max() > 1e-6:
                for column, identifier in enumerate(identifiers):
                    _write_channel(obj, f'modifiers["{MODIFIER}"]["{identifier}"]', -1, frames,
                                   exponents[:, index, column])
        objects.append(obj)
    return objects


def import_recording(context, filepath, frame_start=None, set_scene=True, segments=None):
    """Build a take: one collection with Bodies / Simulation / Primitives sub-collections."""
    _ensure_object_mode(context)
    path = Path(filepath)
    recording = rd.read_recording(path)
    scene = context.scene
    frame_start = int(scene.frame_start if frame_start is None else frame_start)
    segments = int(segments or getattr(scene, "ellipsdf_resolution", 24))
    root = bpy.data.collections.new(path.stem)
    scene.collection.children.link(root)
    root["ellipsdf_recording"] = str(path)
    cache_dir = _recording_cache_dir(path) if recording.frame_count > 1 else None
    groups = {}
    built = []
    for mesh in recording.meshes:
        kind = mesh.kind if mesh.kind in RECORDING_KIND_LABELS else "simulation"
        if kind not in groups:
            groups[kind] = _child_collection(root, f"{path.stem} {RECORDING_KIND_LABELS[kind]}")
        built.append(_build_recording_mesh(recording, mesh, groups[kind], cache_dir, frame_start))
    if recording.primitive_count:
        primitives = _child_collection(root, f"{path.stem} {RECORDING_KIND_LABELS['primitives']}")
        built += _build_recording_primitives(recording, primitives, frame_start, segments)
    if set_scene:
        scene.render.fps = recording.fps
        scene.render.fps_base = 1.0
        scene.frame_start = frame_start
        scene.frame_end = frame_start + max(recording.frame_count, 1) - 1
        scene.frame_set(frame_start)
    for obj in context.view_layer.objects.selected:
        obj.select_set(False)
    for obj in built:
        obj.select_set(True)
    if built:
        context.view_layer.objects.active = built[0]
    notes = [f"{m.name}: {m.note}" for m in recording.meshes if m.note]
    return root, recording, notes


# ── bake ────────────────────────────────────────────────────────────────────

def _fcurves(obj):
    animation = obj.animation_data
    slot = getattr(animation, "action_slot", None)
    if slot is not None:
        try:
            from bpy_extras import anim_utils
            channelbag = anim_utils.action_get_channelbag_for_slot(animation.action, slot)
            if channelbag is not None:
                return channelbag.fcurves
        except (ImportError, AttributeError):
            pass
    return animation.action.fcurves


def _write_channel(obj, data_path, index, frames, values):
    obj.keyframe_insert(data_path=data_path, index=index, frame=float(frames[0]))
    curve = _fcurves(obj).find(data_path, index=max(index, 0))
    points = curve.keyframe_points
    points.clear()
    points.add(len(frames))
    co = np.empty((len(frames), 2), dtype=np.float32)
    co[:, 0], co[:, 1] = frames, values
    points.foreach_set("co", co.ravel())
    curve.update()


def bake_set(context, collection, frames):
    scene = context.scene
    settings = collection.ellipsdf
    settings.live = False
    original = scene.frame_current
    results = []
    try:
        for frame in frames:
            scene.frame_set(int(frame))
            _binding, result = evaluate_set(collection, context.evaluated_depsgraph_get())
            results.append(result)
    finally:
        scene.frame_set(original)
    centers = np.array([r[0] for r in results])                 # (F, N, 3)
    rotations = np.array([r[1] for r in results])               # (F, N, 4) xyzw
    radii = np.array([r[2] for r in results])
    exponents = np.array([r[3] for r in results])
    # Continuous quaternion signs, so interpolation never takes the long way round.
    for f in range(1, len(rotations)):
        flip = np.sum(rotations[f] * rotations[f - 1], axis=-1) < 0
        rotations[f, flip] *= -1.0
    wxyz = rotations[..., [3, 0, 1, 2]]
    group = bpy.data.node_groups.get(NODE_GROUP)
    identifiers = exponent_identifiers(group)
    frames = np.asarray(list(frames), dtype=np.float64)
    for index, obj in set_objects(collection).items():
        obj.animation_data_clear()
        for axis in range(3):
            _write_channel(obj, "location", axis, frames, centers[:, index, axis])
            _write_channel(obj, "scale", axis, frames, radii[:, index, axis])
        for axis in range(4):
            _write_channel(obj, "rotation_quaternion", axis, frames, wxyz[:, index, axis])
        if np.any(np.abs(exponents[:, index] - 1.0) > 1e-7):       # ellipsoids keep exponent 1
            for column, identifier in enumerate(identifiers):
                _write_channel(obj, f'modifiers["{MODIFIER}"]["{identifier}"]', -1, frames,
                               exponents[:, index, column])
    return len(frames)


# ── operators ───────────────────────────────────────────────────────────────

_armature_items_cache = []


def _armature_items(self, context):
    items = [(AUTO_ARMATURE, "Auto", "The active armature, or the one whose bones match best")]
    if context is not None and context.scene is not None:
        items += [(o.name, o.name, "") for o in context.scene.objects if o.type == 'ARMATURE']
    _armature_items_cache[:] = items
    return _armature_items_cache


def _set_from_operator(op, context):
    collection = bpy.data.collections.get(op.collection) if op.collection else None
    if collection is None and context.active_object is not None:
        collection = next((c for c in context.active_object.users_collection if c.ellipsdf.is_set), None)
    if collection is None or not collection.ellipsdf.is_set:
        sets = set_collections(context.scene)
        collection = sets[0] if len(sets) == 1 else None
    return collection


class ELLIPSDF_OT_import_primitive_set(bpy.types.Operator, ImportHelper):
    """Import an EllipSDF primitive set (JSON saved for Unity) onto an armature"""
    bl_idname = "import_scene.ellipsdf_primitive_set"
    bl_label = "Import EllipSDF Primitive Set"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})
    armature: EnumProperty(name="Armature", items=_armature_items,
                           description="Armature of the model the set was saved from")
    conversion: EnumProperty(name="Handedness", items=CONVERSION_ITEMS, default="AUTO")
    apply_curves: BoolProperty(name="Joint Curves", default=True,
                               description="Reshape the primitives from the joint rotations")
    smooth_attachments: BoolProperty(name="Smooth Attachments", default=True,
                                     description="Blend multi-bone primitives between their bones")
    live: BoolProperty(name="Follow Animation", default=True,
                       description="Update the primitives on every frame and pose change")

    def execute(self, context):
        armature = None if self.armature == AUTO_ARMATURE else context.scene.objects.get(self.armature)
        try:
            collection = import_primitive_set(context, self.filepath, armature, self.conversion,
                                              self.apply_curves, self.smooth_attachments, self.live)
        except (OSError, PrimitiveSetError, rt.BindingError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        settings = collection.ellipsdf
        self.report({'INFO'}, f"{settings.summary} → '{settings.armature.name}'. "
                              + " ".join(settings.report.splitlines()[:3]))
        return {'FINISHED'}


class ELLIPSDF_OT_import_figure(bpy.types.Operator, ImportHelper):
    """Import an EllipSDF figure (.ellipsdf): character, motion and primitives in one go.
With your own matching character selected, only the primitives go onto it"""
    bl_idname = "import_scene.ellipsdf_figure"
    bl_label = "Import EllipSDF Figure"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".ellipsdf"
    filter_glob: StringProperty(default="*.ellipsdf;*.json", options={'HIDDEN'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    onto_selected: BoolProperty(
        name="Onto Selected Character", default=True,
        description="With a matching armature (or its mesh) selected, put only the primitives on it "
                    "instead of bringing the file's own character")

    def invoke(self, context, event):
        if self.filepath or (self.directory and len(self.files)):      # dropped on the window
            return self.execute(context)
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        if self.directory and len(self.files):
            paths = [Path(self.directory, item.name) for item in self.files if item.name]
        else:
            paths = [Path(self.filepath)]
        imported = []
        for path in paths:
            try:
                collection = import_figure(context, path, self.onto_selected)
            except (OSError, PrimitiveSetError, fd.FigureError, rt.BindingError) as exc:
                self.report({'ERROR'}, f"{path.name}: {exc}")
                return {'CANCELLED'} if not imported else {'FINISHED'}
            imported.append(collection)
        settings = imported[-1].ellipsdf
        self.report({'INFO'}, f"{settings.summary} → '{settings.armature.name}'")
        return {'FINISHED'}


class ELLIPSDF_FH_figure(bpy.types.FileHandler):
    bl_idname = "ELLIPSDF_FH_figure"
    bl_label = "EllipSDF Figure"
    bl_import_operator = ELLIPSDF_OT_import_figure.bl_idname
    bl_file_extensions = ".ellipsdf"

    @classmethod
    def poll_drop(cls, context):
        return context.area is not None and context.area.type in {'VIEW_3D', 'OUTLINER'}


class ELLIPSDF_OT_import_recording(bpy.types.Operator, ImportHelper):
    """Import a Unity scene recording (.ellipsdfrec): animated bodies, simulation meshes and
superquadrics, keyed per frame"""
    bl_idname = "import_scene.ellipsdf_recording"
    bl_label = "Import EllipSDF Recording"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = rd.EXTENSION
    filter_glob: StringProperty(default="*" + rd.EXTENSION, options={'HIDDEN'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    set_scene: BoolProperty(
        name="Set Frame Range and FPS", default=True,
        description="Match the scene's frame rate and end frame to the recording")

    def invoke(self, context, event):
        if self.filepath or (self.directory and len(self.files)):      # dropped on the window
            return self.execute(context)
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        if self.directory and len(self.files):
            paths = [Path(self.directory, item.name) for item in self.files if item.name]
        else:
            paths = [Path(self.filepath)]
        summary = ""
        for path in paths:
            try:
                root, recording, notes = import_recording(context, path, set_scene=self.set_scene)
            except (OSError, rd.RecordingError) as exc:
                self.report({'ERROR'}, f"{path.name}: {exc}")
                return {'CANCELLED'}
            for note in notes:
                self.report({'WARNING'}, note)
            summary = (f"'{root.name}': {len(recording.meshes)} meshes, {recording.primitive_count} primitives, "
                       f"{recording.frame_count} frames at {recording.fps} fps")
        self.report({'INFO'}, summary)
        return {'FINISHED'}


class ELLIPSDF_FH_recording(bpy.types.FileHandler):
    bl_idname = "ELLIPSDF_FH_recording"
    bl_label = "EllipSDF Recording"
    bl_import_operator = ELLIPSDF_OT_import_recording.bl_idname
    bl_file_extensions = rd.EXTENSION

    @classmethod
    def poll_drop(cls, context):
        return context.area is not None and context.area.type in {'VIEW_3D', 'OUTLINER'}


class _SetOperator:
    collection: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def target(self, context):
        collection = _set_from_operator(self, context)
        if collection is None:
            self.report({'ERROR'}, "Select a primitive of the set (or pick the set in the EllipSDF panel)")
        return collection


class ELLIPSDF_OT_update(_SetOperator, bpy.types.Operator):
    """Measure the binding again and move the primitives to the current pose"""
    bl_idname = "ellipsdf.update_set"
    bl_label = "Update"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        _bindings.pop(collection.session_uid, None)
        try:
            assign_material(collection)
            apply_animation(collection, context.scene)
            update_set(collection, context.evaluated_depsgraph_get())
        except (PrimitiveSetError, rt.BindingError) as exc:
            _errors[collection.session_uid] = str(exc)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class ELLIPSDF_OT_reload(_SetOperator, bpy.types.Operator):
    """Read the set's JSON file again (after saving it anew in the EllipSDF app)"""
    bl_idname = "ellipsdf.reload_set"
    bl_label = "Reload File"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        try:
            reload_primitive_set(context, collection)
        except (OSError, PrimitiveSetError, rt.BindingError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, collection.ellipsdf.summary)
        return {'FINISHED'}


class ELLIPSDF_OT_bake(_SetOperator, bpy.types.Operator):
    """Write the primitives' motion and shape as keyframes and stop following the armature"""
    bl_idname = "ellipsdf.bake_set"
    bl_label = "Bake to Keyframes"
    bl_options = {'REGISTER', 'UNDO'}

    frame_start: IntProperty(name="Start")
    frame_end: IntProperty(name="End")
    frame_step: IntProperty(name="Step", default=1, min=1)

    def invoke(self, context, event):
        scene = context.scene
        self.frame_start, self.frame_end = scene.frame_start, scene.frame_end
        armature, action = None, None
        collection = _set_from_operator(self, context)
        if collection is not None:
            armature = collection.ellipsdf.armature
            action = collection.ellipsdf.action
        if action is None and armature is not None and armature.animation_data is not None:
            action = armature.animation_data.action
        if action is not None and (collection is None or collection.ellipsdf.time_offset == 0):
            self.frame_start, self.frame_end = (int(v) for v in action.frame_range)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        if self.frame_end < self.frame_start:
            self.report({'ERROR'}, "The end frame lies before the start frame")
            return {'CANCELLED'}
        try:
            count = bake_set(context, collection, range(self.frame_start, self.frame_end + 1, self.frame_step))
        except (PrimitiveSetError, rt.BindingError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Baked {count} frames of {len(set_objects(collection))} primitives")
        return {'FINISHED'}


class ELLIPSDF_OT_clear_bake(_SetOperator, bpy.types.Operator):
    """Remove the baked keyframes and follow the armature live again"""
    bl_idname = "ellipsdf.clear_bake"
    bl_label = "Clear Bake"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        for obj in set_objects(collection).values():
            obj.animation_data_clear()
        collection.ellipsdf.live = True
        return {'FINISHED'}


class ELLIPSDF_OT_load_animation(_SetOperator, bpy.types.Operator, ImportHelper):
    """Load the animation of an FBX file (e.g. a Mixamo download) onto the figure.
Only the animation is kept; bone names are matched without their 'mixamorig…:' prefix"""
    bl_idname = "ellipsdf.load_animation"
    bl_label = "Load Animation"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={'HIDDEN'})
    all_figures: BoolProperty(name="All Figures", default=True,
                              description="Give the animation to every EllipSDF figure with the same "
                                          "skeleton (their time offsets keep the same share of the animation)")
    frame_range: BoolProperty(name="Set Frame Range", default=True,
                              description="Set the scene's start and end frame to the animation")

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        try:
            action, info, targets = load_animation(context, collection, self.filepath,
                                                   self.all_figures, self.frame_range)
        except (AnimationImportError, PrimitiveSetError, rt.BindingError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        first, length = action_span(action)
        message = (f"'{action.name}' (frames {int(first)}–{int(round(first + length))}) on "
                   f"{len(targets)} figure{'s' if len(targets) != 1 else ''}")
        if info["renamed"]:
            message += f"; {info['renamed']} channels renamed to this skeleton's bones"
        if info["unmatched"]:
            message += f"; no bone for {len(info['unmatched'])}: {', '.join(info['unmatched'][:3])}"
        if info["fps_changed"]:
            message += f"; scene frame rate set to the file's {context.scene.render.fps} fps"
        self.report({'WARNING'} if info["unmatched"] else {'INFO'}, message)
        return {'FINISHED'}


class ELLIPSDF_OT_duplicate_figure(_SetOperator, bpy.types.Operator):
    """Copy the figure (armature, model and primitives) side by side; each copy can show
another moment of the animation"""
    bl_idname = "ellipsdf.duplicate_figure"
    bl_label = "Duplicate Figure"
    bl_options = {'REGISTER', 'UNDO'}

    copies: IntProperty(name="Copies", default=3, min=1, max=32,
                        description="Number of new figures")
    spacing: FloatProperty(name="Spacing", default=0.0, min=0.0, subtype='DISTANCE',
                           description="Distance between neighbours along X (0: from the figure's size)")
    stagger: BoolProperty(name="Spread Over Animation", default=True,
                          description="Spread the figures' time offsets evenly over the animation")
    center: BoolProperty(name="Center Row", default=True,
                         description="Arrange the row around the original figure's place")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        try:
            figures = duplicate_figure(context, collection, self.copies, self.spacing,
                                       self.stagger, self.center)
        except (PrimitiveSetError, rt.BindingError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        offsets = ", ".join(str(f.ellipsdf.time_offset) for f in figures)
        self.report({'INFO'}, f"{len(figures)} figures; time offsets {offsets}")
        return {'FINISHED'}


class ELLIPSDF_OT_remove(_SetOperator, bpy.types.Operator):
    """Delete the set's primitives, its collection and its stored JSON"""
    bl_idname = "ellipsdf.remove_set"
    bl_label = "Remove Set"
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        collection = self.target(context)
        if collection is None:
            return {'CANCELLED'}
        source = collection.ellipsdf.source
        for obj in list(collection.objects):
            if obj.ellipsdf_primitive_id >= 0:
                bpy.data.objects.remove(obj, do_unlink=True)
        _bindings.pop(collection.session_uid, None)
        _errors.pop(collection.session_uid, None)
        bpy.data.collections.remove(collection)
        if source is not None and not any(c.ellipsdf.is_set and c.ellipsdf.source == source
                                          for c in bpy.data.collections):
            bpy.data.texts.remove(source)
        return {'FINISHED'}


# ── UI ──────────────────────────────────────────────────────────────────────

class VIEW3D_PT_ellipsdf_primitive_sets(bpy.types.Panel):
    bl_label = "EllipSDF Primitive Sets"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "EllipSDF"

    def draw(self, context):
        layout = self.layout
        layout.operator(ELLIPSDF_OT_import_primitive_set.bl_idname, text="Import Primitive Set…",
                        icon='IMPORT')
        layout.prop(context.scene, "ellipsdf_resolution")
        for collection in set_collections(context.scene):
            settings = collection.ellipsdf
            box = layout.box()
            box.label(text=collection.name, icon='OUTLINER_COLLECTION')
            if settings.summary:
                box.label(text=settings.summary)
            box.prop(settings, "armature")
            box.prop(settings, "material")
            column = box.column(align=True)
            column.prop(settings, "action")
            armature = settings.armature
            if settings.action is None and armature is not None and armature.animation_data is not None \
                    and armature.animation_data.action is not None:
                column.label(text=f"Armature plays '{armature.animation_data.action.name}'", icon='INFO')
            row = column.row(align=True)
            row.prop(settings, "time_offset")
            row.prop(settings, "loop", toggle=True)
            row = box.row(align=True)
            row.operator(ELLIPSDF_OT_load_animation.bl_idname, text="Load Animation…",
                         icon='ARMATURE_DATA').collection = collection.name
            row.operator(ELLIPSDF_OT_duplicate_figure.bl_idname, text="Duplicate…",
                         icon='DUPLICATE').collection = collection.name
            row = box.row(align=True)
            row.prop(settings, "live", toggle=True)
            row.prop(settings, "apply_curves", toggle=True)
            box.prop(settings, "smooth_attachments")
            box.prop(settings, "conversion")
            row = box.row(align=True)
            for operator, icon in ((ELLIPSDF_OT_update, 'FILE_REFRESH'), (ELLIPSDF_OT_bake, 'KEYINGSET'),
                                   (ELLIPSDF_OT_clear_bake, 'KEY_DEHLT')):
                row.operator(operator.bl_idname, icon=icon).collection = collection.name
            row = box.row(align=True)
            row.operator(ELLIPSDF_OT_reload.bl_idname, icon='FILE').collection = collection.name
            row.operator(ELLIPSDF_OT_remove.bl_idname, icon='TRASH').collection = collection.name
            error = _errors.get(collection.session_uid)
            column = box.column(align=True)
            if error:
                column.alert = True
                column.label(text=error, icon='ERROR')
            for line in settings.report.splitlines():
                column.label(text=line)


def _menu_import(self, context):
    self.layout.operator(ELLIPSDF_OT_import_figure.bl_idname, text="EllipSDF Figure (.ellipsdf)")
    self.layout.operator(ELLIPSDF_OT_import_primitive_set.bl_idname, text="EllipSDF Primitive Set (.json)")
    self.layout.operator(ELLIPSDF_OT_import_recording.bl_idname, text="EllipSDF Unity Recording (.ellipsdfrec)")


# ── registration ────────────────────────────────────────────────────────────

CLASSES = (
    EllipSDFSetSettings,
    ELLIPSDF_OT_import_primitive_set,
    ELLIPSDF_OT_import_figure,
    ELLIPSDF_FH_figure,
    ELLIPSDF_OT_import_recording,
    ELLIPSDF_FH_recording,
    ELLIPSDF_OT_update,
    ELLIPSDF_OT_reload,
    ELLIPSDF_OT_bake,
    ELLIPSDF_OT_clear_bake,
    ELLIPSDF_OT_load_animation,
    ELLIPSDF_OT_duplicate_figure,
    ELLIPSDF_OT_remove,
    VIEW3D_PT_ellipsdf_primitive_sets,
)

HANDLERS = (
    (bpy.app.handlers.frame_change_post, _on_frame_change),
    (bpy.app.handlers.depsgraph_update_post, _on_depsgraph_update),
    (bpy.app.handlers.load_post, _on_load),
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Collection.ellipsdf = PointerProperty(type=EllipSDFSetSettings)
    bpy.types.Object.ellipsdf_primitive_id = IntProperty(name="EllipSDF Primitive", default=-1,
                                                         options={'HIDDEN'})
    bpy.types.Scene.ellipsdf_resolution = IntProperty(
        name="Resolution", default=24, min=8, max=96, update=_resolution_changed,
        description="Segments of every superquadric (rings: half); higher is smoother and slower")
    bpy.types.TOPBAR_MT_file_import.append(_menu_import)
    for handlers, function in HANDLERS:
        if function not in handlers:
            handlers.append(function)
    # Sets made by an older version in the open file (data access is restricted during register).
    bpy.app.timers.register(_migrate_after_register, first_interval=0.2)


def unregister():
    for timer in (_migrate_after_register, _deferred_update):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    _pending_armatures.clear()
    for handlers, function in HANDLERS:
        while function in handlers:
            handlers.remove(function)
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import)
    del bpy.types.Scene.ellipsdf_resolution
    del bpy.types.Object.ellipsdf_primitive_id
    del bpy.types.Collection.ellipsdf
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _bindings.clear()
    _errors.clear()
