"""Check the add-on's figure tools inside Blender (headless): material, Load Animation, Duplicate.

Run with Blender's own Python::

    blender --background --factory-startup --python tools/blender_figure_tools_check.py

It imports T-Pose.fbx and the joint-function set, then checks:

* old files: a version-1 node group (material set inside Geometry Nodes) is migrated in place;
* material: every primitive has an object-linked slot with the set's material, and a
  Workbench render shows a newly chosen material;
* Load Animation (Dancing.fbx): only the action stays, it plays through the set's NLA
  strip, and channels with another Mixamo prefix are renamed to the armature's bones;
* Duplicate Figure (3 copies): four figures in a row whose poses and primitives at frame
  f equal the original's at frame f + offset (wrapped), also after loading another
  animation (Fight Idle.fbx) onto all figures.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))

import ellipsdf_primitive_set  # noqa: E402
from ellipsdf_primitive_set import blender_addon as addon  # noqa: E402

TPOSE = ROOT / "meshes" / "T-Pose.fbx"
DANCING = ROOT / "meshes" / "Dancing.fbx"
FIGHT = ROOT / "meshes" / "Fight Idle.fbx"
SET = ROOT / "primitive_sets" / "T-Pose_joint_functions.json"


def data_counts():
    return {kind: len(getattr(bpy.data, kind)) for kind in ("objects", "meshes", "armatures", "materials",
                                                            "images", "actions")}


def pose_of(armature):
    evaluated = armature.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([bone.matrix for bone in evaluated.pose.bones]).reshape(-1, 4, 4)


def primitive_state(collection):
    objects = addon.set_objects(collection)
    return np.array([[*obj.location, *obj.scale, *obj.rotation_quaternion]
                     for _index, obj in sorted(objects.items())])


def check_material(collection):
    material = collection.ellipsdf.material
    for obj in addon.set_objects(collection).values():
        slot = obj.material_slots[0]
        assert slot.link == 'OBJECT' and slot.material == material, (obj.name, slot.link, slot.material)
    group = bpy.data.node_groups[addon.NODE_GROUP]
    assert not any(n.bl_idname == 'GeometryNodeSetMaterial' for n in group.nodes)


def render_colour_share(scene, colour):
    """Share of pixels of a flat Workbench render that have *colour* (the material colour)."""
    path = Path(tempfile.gettempdir()) / "ellipsdf_material_check.png"
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'FLAT'
    scene.display.shading.color_type = 'MATERIAL'
    scene.view_settings.view_transform = 'Standard'          # colours as they are
    scene.render.resolution_x = scene.render.resolution_y = 96
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.array(image.pixels[:]).reshape(-1, 4)[:, :3]
    bpy.data.images.remove(image)
    colours, counts = np.unique(np.round(pixels, 2), axis=0, return_counts=True)
    print("  most common render colours:", [(tuple(c), n) for c, n in
                                            sorted(zip(colours.tolist(), counts), key=lambda t: -t[1])[:4]])
    return float(np.mean(np.all(np.abs(pixels - np.array(colour)) < 0.05, axis=1)))


def main():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    ellipsdf_primitive_set.register()
    try:
        run()
    finally:
        ellipsdf_primitive_set.unregister()


def run():
    context = bpy.context
    scene = context.scene
    bpy.ops.import_scene.fbx(filepath=str(TPOSE))
    armature = next(o for o in scene.objects if o.type == 'ARMATURE')
    meshes = addon.figure_meshes(armature, scene)
    context.view_layer.objects.active = armature
    collection = addon.import_primitive_set(context, str(SET))
    print(f"set '{collection.name}': {len(addon.set_objects(collection))} primitives on '{armature.name}', "
          f"model meshes {[m.name for m in meshes]}")

    # ── migration of a version-1 node group ────────────────────────────────
    group = bpy.data.node_groups[addon.NODE_GROUP]
    output = next(n for n in group.nodes if n.bl_idname == 'NodeGroupOutput')
    smooth = next(n for n in group.nodes if n.bl_idname == 'GeometryNodeSetShadeSmooth')
    old = group.nodes.new('GeometryNodeSetMaterial')
    group.links.new(smooth.outputs["Geometry"], old.inputs["Geometry"])
    group.links.new(old.outputs["Geometry"], output.inputs[0])
    group["ellipsdf_version"] = 1
    identifiers = addon.exponent_identifiers(group)
    for obj in addon.set_objects(collection).values():
        obj.material_slots[0].link = 'DATA'
    collection.ellipsdf.material = None
    addon.migrate_file()
    assert group.get("ellipsdf_version") == addon.NODE_GROUP_VERSION
    assert output.inputs[0].links[0].from_node == smooth
    assert addon.exponent_identifiers(group) == identifiers, "socket identifiers changed"
    check_material(collection)
    print("migration: v1 group fixed in place (sockets kept), slots object-linked")

    # ── material in a render ───────────────────────────────────────────────
    red = bpy.data.materials.new("Check Red")
    red.diffuse_color = (1.0, 0.0, 0.0, 1.0)
    collection.ellipsdf.material = red
    check_material(collection)
    for mesh in meshes:
        mesh.hide_render = True
    camera_data = bpy.data.cameras.new("Check Camera")
    camera = bpy.data.objects.new("Check Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = (0.0, -4.0, 1.0)
    camera.rotation_euler = (np.pi / 2, 0.0, 0.0)
    share = render_colour_share(scene, (1.0, 0.0, 0.0))
    print(f"material: {share:.1%} of the render has the set material's colour")
    assert share > 0.01
    collection.ellipsdf.material = addon.ensure_material()
    for mesh in meshes:
        mesh.hide_render = False

    # ── Load Animation ──────────────────────────────────────────────────────
    before = data_counts()
    result = bpy.ops.ellipsdf.load_animation(filepath=str(DANCING), collection=collection.name)
    assert result == {'FINISHED'}, result
    after = data_counts()
    action = collection.ellipsdf.action
    print(f"load animation: '{action.name}' frames {tuple(action.frame_range)}, data counts {before} -> {after}")
    assert action.name == "Dancing"
    assert {k: after[k] - before[k] for k in after} == {"objects": 0, "meshes": 0, "armatures": 0,
                                                       "materials": 0, "images": 0, "actions": 1}
    animation = armature.animation_data
    assert animation.action is None
    track = animation.nla_tracks[addon.NLA_TRACK]
    assert track.strips[0].action == action
    assert (scene.frame_start, scene.frame_end) == (1, 244)
    scene.frame_set(1)
    first = primitive_state(collection)
    scene.frame_set(120)
    assert np.abs(primitive_state(collection) - first).max() > 1e-2, "primitives do not move"

    # Other Mixamo prefix: channels are renamed to this armature's bones.
    foreign = action.copy()
    for curve in addon.action_fcurves(foreign):
        curve.data_path = curve.data_path.replace('"mixamorig1:', '"mixamorig:')
    channels, renamed, unmatched = addon.remap_action_bones(foreign, armature)
    print(f"prefix remap: {renamed}/{channels} channels renamed, unmatched {unmatched}")
    assert channels > 0 and renamed == channels and not unmatched
    assert all(addon._BONE_PATH.match(c.data_path) is None or
               addon._BONE_PATH.match(c.data_path).group(1) in armature.data.bones
               for c in addon.action_fcurves(foreign))
    bpy.data.actions.remove(foreign)

    # ── Duplicate Figure ────────────────────────────────────────────────────
    meshes[0].hide_set(True)                     # copies take over the view-layer visibility
    result = bpy.ops.ellipsdf.duplicate_figure(collection=collection.name, copies=3)
    assert result == {'FINISHED'}, result
    figures = [c for c in addon.set_collections(scene)]
    figures.sort(key=lambda c: c.ellipsdf.armature.matrix_world.translation.x)
    armatures = [c.ellipsdf.armature for c in figures]
    offsets = [c.ellipsdf.time_offset for c in figures]
    xs = [a.matrix_world.translation.x for a in armatures]
    print(f"duplicate: {len(figures)} figures at x = {[round(x, 3) for x in xs]}, offsets {offsets}, "
          f"model meshes {sum(len(addon.figure_meshes(a, scene)) for a in armatures)}")
    assert len(figures) == 4 and len({a.name for a in armatures}) == 4
    assert abs(sum(xs)) < 1e-4, "row not centred"
    assert all(m.hide_get() for a in armatures for m in addon.figure_meshes(a, scene)), "visibility not copied"
    assert len(set(offsets)) == 4
    check_poses(scene, figures, "Dancing")

    # ── another animation onto all figures keeps the relative offsets ──────
    objects = len(bpy.data.objects)
    old_offsets = [c.ellipsdf.time_offset for c in figures]
    result = bpy.ops.ellipsdf.load_animation(filepath=str(FIGHT), collection=figures[0].name)
    assert result == {'FINISHED'}, result
    names = {c.ellipsdf.action.name for c in figures}
    _first, length = addon.action_span(figures[0].ellipsdf.action)
    new_offsets = [c.ellipsdf.time_offset for c in figures]
    print(f"load on all figures: actions {names} ({length:.0f} frames), offsets {old_offsets} -> "
          f"{new_offsets}, objects {objects} -> {len(bpy.data.objects)}")
    assert names == {"Fight Idle"} and len(bpy.data.objects) == objects
    assert all(abs(n - round(o * length / 243.0)) <= 1 for o, n in zip(old_offsets, new_offsets))
    check_poses(scene, figures, "Fight Idle")
    print("OK")


def check_poses(scene, figures, label):
    """Figure k at frame f shows the original at frame f + offset_k (looping)."""
    original = figures[0]
    worst_pose = worst_primitives = 0.0
    for frame in (1, 37, 150, scene.frame_end):
        scene.frame_set(frame)
        states = [(pose_of(c.ellipsdf.armature), primitive_state(c)) for c in figures]
        for figure, (pose, prims) in zip(figures, states):
            shifted = frame + figure.ellipsdf.time_offset - original.ellipsdf.time_offset
            scene.frame_set(shifted)
            worst_pose = max(worst_pose, float(np.abs(pose_of(original.ellipsdf.armature) - pose).max()))
            worst_primitives = max(worst_primitives, float(np.abs(primitive_state(original) - prims).max()))
            scene.frame_set(frame)
    distinct = np.abs(primitive_state(figures[0]) - primitive_state(figures[2])).max()
    print(f"{label}: figure k at f == original at f + offset: pose {worst_pose:.2e}, "
          f"primitives {worst_primitives:.2e}; figures 1 vs 3 differ by {distinct:.3f}")
    assert worst_pose < 1e-4 and worst_primitives < 1e-3
    assert distinct > 1e-2


main()
