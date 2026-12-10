"""Teaser renders of the superquadric avatar with Blender (Cycles).

    "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --background --factory-startup \
        --python scripts/blender_teaser.py -- --fbx <fbx> --set <primitive set json> --frame N \
        --view full|arm --out <png> [--samples 128]

Uses the EllipSDF Blender add-on of the repository (blender/ellipsdf_primitive_set) to place
the primitives on the armature, with the set's joint functions applied at the chosen frame.
The skinned mesh is hidden; only the superquadrics are rendered (transparent background).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF")
sys.path.insert(0, str(REPO / "blender"))

import ellipsdf_primitive_set  # noqa: E402
from ellipsdf_primitive_set import blender_addon as addon  # noqa: E402

# Pastel versions of the thesis palette (35 % mix with white) plus two neutral warm tones.
PALETTE = ["#F58F8E", "#F2C48B", "#93C7AD", "#A3C6D9", "#E8C9A0", "#F2A9B5", "#8FC9C4", "#C7B3DE"]


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--fbx", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--frame", type=int, default=0)       # 0: rest (bind) pose
    p.add_argument("--view", default="full", choices=["full", "arm", "hip"])
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--res", type=int, default=1400)       # longer image side in pixels
    p.add_argument("--azim", type=float, default=20.0)
    p.add_argument("--no-curves", action="store_true")
    p.add_argument("--fix-root", action="store_true")    # mute the root bone (tilts posed characters)
    p.add_argument("--face-camera", action="store_true") # keep the full motion, turn camera and lights
    p.add_argument("--colors", default="")             # JSON {primitive id: "#rrggbb"}
    p.add_argument("--sample", type=int, default=-1)    # clip sample at 30 fps (overrides --frame)
    p.add_argument("--sample-list", default="")         # several samples in one session; --out with {k}
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--segments", type=int, default=72)  # tessellation of every superquadric
    return p.parse_args(argv)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(((int(h[i:i + 2], 16) / 255.0) ** 2.2) for i in (0, 2, 4)) + (1.0,)


def primitive_material(fixed=False):
    mat = bpy.data.materials.new("DPC primitive")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    info = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    elements = ramp.color_ramp.elements
    while len(elements) < len(PALETTE):
        elements.new(0.5)
    for k, (el, c) in enumerate(zip(elements, PALETTE)):
        el.position = k / len(PALETTE)
        el.color = hex_rgb(c)
    if fixed:                                       # per-object color (symmetric assignment)
        nt.links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(info.outputs["Random"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.45
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.15
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_render(a):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == kind
            if any(d.use for d in prefs.devices):
                scene.cycles.device = "GPU"
                break
        except Exception:  # noqa: BLE001
            continue
    scene.cycles.samples = a.samples
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.35
    world = bpy.data.worlds.new("white") if scene.world is None else scene.world
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.3


def bounds(objects):
    """Bounds of the evaluated surfaces (bound_box of a rotated primitive reaches too far, which
    put the ground below the feet)."""
    import numpy as np
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        if not len(co):
            continue
        co = co.reshape(-1, 3)
        m = np.array(ev.matrix_world)
        w = co @ m[:3, :3].T + m[:3, 3]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    return Vector(lo), Vector(hi)


YAW = 0.0   # heading of the character (rad); camera and lights turn with it


def turned(v):
    c, s = math.cos(YAW), math.sin(YAW)
    return Vector((c * v.x - s * v.y, s * v.x + c * v.y, v.z))


def add_lights(center, size):
    key = bpy.data.lights.new("key", "AREA")
    key.energy = 140 * size ** 2
    key.size = size * 1.2
    obj = bpy.data.objects.new("key", key)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = center + turned(Vector((-1.2, -2.0, 2.2))) * size
    obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()
    fill = bpy.data.lights.new("fill", "AREA")
    fill.energy = 45 * size ** 2
    fill.size = size * 2.0
    obj2 = bpy.data.objects.new("fill", fill)
    bpy.context.scene.collection.objects.link(obj2)
    obj2.location = center + turned(Vector((1.8, -1.2, 0.8))) * size
    obj2.rotation_euler = (center - obj2.location).to_track_quat("-Z", "Y").to_euler()


def add_camera(target, distance, azim, elev, ortho_scale, aspect, a):
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = ortho_scale
    obj = bpy.data.objects.new("cam", cam)
    bpy.context.scene.collection.objects.link(obj)
    az, el = math.radians(azim) + YAW, math.radians(elev)
    direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    obj.location = target + direction * distance
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = obj
    r = bpy.context.scene.render
    if aspect >= 1:
        r.resolution_x, r.resolution_y = a.res, int(a.res / aspect)
    else:
        r.resolution_x, r.resolution_y = int(a.res * aspect), a.res
    r.resolution_percentage = 100


def add_ground(lo, hi):
    center = (lo + hi) / 2
    size = max(hi.x - lo.x, hi.y - lo.y) * 0.9
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=size / 2, fill_type="NGON", location=(center.x, center.y, lo.z))
    plane = bpy.context.active_object
    plane.is_shadow_catcher = True


def main():
    global NO_CURVES, YAW
    a = args()
    NO_CURVES = a.no_curves
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    ellipsdf_primitive_set.register()
    scene = bpy.context.scene
    scene.ellipsdf_resolution = a.segments
    bpy.ops.import_scene.fbx(filepath=a.fbx)
    armature = next(o for o in scene.objects if o.type == "ARMATURE")
    for o in scene.objects:
        if o.type == "MESH":
            o.hide_render = True
    action = armature.animation_data.action if armature.animation_data else None
    start = int(action.frame_range[0]) if action else scene.frame_start
    bpy.context.view_layer.objects.active = armature
    if a.frame == 0 and a.sample < 0 and not a.sample_list and armature.animation_data:
        armature.animation_data.action = None              # bind pose
        for pb in armature.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_euler = (0, 0, 0)
            pb.scale = (1, 1, 1)
    if a.fix_root and armature.animation_data and armature.animation_data.action:
        root = next(b.name for b in armature.pose.bones if b.parent is None)
        for fc in armature.animation_data.action.fcurves:
            if f'pose.bones["{root}"]' in fc.data_path:
                fc.mute = True
        armature.pose.bones[root].location = (0, 0, 0)
        armature.pose.bones[root].rotation_quaternion = (1, 0, 0, 0)
        armature.pose.bones[root].rotation_euler = (0, 0, 0)
    scene.frame_set(start)
    collection = addon.import_primitive_set(bpy.context, a.set)
    collection.ellipsdf.apply_curves = not NO_CURVES
    binding = addon.get_binding(collection)
    print("binding: mapped", binding.report.mapped, "of", binding.report.total, "| residual", binding.report.relative_residual)
    by_id = addon.set_objects(collection)
    objects = list(by_id.values())
    colors = json.loads(Path(a.colors).read_text()) if a.colors else None
    mat = primitive_material(fixed=colors is not None)
    if colors:
        for index, obj in by_id.items():
            obj.color = hex_rgb(colors[str(index)])
    for obj in objects:
        if obj.material_slots:
            for slot in obj.material_slots:
                slot.link = "OBJECT"
                slot.material = mat
        else:
            obj.data.materials.append(mat)
    bpy.context.view_layer.update()
    setup_render(a)
    if a.cpu:
        scene.cycles.device = "CPU"
    samples = [int(s) for s in a.sample_list.split(",")] if a.sample_list else [a.sample]
    for sample in samples:
        a.sample = sample
        before = set(scene.objects)
        if a.sample >= 0:                                   # sample k of the clip at 30 fps
            fps = scene.render.fps / scene.render.fps_base
            a.frame = int(round(a.sample * fps / 30.0))
            print("scene fps", fps, "-> frame offset", a.frame)
        scene.frame_set(start + a.frame if a.frame else start)
        addon.update_set(collection, bpy.context.evaluated_depsgraph_get())
        a.out_now = a.out.format(k=sample)
        if a.face_camera:
            # heading from the hip joints: the character's left is +x in the bind pose
            pb = armature.pose.bones
            hip_l = armature.matrix_world @ pb[next(b.name for b in pb if b.name.endswith("LeftUpLeg"))].head
            hip_r = armature.matrix_world @ pb[next(b.name for b in pb if b.name.endswith("RightUpLeg"))].head
            lateral = hip_l - hip_r
            YAW = math.atan2(lateral.y, lateral.x)
            print("heading", math.degrees(YAW))
        lo, hi = bounds(objects)
        center = (lo + hi) / 2
        height = hi.z - lo.z
        if a.view == "full":
            width = max(hi.x - lo.x, hi.y - lo.y)
            hor, ver = max(1.25 * width, 0.55 * height), 1.08 * height   # padded image extent (m)
            add_camera(center, height * 4, a.azim, 8, max(hor, ver), hor / ver, a)
            add_ground(lo, hi)
            add_lights(center, height)
        elif a.view == "hip":
            # pelvis from the navel down to the upper thigh, as wide as the primitives there
            bones = armature.pose.bones
            names = [b.name for b in bones]
            def head(suffix):
                return armature.matrix_world @ bones[next(n for n in names if n.endswith(suffix))].head
            z1 = head("Spine").z + 0.5 * (head("Spine1").z - head("Spine").z)        # navel
            z0 = head("LeftUpLeg").z - 0.3 * (head("LeftUpLeg").z - head("LeftLeg").z)  # upper thigh
            xs = []
            for obj in objects:
                c = obj.matrix_world.translation
                if z0 <= c.z <= z1:
                    for corner in obj.bound_box:
                        xs.append((obj.matrix_world @ Vector(corner)).x)
            x0, x1 = min(xs), max(xs)
            target = Vector(((x0 + x1) / 2, center.y, (z0 + z1) / 2))
            hor, ver = (x1 - x0) * 1.3, (z1 - z0) * 1.05
            add_camera(target, height * 2, a.azim, 14, max(hor, ver), hor / ver, a)
            add_lights(target, max(hor, ver) * 1.5)
        else:
            bones = armature.pose.bones
            names = [b.name for b in bones]
            fore = next(n for n in names if n.endswith("LeftForeArm"))
            hand = next(n for n in names if n.endswith("LeftHandMiddle3") or n.endswith("LeftHandMiddle2"))
            p0 = armature.matrix_world @ bones[fore].head
            p1 = armature.matrix_world @ bones[hand].tail
            target = (p0 + p1) / 2
            span = (p1 - p0).length
            add_camera(target, height * 2, a.azim, 35, span * 1.35, 1.6, a)
            add_lights(target, span * 1.5)
        scene.render.filepath = a.out_now
        bpy.ops.render.render(write_still=True)
        print("wrote", a.out_now, "| primitives:", len(objects), "| bounds", tuple(lo), tuple(hi))
        for obj in set(scene.objects) - before:         # camera, lights, ground of this shot
            bpy.data.objects.remove(obj, do_unlink=True)
    ellipsdf_primitive_set.unregister()


if __name__ == "__main__":
    main()
