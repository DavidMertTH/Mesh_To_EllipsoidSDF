"""Cloth figure (Sec. 7, fig:cloth): a simulated dress on the superquadric body, in the teaser's look.

    "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --background --factory-startup \
        --python scripts/blender_cloth.py -- --takes <a.ellipsdfrec> <b.ellipsdfrec> ... \
        --out renders/cloth/{k}.png [--samples 256 --res 1600]

Each take is a one-frame snapshot of the Unity scene recorder (EllipSDFSceneRecorder): body,
simulation mesh and superquadrics.  It is imported with the EllipSDF add-on of the repository;
the skinned body is hidden, so the dress is seen resting on the composition.  Primitives use the
teaser's pastel palette, mirror twins (``ellipsdf_mirror``) the same color, and every
primitive the same color in all takes (chosen in the first).  Camera, lights, shadow
catcher and white world come from blender_teaser.py (orthographic, image height = 1.08 x height,
transparent film).  Compose with scripts/cloth_compose.py.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_teaser as bt  # noqa: E402  (repo add-on on sys.path, helpers)
from ellipsdf_primitive_set import blender_addon as addon  # noqa: E402
import ellipsdf_primitive_set  # noqa: E402

CLOTH = "#4B5F94"        # slate blue fabric, darker than the pastel primitives


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--takes", nargs="+", required=True)
    p.add_argument("--out", required=True)              # with {k}: index of the take
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--res", type=int, default=1600)
    p.add_argument("--azim", type=float, default=15.0)
    p.add_argument("--segments", type=int, default=72)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def cloth_material():
    mat = bpy.data.materials.new("DPC cloth")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = bt.hex_rgb(CLOTH)
    bsdf.inputs["Roughness"].default_value = 0.75
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.6
        bsdf.inputs["Sheen Roughness"].default_value = 0.4
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat


def color_primitives(objects, seed, chosen):
    """Palette color per mirror group, twins alike; shuffled so neighbours rarely match.

    *chosen* (name -> palette index) is filled by the first take and reused by the others, so a
    primitive keeps its color in every image (twin detection differs slightly between poses).
    """
    if chosen:
        for obj in objects:
            obj.color = bt.hex_rgb(bt.PALETTE[chosen.get(obj.name, hash(obj.name) % len(bt.PALETTE))])
        return
    rng = random.Random(seed)
    by_name = {o.name: o for o in objects}
    groups, seen = [], set()
    for obj in sorted(objects, key=lambda o: o.name):
        if obj.name in seen:
            continue
        group = [obj]
        twin = by_name.get(str(obj.get("ellipsdf_mirror", "")))
        if twin is not None and twin.name not in seen:
            group.append(twin)
        seen.update(o.name for o in group)
        groups.append(group)
    order = list(range(len(groups)))
    rng.shuffle(order)
    for k, group in zip(order, groups):
        for obj in group:
            chosen[obj.name] = k % len(bt.PALETTE)
            obj.color = bt.hex_rgb(bt.PALETTE[k % len(bt.PALETTE)])


def render_take(path, out, a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ellipsdf_primitive_set.register()
    scene = bpy.context.scene
    scene.ellipsdf_resolution = a.segments
    root, recording, _notes = addon.import_recording(bpy.context, path, segments=a.segments)
    scene.frame_set(scene.frame_start)
    objects = [o for o in scene.objects if o.get("ellipsdf_recording") == str(Path(path))]
    meshes = {m.name: m.kind for m in recording.meshes}
    primitives = [o for o in objects if o.name not in meshes]
    cloth = [o for o in objects if meshes.get(o.name) == "simulation"]
    for o in objects:
        if meshes.get(o.name) == "body":
            o.hide_render = True
    pmat = bt.primitive_material(fixed=True)
    color_primitives(primitives, a.seed, a.chosen)
    for obj in primitives:
        for slot in obj.material_slots:
            slot.link = "OBJECT"
            slot.material = pmat
    cmat = cloth_material()
    for obj in cloth:
        if recording.frame_count == 1:                        # no point cache: weld the panel seams
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
            bm.to_mesh(obj.data)
            bm.free()
        obj.data.materials.clear()
        obj.data.materials.append(cmat)
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        obj.data.update()
        solid = obj.modifiers.new("thickness", "SOLIDIFY")       # a little fabric thickness
        solid.thickness = 0.002
        solid.offset = 0.0
    bpy.context.view_layer.update()
    bt.setup_render(a)
    if a.cpu:
        scene.cycles.device = "CPU"

    # heading from the hips (the character's left is +x when it faces the camera)
    def centroid(suffix):
        pts = [o.matrix_world.translation for o in primitives if str(o.get("ellipsdf_bone", "")).endswith(suffix)]
        return sum(pts, Vector()) / max(1, len(pts))
    lateral = centroid("LeftUpLeg") - centroid("RightUpLeg")
    bt.YAW = math.atan2(lateral.y, lateral.x)
    print("heading", math.degrees(bt.YAW))
    lo, hi = bt.bounds(primitives + cloth)
    center = (lo + hi) / 2
    height = hi.z - lo.z
    width = math.hypot(hi.x - lo.x, hi.y - lo.y)           # any camera azimuth fits
    hor, ver = max(1.08 * width, 0.55 * height), 1.08 * height
    bt.add_camera(center, height * 4, a.azim, 8, max(hor, ver), hor / ver, a)
    bt.add_ground(lo, hi)
    bt.add_lights(center, height)
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("wrote", out, "| primitives:", len(primitives), "| bounds", tuple(lo), tuple(hi), "| hor", hor, "ver", ver)
    ellipsdf_primitive_set.unregister()


def main():
    a = args()
    a.chosen = {}                                   # colors of the first take, for all
    for k, take in enumerate(a.takes):
        out = a.out.format(k=k)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        render_take(str(Path(take).resolve()), str(Path(out).resolve()), a)


if __name__ == "__main__":
    main()
