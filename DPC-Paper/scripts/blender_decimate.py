"""Reduce a triangle mesh with Blender's Decimate modifier (edge collapse, quadric error).

    "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --background --factory-startup \
        --python scripts/blender_decimate.py -- --in body.obj --out body_2000.obj --faces 2000

The OBJ importer and exporter use the same axis convention, so coordinates round-trip unchanged.
"""
import argparse
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
p = argparse.ArgumentParser()
p.add_argument("--in", dest="inp", required=True)
p.add_argument("--out", required=True)
p.add_argument("--faces", type=int, required=True)
a = p.parse_args(argv)
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.wm.obj_import(filepath=a.inp)
obj = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = obj
faces = len(obj.data.polygons)
mod = obj.modifiers.new("decimate", "DECIMATE")
mod.decimate_type = "COLLAPSE"
mod.ratio = min(1.0, a.faces / faces)
mod.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier=mod.name)
print("decimated", faces, "->", len(obj.data.polygons), "faces")
bpy.ops.wm.obj_export(filepath=a.out, export_selected_objects=True, export_materials=False, export_normals=False,
                      export_uv=False, export_triangulated_mesh=True, apply_modifiers=True)
