"""End-to-end check of ``.ellipsdf`` figures inside Blender (headless).

Run with Blender's own Python::

    blender --background --factory-startup --python tools/blender_figure_check.py -- \
        --file T-Pose.ellipsdf [--fbx meshes/T-Pose.fbx]

1. Imports the file the way a drop on the 3D viewport does (the file handler's
   operator, invoked with the dropped path) into an empty scene: armature,
   skinned mesh, motion and primitives must appear.  Per sample frame the
   evaluated Blender mesh must equal the app's skinning of the file (the
   figure's own LBS), the primitives must follow the motion, and with the joint
   curves the mesh must lie closer to the primitive union than without.
2. With ``--fbx``: imports the FBX the set was fitted on, selects its armature
   and drops the file again: only the primitives may be added, onto that
   armature.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "tools"))

import ellipsdf_primitive_set  # noqa: E402
from ellipsdf_primitive_set import blender_addon as addon  # noqa: E402
from ellipsdf_primitive_set import figure_data as fd  # noqa: E402
from blender_primitive_set_check import object_parameters, surface_distance  # noqa: E402

print = functools.partial(print, flush=True)       # Blender ignores PYTHONUNBUFFERED


def timed(module, name, label=None):
    """Print how long each call of module.name takes (to find slow steps)."""
    original = getattr(module, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            print(f"  [{label or name}] {time.perf_counter() - started:.2f} s")
    setattr(module, name, wrapper)


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--fbx", default="")
    parser.add_argument("--frames", type=int, default=8)
    return parser.parse_args(argv)


def evaluated_vertices(obj, to_space):
    dg = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(dg)
    mesh = evaluated.to_mesh()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    evaluated.to_mesh_clear()
    matrix = np.array(to_space @ obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)


def check_figure(args):
    scene = bpy.context.scene
    path = Path(args.file).resolve()
    figure = fd.parse_figure(json.loads(path.read_text(encoding="utf-8")))
    handler = bpy.types.FileHandler.bl_rna_get_subclass_py("ELLIPSDF_FH_figure")
    assert handler is not None and handler.bl_file_extensions == ".ellipsdf", "file handler missing"

    # A drop calls the handler's operator with the dropped file (directory + files).
    result = bpy.ops.import_scene.ellipsdf_figure(
        'INVOKE_DEFAULT', directory=str(path.parent), files=[{"name": path.name}])
    assert result == {'FINISHED'}, result
    armatures = [o for o in scene.objects if o.type == 'ARMATURE']
    sets = addon.set_collections(scene)
    assert len(armatures) == 1 and len(sets) == 1, (armatures, sets)
    armature, collection = armatures[0], sets[0]
    settings = collection.ellipsdf
    body = next(o for o in scene.objects if o.type == 'MESH' and o.find_armature() == armature)
    objects = addon.set_objects(collection)
    binding = addon.get_binding(collection)
    print(f"Figure: armature '{armature.name}' ({len(armature.data.bones)} bones), mesh "
          f"{len(body.data.vertices):,} vertices, set: {settings.summary}")
    print("\n".join("  " + line for line in settings.report.splitlines()))
    assert len(objects) == binding.data.count
    assert binding.report.mapped == binding.report.total, "bones missing"
    assert binding.report.relative_residual < 1e-4, "rest pose does not match the bind pose"
    assert settings.action is not None and settings.loop, "motion missing"
    print(f"Motion: '{settings.action.name}', frames {scene.frame_start}-{scene.frame_end} "
          f"({figure.frame_count} file frames at {figure.fps:.2f} fps)")

    to_armature = armature.matrix_world.inverted()
    height = float(np.ptp(figure.positions, axis=0).max())
    group = bpy.data.node_groups[addon.NODE_GROUP]
    identifiers = addon.exponent_identifiers(group)
    scene_fps = scene.render.fps / scene.render.fps_base
    file_frames = np.unique(np.linspace(0, figure.frame_count - 2, args.frames).round().astype(int))
    print(f"\n{'file frame':>10} {'mesh vs app':>12} {'curves on':>10} {'curves off':>11}")
    previous, worst_mesh, ratios = None, 0.0, []
    for file_frame in file_frames:
        frame = scene.frame_start + file_frame * scene_fps / figure.fps
        scene.frame_set(int(np.floor(frame)), subframe=float(frame - np.floor(frame)))
        mesh = evaluated_vertices(body, to_armature)
        mesh_error = float(np.abs(mesh - fd.skinned_positions(figure, int(file_frame))).max()) / height
        worst_mesh = max(worst_mesh, mesh_error)
        row = []
        for curves in (True, False):
            settings.apply_curves = curves
            scene.frame_set(int(np.floor(frame)), subframe=float(frame - np.floor(frame)))
            params = object_parameters(collection, identifiers)
            row.append(float(np.abs(surface_distance(mesh, params)).mean()) / height)
            if curves:
                if previous is not None:
                    assert np.abs(params[0] - previous).max() > 0, "primitives did not follow the motion"
                previous = params[0].copy()
        settings.apply_curves = True
        ratios.append(row[0] / max(row[1], 1e-12))
        print(f"{file_frame:>10} {mesh_error:>11.1e} {row[0]:>9.3%} {row[1]:>10.3%}")
    print(f"Mesh vs app skinning: max {worst_mesh:.1e} of the height")
    assert worst_mesh < 1e-4, "the Blender mesh does not move like the app's"
    print(f"Curves on/off distance ratio: median {np.median(ratios):.2f}")
    assert np.median(ratios) < 1.0, "the joint curves do not bring the primitives closer to the mesh"


def check_onto_selected(args):
    scene = bpy.context.scene
    bpy.ops.import_scene.fbx(filepath=args.fbx)
    armature = next(o for o in scene.objects if o.type == 'ARMATURE')
    for obj in scene.objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)
    before = {o.name for o in scene.objects if o.type in {'ARMATURE', 'MESH'}}
    path = Path(args.file).resolve()
    result = bpy.ops.import_scene.ellipsdf_figure('EXEC_DEFAULT', filepath=str(path))
    assert result == {'FINISHED'}, result
    after = {o.name for o in scene.objects if o.type in {'ARMATURE', 'MESH'} and not o.ellipsdf_primitive_id >= 0}
    sets = addon.set_collections(scene)
    assert len(sets) == 1 and sets[0].ellipsdf.armature == armature, "not bound to the selected armature"
    assert after == before, f"a character was added: {sorted(after - before)}"
    binding = addon.get_binding(sets[0])
    print(f"\nOnto the selected FBX armature '{armature.name}': {sets[0].ellipsdf.summary}; "
          f"rest residual {binding.report.relative_residual:.1e}")
    assert binding.report.mapped == binding.report.total


def main():
    args = arguments()
    for name in ("build_figure", "import_primitive_set"):
        timed(addon, name)
    for name in ("pose_bases", "parse_figure"):
        timed(fd, name)
    clear_scene()
    ellipsdf_primitive_set.register()
    try:
        check_figure(args)
        if args.fbx:
            clear_scene()
            check_onto_selected(args)
    finally:
        ellipsdf_primitive_set.unregister()
    print("\nOK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
