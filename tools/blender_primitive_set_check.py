"""End-to-end check of the Blender add-on inside Blender (headless).

Run with Blender's own Python::

    blender --background --factory-startup --python tools/blender_primitive_set_check.py -- \
        --fbx meshes/Dancing.fbx --set primitive_sets/T-Pose_joint_functions.json --out check.npz

It imports the animated FBX, imports the primitive set onto its armature and
plays sample frames.  Per frame it measures how far the skinned Blender mesh
lies from the union of the primitives (radial distance, in % of the
character height) with and without the joint curves, checks that the
Geometry Nodes shape is the superquadric of the stored exponents, bakes a
short range and compares the baked keys with the live evaluation.  The
``--out`` file holds the file-space poses and the objects' armature-space
parameters for ``blender_primitive_set_test.py``'s comparison with the app.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))

import ellipsdf_primitive_set  # noqa: E402
from ellipsdf_primitive_set import blender_addon as addon  # noqa: E402
from ellipsdf_primitive_set import primitive_runtime as rt  # noqa: E402


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--fbx", default=str(ROOT / "meshes" / "Dancing.fbx"))
    parser.add_argument("--set", default=str(ROOT / "primitive_sets" / "T-Pose_joint_functions.json"))
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--out", default="")
    return parser.parse_args(argv)


def superquadric_beta(points, center, rotation_wxyz, radii, exponents):
    """Radial coordinate (1 on the surface) of armature-space points."""
    w, x, y, z = rotation_wxyz
    matrix = rt.matrices_from_quat(np.array([x, y, z, w]))
    local = (points - center) @ matrix / radii
    e1, e2 = exponents
    a = np.abs(local) + 1e-12
    xy = (a[:, 0] ** (2 / e2) + a[:, 1] ** (2 / e2)) ** (e2 / e1)
    return (xy + a[:, 2] ** (2 / e1)) ** (e1 / 2)


def object_parameters(collection, identifiers):
    objects = addon.set_objects(collection)
    count = max(objects) + 1
    centers, rotations, radii, exponents = (np.zeros((count, 3)), np.zeros((count, 4)),
                                            np.zeros((count, 3)), np.ones((count, 2)))
    for index, obj in objects.items():
        centers[index] = obj.location
        rotations[index] = obj.rotation_quaternion            # w, x, y, z
        radii[index] = obj.scale
        modifier = obj.modifiers[addon.MODIFIER]
        exponents[index] = [modifier[i] for i in identifiers]
    return centers, rotations, radii, exponents


def surface_distance(vertices, params):
    centers, rotations, radii, exponents = params
    distances = np.full(len(vertices), np.inf)
    for i in range(len(centers)):
        beta = superquadric_beta(vertices, centers[i], rotations[i], radii[i], exponents[i])
        radial = np.linalg.norm(vertices - centers[i], axis=1) * (1 - 1 / np.maximum(beta, 1e-9))
        distances = np.minimum(distances, radial)
    return distances


def main():
    args = arguments()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    ellipsdf_primitive_set.register()
    try:
        run(args)
    finally:
        ellipsdf_primitive_set.unregister()


def run(args):
    scene = bpy.context.scene
    bpy.ops.import_scene.fbx(filepath=args.fbx)
    armature = next(o for o in scene.objects if o.type == 'ARMATURE')
    meshes = [o for o in scene.objects if o.type == 'MESH' and o.find_armature() == armature]
    bpy.context.view_layer.objects.active = armature
    action = armature.animation_data.action if armature.animation_data else None
    start, end = (int(v) for v in action.frame_range) if action else (scene.frame_start, scene.frame_end)
    print(f"FBX: {Path(args.fbx).name}: armature '{armature.name}' ({len(armature.data.bones)} bones), "
          f"{len(meshes)} skinned meshes, frames {start}-{end}, armature scale "
          f"{tuple(round(v, 4) for v in armature.matrix_world.to_scale())}")

    # Rest frame without animation for the bind check.
    scene.frame_set(start)
    collection = addon.import_primitive_set(bpy.context, args.set)
    settings = collection.ellipsdf
    binding = addon.get_binding(collection)
    print("Set:", settings.summary)
    print("\n".join("  " + line for line in settings.report.splitlines()))
    assert binding.report.mapped == binding.report.total, "bones missing"
    assert binding.report.relative_residual < 1e-3, "rest pose does not match the bind pose"
    group = bpy.data.node_groups[addon.NODE_GROUP]
    identifiers = addon.exponent_identifiers(group)
    objects = addon.set_objects(collection)
    assert len(objects) == binding.data.count

    # Geometry Nodes shape = superquadric of the modifier's exponents (in the object's frame).
    depsgraph = bpy.context.evaluated_depsgraph_get()
    worst = 0.0
    for index in list(objects)[:: max(1, len(objects) // 15)]:
        obj = objects[index]
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        local = np.array([v.co for v in mesh.vertices])
        evaluated.to_mesh_clear()
        exponents = [obj.modifiers[addon.MODIFIER][i] for i in identifiers]
        beta = superquadric_beta(local, np.zeros(3), (1, 0, 0, 0), np.ones(3), exponents)
        worst = max(worst, float(np.abs(beta - 1).max()))
    print(f"Geometry Nodes surface: max |beta - 1| = {worst:.2e} on {len(local)} vertices per primitive")
    assert worst < 1e-3

    height = float(np.ptp(binding.rest[:, :3, 3], axis=0).max())
    to_armature = armature.matrix_world.inverted()

    def mesh_vertices():
        dg = bpy.context.evaluated_depsgraph_get()
        chunks = []
        for obj in meshes:
            evaluated = obj.evaluated_get(dg)
            mesh = evaluated.to_mesh()
            co = np.empty(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", co)
            evaluated.to_mesh_clear()
            matrix = np.array(to_armature @ obj.matrix_world)
            co = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            chunks.append(co)
        return np.concatenate(chunks)

    frames = np.unique(np.linspace(start, end, args.frames).round().astype(int))
    records = {"frames": frames, "file_pose": [], "on": [], "off": []}
    print(f"\n{'frame':>6} {'curves on':>10} {'curves off':>11}   mean |d| / height  (p95)")
    previous = None
    timings = []
    for frame in frames:
        row = []
        for curves in (True, False):
            settings.apply_curves = curves
            started = time.perf_counter()
            scene.frame_set(int(frame))             # the frame_change_post handler moves the primitives
            timings.append(time.perf_counter() - started)
            params = object_parameters(collection, identifiers)
            distance = np.abs(surface_distance(mesh_vertices(), params)) / height
            row.append((distance.mean(), np.percentile(distance, 95)))
            records["on" if curves else "off"].append(np.concatenate([p.reshape(len(p), -1) for p in params], axis=1))
            if curves:
                dg = bpy.context.evaluated_depsgraph_get()
                matrices = addon.pose_matrices(armature, dg, binding.blender_names)
                records["file_pose"].append(binding.file_pose(matrices))
                if previous is not None:
                    assert np.abs(params[0] - previous).max() > 0, "primitives did not follow the animation"
                previous = params[0].copy()
        print(f"{frame:>6} {row[0][0]:>9.3%} {row[1][0]:>10.3%}     p95 {row[0][1]:.3%} / {row[1][1]:.3%}")
    settings.apply_curves = True
    print(f"Frame change incl. scene evaluation: {1000 * np.median(timings):.1f} ms (median)")

    # Live evaluation timing alone.
    dg = bpy.context.evaluated_depsgraph_get()
    started = time.perf_counter()
    for _ in range(20):
        addon.update_set(collection, dg)
    print(f"Add-on update per frame: {1000 * (time.perf_counter() - started) / 20:.1f} ms "
          f"for {len(objects)} primitives")

    # Bake a short range and compare with the live values.
    bake_frames = range(start, min(end, start + 20) + 1)
    addon.bake_set(bpy.context, collection, bake_frames)
    assert not settings.live
    mid = bake_frames[len(bake_frames) // 2]
    scene.frame_set(mid)
    baked = object_parameters(collection, identifiers)
    binding_now, live = addon.evaluate_set(collection, bpy.context.evaluated_depsgraph_get())
    live_wxyz = live[1][:, [3, 0, 1, 2]]
    sign = np.where(np.sum(baked[1] * live_wxyz, axis=1) < 0, -1.0, 1.0)[:, None]
    chord = np.linalg.norm(baked[1] - sign * live_wxyz, axis=1).max()     # well conditioned, unlike arccos
    errors = (np.abs(baked[0] - live[0]).max() / height, float(np.degrees(4 * np.arcsin(min(chord / 2, 1.0)))),
              np.abs(baked[2] / live[2] - 1).max(), np.abs(baked[3] - live[3]).max())
    print(f"Bake {len(bake_frames)} frames: at frame {mid} centre {errors[0]:.1e} of height, rotation "
          f"{errors[1]:.2e} deg, radii {errors[2]:.1e} rel., exponents {errors[3]:.1e}")
    assert errors[0] < 1e-5 and errors[1] < 0.01 and errors[2] < 1e-4 and errors[3] < 1e-5
    bpy.ops.ellipsdf.clear_bake(collection=collection.name)
    assert settings.live and all(o.animation_data is None for o in addon.set_objects(collection).values())
    print("Clear bake: live again")

    if args.out:
        np.savez_compressed(args.out, frames=records["frames"], file_pose=np.array(records["file_pose"]),
                            on=np.array(records["on"]), off=np.array(records["off"]),
                            similarity=binding.similarity, mirrored=binding.mirrored, height=height)
        print("Saved", args.out)
    print("BLENDER CHECK OK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
