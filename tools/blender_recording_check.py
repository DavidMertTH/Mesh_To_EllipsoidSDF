"""End-to-end check of Unity scene recordings (.ellipsdfrec) inside Blender (headless).

    blender --background --factory-startup --python tools/blender_recording_check.py [-- --file take.ellipsdfrec]

Without ``--file`` a synthetic take (``recording_test.synthetic_take``: a
wobbling closed body, a waving cloth sheet, four superquadrics, one of which
disappears half way) is written and dropped, the way a drop on the 3D
viewport does it (the file handler's operator with directory + files).  Per
sample frame:

* the evaluated meshes must equal the recorded positions, mapped to Blender space;
* the body's faces must point outwards (winding survives the mirror);
* every evaluated superquadric vertex, mapped back to Unity space, must lie on the
  recorded primitive (implicit function = 1); the vanished one must have no extent.

Then a posed symmetric take (``primitive_colors_test.posed_recording``, bind-pose
centres included) is dropped: mirror twins must share their colour and name each
other in ``ellipsdf_mirror``, all other primitives must differ.

With ``--file`` (a real take from Unity) only the mesh positions and the
primitive surfaces are checked.
"""
from __future__ import annotations

import argparse
import functools
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "tools"))

import ellipsdf_primitive_set  # noqa: E402
from ellipsdf_primitive_set import recording_data as rd  # noqa: E402
from recording_test import synthetic_take, write_recording  # noqa: E402
from primitive_colors_test import posed_recording  # noqa: E402

print = functools.partial(print, flush=True)       # Blender ignores PYTHONUNBUFFERED
M = rd.UNITY_TO_BLENDER


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="")
    parser.add_argument("--frames", type=int, default=6)
    return parser.parse_args(argv)


def evaluated(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    normals = np.empty(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("normal", normals)
    centers = np.empty(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centers)
    ev.to_mesh_clear()
    matrix = np.array(obj.matrix_world)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    return world, normals.reshape(-1, 3), centers.reshape(-1, 3)


def unity_matrix(xyzw):
    x, y, z, w = xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def implicit(points_blender, record):
    """Superquadric implicit function of Blender points against a Unity primitive record (13 floats)."""
    p, q, h, e1, e2 = record[0:3], record[3:7], record[7:10], record[10], record[11]
    local = (unity_matrix(q).T @ (M.T @ points_blender.T - p[:, None])).T / h
    a = np.abs(local)
    return (a[:, 0] ** (2 / e2) + a[:, 1] ** (2 / e2)) ** (e2 / e1) + a[:, 2] ** (2 / e1)


def main():
    args = arguments()
    scene = bpy.context.scene
    tmp = None
    if args.file:
        path = Path(args.file).resolve()
    else:
        tmp = tempfile.TemporaryDirectory()
        meshes, primitives, pf = synthetic_take(np.random.default_rng(5))
        path = write_recording(Path(tmp.name) / "Synthetic Take.ellipsdfrec", 24, meshes, primitives, pf)
    recording = rd.read_recording(path)

    handler = bpy.types.FileHandler.bl_rna_get_subclass_py("ELLIPSDF_FH_recording")
    assert handler is not None and handler.bl_file_extensions == ".ellipsdfrec", "file handler missing"
    scene.frame_start = 1
    result = bpy.ops.import_scene.ellipsdf_recording(
        'INVOKE_DEFAULT', directory=str(path.parent), files=[{"name": path.name}])
    assert result == {'FINISHED'}, result
    assert scene.render.fps == recording.fps and scene.frame_end == recording.frame_count, \
        (scene.render.fps, scene.frame_end)
    objects = {o.name: o for o in scene.objects if o.get("ellipsdf_recording") == str(path)}
    mesh_objects = [objects[m.name] for m in recording.meshes]
    primitive_objects = [objects[str(item["name"])] for item in recording.primitive_items]
    print(f"Imported '{path.name}': {len(mesh_objects)} meshes, {len(primitive_objects)} primitives, "
          f"{recording.frame_count} frames at {recording.fps} fps")
    for mesh, obj in zip(recording.meshes, mesh_objects):
        assert len(obj.data.vertices) == mesh.vertex_count
        assert len(obj.data.materials) == max(1, len(mesh.submeshes)) or not mesh.submeshes
        if mesh.uv is not None:
            assert obj.data.uv_layers.active is not None
        if mesh.colors is not None:
            assert "Color" in obj.data.color_attributes
        print(f"  {mesh.kind:10s} '{mesh.name}': {mesh.vertex_count:,} vertices, "
              f"{len(mesh.indices):,} triangles, materials {[m.name for m in obj.data.materials]}")

    frames = recording.primitive_frames()
    samples = sorted(set(np.linspace(0, recording.frame_count - 1, args.frames).round().astype(int)))
    worst_mesh = worst_prim = 0.0
    for f in samples:
        scene.frame_set(1 + f)
        for mesh, obj in zip(recording.meshes, mesh_objects):
            world, normals, centers = evaluated(obj)
            expected = recording.blender_mesh_frames(mesh, f, f + 1)[0]
            error = float(np.abs(world - expected).max())
            worst_mesh = max(worst_mesh, error)
            assert error < 1e-5, (mesh.name, f, error)
            if not args.file and mesh.kind == "body":
                outward = np.einsum("ij,ij->i", normals, centers - world.mean(0))
                assert np.all(outward > 0), f"{(outward <= 0).sum()} body faces point inwards"
        for p, obj in enumerate(primitive_objects):
            record = frames[f, p]
            world, _n, _c = evaluated(obj)
            if record[12] < 0.5:
                assert np.ptp(world, axis=0).max() < 1e-9, "hidden primitive still has an extent"
                continue
            if np.any(record[7:10] < 1e-6):
                continue
            error = float(np.abs(implicit(world, record) - 1.0).max())
            worst_prim = max(worst_prim, error)
            # The Geometry Nodes sphere is float32: allow a little.
            assert error < 2e-3, (obj.name, f, error)
    print(f"Frames {[1 + f for f in samples]}: mesh max error {worst_mesh:.2e} m, "
          f"superquadric implicit max |F-1| {worst_prim:.2e}")
    if not args.file:
        cache = path.with_name(path.stem + "_cache")
        assert sorted(p.name for p in cache.glob("*.pc2")) == ["Body.pc2", "SimulationMesh.pc2"]
    if tmp is not None:
        check_twin_colors(Path(tmp.name))
        bpy.ops.wm.read_factory_settings(use_empty=True)        # release the cache files
    print("ALL OK")


def check_twin_colors(folder):
    _rest, _radii, bones, truth, records, _arm = posed_recording(np.random.default_rng(3))
    primitives = [{"name": f"P{i}", "bone": b, "rest": [float(v) for v in _rest[i]], "figure": "Body"}
                  for i, b in enumerate(bones)]
    path = write_recording(folder / "Twins.ellipsdfrec", 30, [], primitives, records)
    result = bpy.ops.import_scene.ellipsdf_recording(
        'INVOKE_DEFAULT', directory=str(path.parent), files=[{"name": path.name}])
    assert result == {'FINISHED'}, result
    objects = {o.name: o for o in bpy.context.scene.objects if o.get("ellipsdf_recording") == str(path)}
    colors = [tuple(objects[f"P{i}"].color) for i in range(len(bones))]
    for i, j in enumerate(truth):
        mirror = objects[f"P{i}"].get("ellipsdf_mirror")
        if j >= 0:
            assert colors[i] == colors[j] and mirror == f"P{j}", (i, j, mirror)
        else:
            assert mirror is None, (i, mirror)
    groups = {colors[i] for i in range(len(bones)) if truth[i] < 0 or i < truth[i]}
    assert len(groups) == int((truth < 0).sum() + (truth >= 0).sum() // 2), "groups share a colour"
    print(f"Twin colours: {(truth >= 0).sum() // 2} twins share their colour in a posed take, "
          f"{len(groups)} distinct colours")


if __name__ == "__main__":
    ellipsdf_primitive_set.register()
    try:
        main()
    finally:
        try:
            ellipsdf_primitive_set.unregister()
        except Exception:
            pass
