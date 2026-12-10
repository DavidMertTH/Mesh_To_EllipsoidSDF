"""Blender renders of the static comparison (same material, lights and camera as the teaser).

One Blender session renders one row: the input mesh and the primitive sets of all methods for
one test mesh, with one shared camera (orthographic, framed on all files of the row) and one
shared ground, so that the images of a row can be compared directly.

    "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --background --factory-startup \
        --python scripts/blender_static.py -- --files a.npz,b.npz,... --outdir renders/static \
        [--azim 30 --elev 12 --res 900 --samples 192 --cpu]

Files come from scripts/export_static_scenes.py (vertices z-up, faces, owner, colors).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_teaser as bt  # noqa: E402

INPUT_COLOR = "#D3D1D6"


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--files", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--azim", type=float, default=30.0)
    p.add_argument("--elev", type=float, default=12.0)
    p.add_argument("--res", type=int, default=900)
    p.add_argument("--samples", type=int, default=192)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def build(data, material):
    """One object per primitive (or one object for the input mesh), colors in obj.color."""
    v, f = data["vertices"], data["faces"]
    owner = data["owner"] if "owner" in data else np.zeros(len(v), np.int32)
    colors = data["colors"] if "colors" in data else np.array([INPUT_COLOR])
    objects = []
    for k in range(int(owner.max()) + 1):
        vmask = owner == k
        idx = np.flatnonzero(vmask)
        if not len(idx):
            continue
        remap = -np.ones(len(v), np.int64)
        remap[idx] = np.arange(len(idx))
        fk = f[vmask[f[:, 0]]]
        mesh = bpy.data.meshes.new(f"p{k}")
        mesh.from_pydata(v[idx].tolist(), [], remap[fk].tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        try:
            mesh.set_sharp_from_angle(angle=math.radians(40))   # keep cuboid and cylinder edges
        except AttributeError:
            pass
        obj = bpy.data.objects.new(f"p{k}", mesh)
        obj.color = bt.hex_rgb(str(colors[k]))
        mesh.materials.append(material)
        bpy.context.scene.collection.objects.link(obj)
        objects.append(obj)
    return objects


def main():
    a = args()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    files = [Path(p) for p in a.files.split(",")]
    datas = [dict(np.load(p, allow_pickle=False)) for p in files]
    allv = np.concatenate([d["vertices"] for d in datas]).astype(np.float64)
    # camera basis for azimuth/elevation (see blender_teaser.add_camera)
    az, el = math.radians(a.azim), math.radians(a.elev)
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    r = np.array([math.cos(az), math.sin(az), 0.0])
    u = np.cross(d, r)
    x, y, z = allv @ r, allv @ u, allv @ d
    hor, ver = (x.max() - x.min()) * 1.06, (y.max() - y.min()) * 1.06
    target = Vector(r * 0.5 * (x.max() + x.min()) + u * 0.5 * (y.max() + y.min()) + d * z.mean())
    size = float(np.linalg.norm(allv.max(0) - allv.min(0)))
    lo, hi = Vector(allv.min(0)), Vector(allv.max(0))
    a.fix_root = False
    bt.setup_render(a)
    if a.cpu:
        bpy.context.scene.cycles.device = "CPU"
    bt.add_camera(target, size * 3, a.azim, a.elev, max(hor, ver), hor / ver, a)
    bt.add_ground(lo, hi)
    bt.add_lights(target, size * 0.9)
    material = bt.primitive_material(fixed=True)
    outdir = Path(a.outdir).resolve()   # Blender reads relative render paths from the drive root
    outdir.mkdir(parents=True, exist_ok=True)
    for path, data in zip(files, datas):
        objects = build(data, material)
        bpy.context.scene.render.filepath = str(outdir / (path.stem + ".png"))
        bpy.ops.render.render(write_still=True)
        print("wrote", path.stem, len(objects), "objects")
        for obj in objects:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)


if __name__ == "__main__":
    main()
