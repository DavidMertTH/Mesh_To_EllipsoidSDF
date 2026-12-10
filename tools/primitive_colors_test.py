"""Mirror-twin detection and display colours of primitives (Blender add-on, no bpy).

    python tools/primitive_colors_test.py

* bone-name sides (Left_/Right_, .L/.R, mixamorig:Left…);
* a synthetic symmetric set (pairs on mirrored bones, singles on the midline, a
  lone extra) in a rotated, shifted frame: every twin found, nothing else paired;
* the saved base fits in primitive_sets/ (exactly mirrored): all twins found;
* a recording whose every frame is posed asymmetrically: frame matching loses the
  arm twins, the recorder's bind-pose centres (``rest``) recover all of them;
* colours: twins equal, all other groups distinct, reproducible.
"""
from __future__ import annotations

import glob
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "tools"))

from ellipsdf_primitive_set import primitive_colors as pc  # noqa: E402
from ellipsdf_primitive_set import primitive_set_data as psd  # noqa: E402
from ellipsdf_primitive_set import recording_data as rd  # noqa: E402
from recording_test import write_recording  # noqa: E402


def check_names():
    cases = {"Left_thigh": ("L", "Right_thigh"), "RightHandIndex2": ("R", "LeftHandIndex2"),
             "mixamorig:LeftArm": ("L", "mixamorig:RightArm"), "thigh.L": ("L", "thigh.R"),
             "hand_r": ("R", "hand_l"), "Bip01 L Calf": ("L", "Bip01 R Calf"),
             "Spine2": (None, None), "Head": (None, None), "Hips": (None, None)}
    for name, (side, mirror) in cases.items():
        assert pc.side_of(name) == side, (name, pc.side_of(name))
        assert pc.mirror_bone_name(name) == mirror, (name, pc.mirror_bone_name(name))
    print("names OK")


def symmetric_set(rng, pairs=30, singles=8):
    """Centres in a body frame (x = left/right), then rotated + shifted; truth partners."""
    left = rng.uniform([0.05, -0.9, -0.1], [0.8, 0.8, 0.1], (pairs, 3))
    right = left * [-1, 1, 1]
    mid = rng.uniform([0, -0.9, -0.1], [0, 0.8, 0.1], (singles, 3))
    lone = np.array([[0.4, 0.95, 0.3]])                              # one side only
    centers = np.vstack([left, right, mid, lone])
    radii = np.vstack([*(2 * [rng.uniform(0.02, 0.08, (pairs, 3))]), rng.uniform(0.03, 0.1, (singles, 3)),
                       [[0.05, 0.05, 0.05]]])
    bones = ([f"Left_b{i % 5}" for i in range(pairs)] + [f"Right_b{i % 5}" for i in range(pairs)]
             + [f"Spine{i % 3}" for i in range(singles)] + ["Left_extra"])
    truth = np.full(len(centers), -1)
    truth[:pairs] = np.arange(pairs) + pairs
    truth[pairs:2 * pairs] = np.arange(pairs)
    a = 0.7
    rotation = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return centers @ rotation.T + [3.0, 0.2, -1.0], radii, bones, truth


def check_synthetic(rng):
    centers, radii, bones, truth = symmetric_set(rng)
    for names in (bones, None):
        found = pc.mirror_partners(centers, radii, names)
        assert np.array_equal(found, truth), np.flatnonzero(found != truth)
    print("synthetic set OK (with and without bone names)")


def check_saved_base_fits():
    paths = sorted(glob.glob(str(ROOT / "primitive_sets" / "*primitive_set*.json")))
    paths += sorted(glob.glob(str(ROOT / "pose_eval" / "out" / "bench_smplx" / "dpc" / "*"
                                   / "base_primitive_set.json")))[:3]
    for path in paths:
        data = psd.load_primitive_set_file(path)
        bind = data.bind_world[data.primary]
        c = np.einsum("nij,nj->ni", bind[:, :3, :3], data.centers) + bind[:, :3, 3]
        bones = [data.bone_names[int(b)] for b in data.primary]
        found = pc.mirror_partners(c, data.radii, bones)
        image = c * [-1, 1, 1]
        exact = np.linalg.norm(image[:, None] - c[None], axis=-1) < 1e-5
        np.fill_diagonal(exact, False)
        truth = np.where(exact.any(1), exact.argmax(1), -1)
        assert np.array_equal(found, truth), (path, np.flatnonzero(found != truth))
        print(f"  {Path(path).parent.name}/{Path(path).name}: {(truth >= 0).sum() // 2} twins, all found")
    assert paths, "no base fits to check"


def posed_recording(rng, frames=20):
    """Synthetic body set walking away with the left 'arm' (x > 0.4) raised in every frame."""
    centers, radii, bones, truth = symmetric_set(rng)
    rest = centers.copy()
    arm = (np.array([b.startswith("Left_b") for b in bones])
           & ((centers - [3.0, 0.2, -1.0]) @ np.array([np.cos(.7), 0, -np.sin(.7)]) > 0.4))
    assert arm.sum() >= 4
    pivot = rest[arm].mean(0)
    records = np.zeros((frames, len(centers), 13), np.float32)
    for f in range(frames):
        a = 0.5 + 0.04 * f
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        posed = rest.copy()
        posed[arm] = (rest[arm] - pivot) @ rz.T + pivot
        records[f, :, 0:3] = posed + [0.1 * f, 0, 0.05 * f]
    records[..., 6] = 1.0
    records[..., 7:10] = radii
    records[..., 10:12] = 1.0
    records[..., 12] = 1.0
    return rest, radii, bones, truth, records, arm


def check_recording(rng):
    rest, radii, bones, truth, records, arm = posed_recording(rng)
    items = [{"name": f"P{i}", "bone": b} for i, b in enumerate(bones)]
    frame_only = pc.recording_partners(items, records)
    lost = (truth >= 0) & (frame_only != truth)
    with_rest = [dict(item, rest=[float(v) for v in rest[i]], figure="Root/Body")
                 for i, item in enumerate(items)]
    with tempfile.TemporaryDirectory() as tmp:            # through the file format
        primitives = [{"name": it["name"], "bone": it["bone"], "rest": it["rest"], "figure": it["figure"]}
                      for it in with_rest]
        path = write_recording(Path(tmp) / "posed.ellipsdfrec", 30, [], primitives, records)
        recording = rd.read_recording(path)
        found = pc.recording_partners(recording.primitive_items, recording.primitive_frames())
    assert np.array_equal(found, truth), np.flatnonzero(found != truth)
    print(f"posed recording OK: frames alone lose {lost.sum()} of {(truth >= 0).sum()} twins "
          f"({(lost & (arm | arm[np.maximum(truth, 0)])).sum()} on the raised arm), bind-pose centres find all")


def check_colors(rng):
    _c, _r, _b, truth = symmetric_set(rng)
    colors = pc.primitive_colors(truth)
    assert colors.shape == (len(truth), 4) and np.all((colors >= 0) & (colors <= 1))
    for i, j in enumerate(truth):
        if j >= 0:
            assert np.array_equal(colors[i], colors[j])
    keys = {tuple(colors[i]) for i in range(len(truth)) if truth[i] < 0 or i < truth[i]}
    assert len(keys) == int((truth < 0).sum() + (truth >= 0).sum() // 2), "two groups share a colour"
    assert np.array_equal(colors, pc.primitive_colors(truth)), "not reproducible"
    hues = sorted(__import__("colorsys").rgb_to_hsv(*c[:3])[0] for c in keys)
    print(f"colours OK: {len(keys)} groups, hue gaps max {max(np.diff(hues)):.3f}")


def main():
    rng = np.random.default_rng(3)
    check_names()
    check_synthetic(rng)
    print("saved base fits:")
    check_saved_base_fits()
    check_recording(rng)
    check_colors(rng)
    print("ALL OK")


if __name__ == "__main__":
    main()
