"""Tests for Unity scene recordings (.ellipsdfrec) on the Python side (no Blender).

``write_recording`` mirrors ``EllipSDFSceneRecorder.WriteFile`` (Unity project,
EllipsoidLoading/EllipSDFSceneRecorder.cs) byte for byte, so the Blender check
(tools/blender_recording_check.py) can use it to make takes without Unity.

    python tools/recording_test.py
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender" / "ellipsdf_primitive_set"))

import recording_data as rd  # noqa: E402


def write_recording(path, fps, meshes, primitives=None, primitive_frames=None):
    """meshes: dicts name, kind, indices (T*3,), frames (F,V,3), uv?, colors?, submeshes?;
    primitives: dicts name, type, bone; primitive_frames (F,P,13). All Unity space."""
    frames = None
    blob = 0
    header_meshes = []
    chunks = []
    for m in meshes:
        f = np.asarray(m["frames"], dtype="<f4")
        frames = f.shape[0] if frames is None else frames
        assert f.shape[0] == frames
        v = f.shape[1]
        indices = np.asarray(m["indices"], dtype="<u4")
        entry = {"name": m["name"], "kind": m["kind"], "path": m.get("path", m["name"]),
                 "vertex_count": v, "index_count": int(indices.size), "indices_offset": blob}
        if m.get("note"):
            entry["note"] = m["note"]
        chunks.append(indices.tobytes())
        blob += 4 * indices.size
        uv = m.get("uv")
        entry["uv_offset"] = blob if uv is not None else -1
        if uv is not None:
            chunks.append(np.asarray(uv, dtype="<f4").tobytes())
            blob += 8 * v
        colors = m.get("colors")
        entry["colors_offset"] = blob if colors is not None else -1
        if colors is not None:
            chunks.append(np.asarray(colors, dtype="<f4").tobytes())
            blob += 16 * v
        entry["frames_offset"] = blob
        chunks.append(f.tobytes())
        blob += 12 * v * frames
        entry["submeshes"] = m.get("submeshes") or [
            {"start": 0, "count": int(indices.size), "material": "Mat", "color": [1, 1, 1, 1], "texture": ""}]
        header_meshes.append(entry)
    primitives = primitives or []
    if primitive_frames is not None:
        pf = np.asarray(primitive_frames, dtype="<f4")
        frames = pf.shape[0] if frames is None else frames
        assert pf.shape == (frames, len(primitives), rd.PRIMITIVE_FLOATS)
    header = {
        "format": rd.FORMAT, "version": rd.VERSION, "coordinate_system": "unity_world", "units": "meter",
        "fps": fps, "frame_count": frames,
        "source": {"scene": "Test", "unity": "test", "recorded": "2026-12-07T00:00:00", "locked_frame_rate": True},
        "meshes": header_meshes,
        "primitives": {"count": len(primitives), "floats_per_frame": rd.PRIMITIVE_FLOATS,
                       "layout": ["px", "py", "pz", "qx", "qy", "qz", "qw", "hx", "hy", "hz", "e1", "e2",
                                  "visible"],
                       "frames_offset": blob if primitives else -1,
                       "items": [{"name": p["name"], "type": p.get("type", "superquadric"),
                                  "bone": p.get("bone", ""), "path": p.get("path", p["name"]),
                                  **{k: p[k] for k in ("rest", "figure") if k in p}}
                                 for p in primitives]},
    }
    if primitives:
        chunks.append(pf.tobytes())
        blob += pf.nbytes
    header["blob_size"] = blob
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as out:
        out.write(rd.MAGIC)
        out.write(struct.pack("<I", len(raw)))
        out.write(raw)
        for chunk in chunks:
            out.write(chunk)
    return Path(path)


def random_quaternions(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def unity_matrix(xyzw):
    x, y, z, w = xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def superquadric_points(e1, e2, n=7):
    """Points of the unit superquadric (same parametrisation as the Geometry Nodes group)."""
    eta = np.linspace(-np.pi / 2, np.pi / 2, n)
    omega = np.linspace(-np.pi, np.pi, 2 * n)
    eta, omega = np.meshgrid(eta, omega)
    sp = lambda v, e: np.sign(v) * np.abs(v) ** e  # noqa: E731
    return np.stack([sp(np.cos(eta), e1) * sp(np.cos(omega), e2),
                     sp(np.cos(eta), e1) * sp(np.sin(omega), e2),
                     sp(np.sin(eta), e1)], axis=-1).reshape(-1, 3)


def synthetic_take(rng, frames=24):
    """A wobbling closed body, a waving cloth sheet and a few moving superquadrics."""
    # Body: a UV sphere (Unity winding: clockwise seen from outside = Unity front face).
    rings, segs = 8, 12
    verts = [[0, 1, 0]]
    for r in range(1, rings):
        theta = np.pi * r / rings
        for s in range(segs):
            phi = 2 * np.pi * s / segs
            verts.append([np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)])
    verts.append([0, -1, 0])
    verts = np.array(verts) * 0.3 + [0, 1, 0]
    tris = []
    ring = lambda r, s: 1 + (r - 1) * segs + (s % segs)  # noqa: E731
    for s in range(segs):
        tris.append([0, ring(1, s), ring(1, s + 1)])
        for r in range(1, rings - 1):
            a, b, c, d = ring(r, s), ring(r + 1, s), ring(r + 1, s + 1), ring(r, s + 1)
            tris += [[a, b, c], [a, c, d]]
        tris.append([len(verts) - 1, ring(rings - 1, s + 1), ring(rings - 1, s)])
    tris = np.array(tris)
    center = verts.mean(0)
    # Make every triangle a Unity front face pointing outwards: Unity's normal is cross(b-a, c-a).
    for t in tris:
        a, b, c = verts[t]
        if np.dot(np.cross(b - a, c - a), (a + b + c) / 3 - center) < 0:
            t[[1, 2]] = t[[2, 1]]
    t = np.arange(frames)[:, None, None] / frames
    body = verts[None] * (1 + 0.1 * np.sin(2 * np.pi * t + verts[None, :, 1:2] * 3)) \
        + np.array([0.2, 0.0, 0.1])[None, None] * t
    # Cloth: a sheet in Unity XZ plane.
    gx, gz = np.meshgrid(np.linspace(-0.5, 0.5, 6), np.linspace(-0.5, 0.5, 5))
    sheet = np.stack([gx.ravel(), np.full(gx.size, 1.5), gz.ravel()], axis=1)
    quads = []
    for j in range(4):
        for i in range(5):
            a = j * 6 + i
            quads += [[a, a + 6, a + 1], [a + 1, a + 6, a + 7]]
    cloth = sheet[None] + np.stack([np.zeros_like(t[..., 0] + sheet[None, :, 0]),
                                    0.1 * np.sin(4 * sheet[None, :, 0] + 2 * np.pi * t[..., 0]),
                                    np.zeros_like(t[..., 0] + sheet[None, :, 0])], axis=-1)
    uv = np.stack([gx.ravel() + 0.5, gz.ravel() + 0.5], axis=1)
    colors = rng.uniform(size=(sheet.shape[0], 4))
    # Primitives.
    p = 4
    pf = np.zeros((frames, p, rd.PRIMITIVE_FLOATS))
    q0, q1 = random_quaternions(rng, p), random_quaternions(rng, p)
    for f in range(frames):
        a = f / max(frames - 1, 1)
        q = (1 - a) * q0 + a * np.where((np.sum(q0 * q1, 1) < 0)[:, None], -q1, q1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        pf[f, :, 0:3] = rng.normal(size=3) * 0.0 + np.array([[0.1 * i, 1 + 0.05 * f, -0.2 * i] for i in range(p)])
        pf[f, :, 3:7] = q
        pf[f, :, 7:10] = [[0.05, 0.1, 0.2], [0.1, 0.1, 0.1], [0.2, 0.05, 0.08], [0.07, 0.15, 0.05]]
        pf[f, :, 10:12] = [[0.3, 1.0], [1.0, 1.0], [1.5, 0.4], [0.6 + 0.02 * f, 0.8]]
        pf[f, :, 12] = 1.0
    pf[frames // 2:, 2, 12] = 0.0                  # primitive 2 disappears half way
    meshes = [
        {"name": "Body", "kind": "body", "indices": tris.ravel(), "frames": body,
         "submeshes": [{"start": 0, "count": 3 * (len(tris) // 2), "material": "Skin", "color": [0.9, 0.7, 0.6, 1],
                        "texture": ""},
                       {"start": 3 * (len(tris) // 2), "count": 3 * (len(tris) - len(tris) // 2),
                        "material": "Shirt", "color": [0.2, 0.3, 0.8, 1], "texture": ""}]},
        {"name": "SimulationMesh", "kind": "simulation", "indices": np.array(quads).ravel(), "frames": cloth,
         "uv": uv, "colors": colors},
    ]
    primitives = [{"name": f"Prim {i}", "type": "superquadric", "bone": f"Bone{i % 2}"} for i in range(p)]
    return meshes, primitives, pf


def main():
    rng = np.random.default_rng(3)
    M = rd.UNITY_TO_BLENDER
    N = np.diag([-1.0, 1.0, 1.0])

    # 1. Rotation conversion: proper rotation, keeps local axes, maps the primitive's points exactly.
    q = random_quaternions(rng, 200)
    wxyz = rd.unity_rotations_to_blender(q)
    for k in range(200):
        r_u = unity_matrix(q[k])
        h = rng.uniform(0.05, 0.3, 3)
        p_u = rng.normal(size=3)
        m_b = rd.blender_object_matrix(M @ p_u, wxyz[k], h)
        r_b = m_b[:3, :3] / h[None, :]
        assert abs(np.linalg.det(r_b) - 1) < 1e-9 and np.allclose(r_b.T @ r_b, np.eye(3), atol=1e-9)
        assert np.allclose(r_b, M @ r_u @ N, atol=1e-9)
        e1, e2 = rng.uniform(0.2, 1.8), rng.uniform(0.2, 1.8)
        u = superquadric_points(e1, e2)
        blender = (m_b[:3, :3] @ u.T).T + m_b[:3, 3]
        # Local x flips its sign, so each Blender point is the Unity point of the mirrored parameter.
        mirrored = (M @ (p_u[:, None] + r_u @ (h[:, None] * (N @ u.T)))).T
        assert np.allclose(blender, mirrored, atol=1e-9)
        # And it lies on the Unity primitive: implicit function in Unity local coordinates (axes x,y,z, half axes h).
        local = (r_u.T @ (M.T @ blender.T - p_u[:, None])).T / h
        ax = np.abs(local)
        f = (ax[:, 0] ** (2 / e2) + ax[:, 1] ** (2 / e2)) ** (e2 / e1) + ax[:, 2] ** (2 / e1)
        assert np.allclose(f, 1.0, atol=1e-6), f
    print("rotation conversion: proper, axis-preserving, exact on the surface")

    # 2. Winding: Unity front normal cross(b-a, c-a) must become the Blender front normal.
    tri = rng.normal(size=(50, 3, 3))
    n_u = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    b = rd.unity_points_to_blender(tri)[:, [0, 2, 1]]
    n_b = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    assert np.allclose(n_b, (M @ n_u.T).T, atol=1e-5)
    print("winding: Unity front faces stay front faces")

    # 3. File round trip + PC2.
    meshes, primitives, pf = synthetic_take(rng)
    with tempfile.TemporaryDirectory() as tmp:
        path = write_recording(Path(tmp) / "take.ellipsdfrec", 30, meshes, primitives, pf)
        assert rd.is_recording(path)
        rec = rd.read_recording(path)
        assert rec.frame_count == 24 and rec.fps == 30 and rec.primitive_count == 4
        for src, mesh in zip(meshes, rec.meshes):
            assert mesh.name == src["name"] and mesh.kind == src["kind"]
            assert np.array_equal(mesh.indices.ravel(), np.asarray(src["indices"]))
            assert np.allclose(rec.mesh_frames(mesh), src["frames"], atol=1e-6)
            assert np.allclose(rec.mesh_frames(mesh, 5, 9), np.asarray(src["frames"])[5:9], atol=1e-6)
            pc2 = rd.write_pc2(Path(tmp) / f"{mesh.name}.pc2", rec, mesh, chunk=5)
            assert np.allclose(rd.read_pc2(pc2), rd.unity_points_to_blender(src["frames"]), atol=1e-6)
        assert rec.meshes[1].uv is not None and rec.meshes[1].colors is not None and rec.meshes[0].uv is None
        assert np.array_equal(np.bincount(rec.meshes[0].triangle_materials()), [len(meshes[0]["indices"]) // 6,
                              len(meshes[0]["indices"]) // 3 - len(meshes[0]["indices"]) // 6])
        location, rotation, scale, exponents = rec.blender_primitives()
        assert np.allclose(location, rd.unity_points_to_blender(pf[..., :3]), atol=1e-6)
        assert np.all(scale[12:, 2] == 0) and np.all(scale[:12, 2] > 0)
        assert np.all(np.sum(rotation[1:] * rotation[:-1], axis=-1) >= 0)
        # Truncated file → clear error.
        data = path.read_bytes()
        cut = Path(tmp) / "cut.ellipsdfrec"
        cut.write_bytes(data[:-100])
        try:
            rd.read_recording(cut)
            raise AssertionError("truncated file accepted")
        except rd.RecordingError as exc:
            assert "truncated" in str(exc)
    print("file round trip, PC2 and primitive tracks: ok")
    print("ALL OK")


if __name__ == "__main__":
    main()
