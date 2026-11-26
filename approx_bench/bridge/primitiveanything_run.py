"""Run the original PrimitiveAnything (Ye et al., SIGGRAPH 2025) on one mesh.

usage: <PrimitiveAnything venv>/python primitiveanything_run.py <job.npz>

The model runs in its own virtual environment
(``third_party/PrimitiveAnything/.venv``, torch 2.11 + CUDA 12.8), so this
script must not import ``approx_bench``; apart from ``_watch.py`` it is
self-contained.  The repository code is imported unchanged and the inference
path of its ``demo.py`` is reproduced step by step (normalize to 1.6,
mesh2sdf/marching-cubes watertight remesh, dilation along vertex normals,
10,000 surface points + normals from mesh_to_sdf's virtual scans,
``generate_w_recon_loss`` with fp16 autocast).  Runtime substitutions:

* ``pytorch3d``: only ``euler_angles_to_matrix`` and ``chamfer_distance`` are
  used; both are provided below in plain torch (same math as pytorch3d 0.7,
  BSD licence) instead of building pytorch3d for sm_120;
* ``open3d``: only ``io.read_point_cloud`` is used (to read the basic-shape
  point clouds); replaced by a small PLY reader;
* the Michelangelo ShapeVAE checkpoint is not read: ``mesh-transformer.ckpt.60.pt``
  holds the same 308 encoder tensors (bit-identical) and is loaded strictly
  afterwards, so the 3.9 GB file would be overwritten anyway;
* surface sampling: mesh_to_sdf's ``scan`` method (pyrender, here through a
  hidden pyglet/WGL window instead of EGL).  If OpenGL is unavailable, or
  with ``params["sampler"] == "visibility"``, area-weighted samples that are
  visible from 100 directions (point z-buffer on the GPU) are used instead
  (reported in ``info["sampler"]``).

job.npz: ``vertices`` (V,3) float32 and ``faces`` (F,3) int32 in ApproxBench's
normalized frame, ``job`` = JSON ``{"params": {...}}`` with ``seed``,
``max_primitives`` (<= 144), ``dilated_offset`` (0.015), ``watertight`` (True),
``temperature`` (0.0).

Output primitives are expressed in the input frame: a point p is inside iff
l = R^T (p - center) satisfies |l_i| <= h_i (cuboid), sum (l_i/h_i)^2 <= 1
(ellipsoid) or (l_x/h_x)^2 + (l_y/h_y)^2 <= 1 and |l_z| <= h_z (cylinder, axis
= local Z), with R = rotation of ``rotation_xyzw`` (local to world).
Messages to the parent are JSON lines prefixed with ``@@AB``.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PA_DIR = HERE.parent / "third_party" / "PrimitiveAnything"
AR_CHECKPOINT = "ckpt/mesh-transformer.ckpt.60.pt"
CONFIG = "configs/infer.yml"
MODEL_LIMIT = 144                      # max_primitive_len of configs/infer.yml
NORM_EXTENT = 1.6                      # demo.py scales the longest bbox side to 1.6
SAMPLE_COUNT = 10000                   # demo.py: sample_num

PREFIX = "@@AB "

# PrimitiveAnything type codes (primitive_transformer.SHAPE_CODE) -> ApproxBench kinds.
# The basic shapes (data/basic_shapes_norm) all span [-1, 1]^3, so the model's
# per-axis scale is the half extent; the cylinder axis is the shape's local Z.
KIND = {0: "cuboid", 1: "ellipsoid", 2: "cylinder"}

# The model works in a frame rotated by -90 deg about X relative to the point
# cloud: training compares pc with primitives @ Rx(+90) (row vectors), i.e.
# (x, y, z) -> (x, z, -y), the same swap demo.py applies to its GLB.
AXIS_SWAP = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))


def emit(message: dict) -> None:
    sys.stdout.write(PREFIX + json.dumps(message) + "\n")
    sys.stdout.flush()


def stage(name: str) -> None:
    emit({"type": "stage", "stage": name})


# --------------------------------------------------------------------------- shims

def _read_ply_xyz(path: str):
    """x, y, z of the vertex element of a PLY file (what open3d returns as points)."""
    import numpy as np

    types_ = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2",
              "int16": "i2", "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4",
              "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
              "double": "f8", "float64": "f8"}
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            line = line.decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        body = f.read()
    fmt = next(h.split()[1] for h in header if h.startswith("format"))
    elements = [h.split() for h in header if h.startswith("element")]
    if not elements or elements[0][1] != "vertex":
        raise ValueError(f"{path}: the vertex element must come first")
    count, props, current = int(elements[0][2]), [], None
    for h in header:
        t = h.split()
        if t[0] == "element":
            current = t[1]
        elif t[0] == "property" and current == "vertex":
            if t[1] == "list":
                raise ValueError(f"{path}: list property in vertex element")
            props.append((t[2], types_[t[1]]))
    if fmt == "ascii":
        rows = body.decode("ascii").split("\n")[:count]
        names = [p[0] for p in props]
        data = np.array([[float(x) for x in r.split()[:len(names)]] for r in rows])
        cols = [names.index(c) for c in "xyz"]
        return data[:, cols].astype(np.float64)
    endian = "<" if fmt == "binary_little_endian" else ">"
    dtype = np.dtype([(n, endian + t) for n, t in props])
    v = np.frombuffer(body, dtype=dtype, count=count)
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)


def install_shims() -> None:
    """Register minimal ``pytorch3d`` and ``open3d`` modules (see module docstring)."""
    import torch

    # --- pytorch3d.transforms.euler_angles_to_matrix (pytorch3d/transforms/rotation_conversions.py)
    def _axis_angle_rotation(axis: str, angle):
        cos, sin = torch.cos(angle), torch.sin(angle)
        one, zero = torch.ones_like(angle), torch.zeros_like(angle)
        if axis == "X":
            flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
        elif axis == "Y":
            flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
        elif axis == "Z":
            flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
        else:
            raise ValueError("letter must be either X, Y or Z.")
        return torch.stack(flat, -1).reshape(angle.shape + (3, 3))

    def euler_angles_to_matrix(euler_angles, convention: str):
        if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
            raise ValueError("Invalid input euler angles.")
        if len(convention) != 3 or convention[1] in (convention[0], convention[2]):
            raise ValueError(f"Invalid convention {convention}.")
        m = [_axis_angle_rotation(c, e) for c, e in zip(convention, torch.unbind(euler_angles, -1))]
        return torch.matmul(torch.matmul(m[0], m[1]), m[2])

    # --- pytorch3d.loss.chamfer_distance for dense batches (no lengths / normals /
    # weights), point_reduction="mean", batch_reduction="mean", norm=2: squared
    # distance to the nearest neighbour, averaged over points, then over the batch.
    def _nn_sq_dist(x, y, chunk=2048):
        out = []
        for s in range(0, x.shape[1], chunk):
            d = (x[:, s:s + chunk, None, :] - y[:, None, :, :]).pow(2).sum(-1)
            out.append(d.min(dim=-1).values)
        return torch.cat(out, dim=1)

    def chamfer_distance(x, y, x_lengths=None, y_lengths=None, x_normals=None, y_normals=None,
                         weights=None, batch_reduction="mean", point_reduction="mean", norm=2,
                         single_directional=False, abs_cosine=True):
        if any(a is not None for a in (x_lengths, y_lengths, x_normals, y_normals, weights)) \
                or batch_reduction != "mean" or point_reduction != "mean" or norm != 2:
            raise NotImplementedError("chamfer_distance shim: only the defaults used by PrimitiveAnything")
        n = max(x.shape[0], 1)
        cham_x = _nn_sq_dist(x, y).sum(1).div(x.shape[1]).sum() / n
        if single_directional:
            return cham_x, None
        cham_y = _nn_sq_dist(y, x).sum(1).div(y.shape[1]).sum() / n
        return cham_x + cham_y, None

    p3d = types.ModuleType("pytorch3d")
    p3d.loss = types.ModuleType("pytorch3d.loss")
    p3d.transforms = types.ModuleType("pytorch3d.transforms")
    p3d.loss.chamfer_distance = chamfer_distance
    p3d.transforms.euler_angles_to_matrix = euler_angles_to_matrix
    sys.modules.update({"pytorch3d": p3d, "pytorch3d.loss": p3d.loss,
                        "pytorch3d.transforms": p3d.transforms})

    # --- open3d.io.read_point_cloud
    class _PointCloud:
        def __init__(self, points):
            self.points = points

    o3d = types.ModuleType("open3d")
    o3d.io = types.ModuleType("open3d.io")
    o3d.io.read_point_cloud = lambda path: _PointCloud(_read_ply_xyz(path))
    sys.modules.update({"open3d": o3d, "open3d.io": o3d.io})


# --------------------------------------------------------------- demo.py preprocessing

def normalize_vertices(vertices, scale=0.9):                         # demo.py
    bbmin, bbmax = vertices.min(0), vertices.max(0)
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * scale / (bbmax - bbmin).max()
    vertices = (vertices - center) * scale
    return vertices, center, scale


def export_to_watertight(normalized_mesh, octree_depth: int = 7):    # demo.py
    import mesh2sdf.core
    import numpy as np
    import skimage.measure
    import trimesh

    size = 2 ** octree_depth
    level = 2 / size
    scaled_vertices, to_orig_center, to_orig_scale = normalize_vertices(normalized_mesh.vertices)
    sdf = mesh2sdf.core.compute(scaled_vertices, normalized_mesh.faces, size=size)
    vertices, faces, normals, _ = skimage.measure.marching_cubes(np.abs(sdf), level)
    vertices = vertices / size * 2 - 1
    vertices = vertices / to_orig_scale + to_orig_center
    return trimesh.Trimesh(vertices, faces, normals=normals)


def scan_surface_points(mesh, count, rng):
    """demo.sample_surface_points(..., return_surface_pc_normals=True) with the
    default 'scan' method (100 scans, 400 px, bounding radius = 1.1 * max |v|)."""
    import numpy as np
    from mesh_to_sdf import get_surface_point_cloud

    cloud = get_surface_point_cloud(mesh, "scan", None, 100, 400, 10000000, calculate_normals=True)
    idx = rng.choice(cloud.points.shape[0], count, replace=True)
    return np.concatenate([cloud.points[idx], cloud.normals[idx]], axis=-1)


def visible_surface_points(mesh, count, rng, dense=500000, views=100, res=256):
    """Fallback without OpenGL: dense area-weighted samples with face normals,
    kept if they are visible (point z-buffer with a 3x3 min filter) from at
    least one of ``views`` directions, normals flipped towards the viewer like
    the scans do.  The watertight |sdf| remesh has a hidden inner shell in
    thick parts, which must not be sampled."""
    import numpy as np
    import torch

    area = mesh.area_faces
    face = rng.choice(len(area), dense, p=area / area.sum())
    r = rng.random((dense, 2))
    flip = r.sum(1) > 1
    r[flip] = 1 - r[flip]
    tri = mesh.triangles[face]
    pts = tri[:, 0] + r[:, :1] * (tri[:, 1] - tri[:, 0]) + r[:, 1:] * (tri[:, 2] - tri[:, 0])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P = torch.tensor(pts, dtype=torch.float32, device=dev)
    N = torch.tensor(mesh.face_normals[face], dtype=torch.float32, device=dev)
    radius = float(np.linalg.norm(mesh.vertices, axis=1).max()) * 1.1
    pix = 2 * radius / res
    seen_any = torch.zeros(dense, dtype=torch.bool, device=dev)
    facing = torch.zeros(dense, device=dev)
    i = np.arange(views) + 0.5
    phi, theta = np.arccos(1 - 2 * i / views), np.pi * (1 + 5 ** 0.5) * i
    for d in np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1):
        a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(d, a)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        basis = torch.tensor(np.stack([e1, e2, d], 1), dtype=torch.float32, device=dev)
        q = P @ basis
        uv = ((q[:, :2] + radius) / pix).long().clamp(0, res - 1)
        idx = uv[:, 0] * res + uv[:, 1]
        z = torch.full((res * res,), float("inf"), device=dev).scatter_reduce(0, idx, q[:, 2], "amin")
        z = -torch.nn.functional.max_pool2d(-z.view(1, 1, res, res), 3, 1, 1).view(-1)
        seen = q[:, 2] <= z[idx] + 2 * pix
        seen_any |= seen
        facing += torch.where(seen, -(N @ basis[:, 2]), torch.zeros_like(facing))
    keep = torch.nonzero(seen_any).squeeze(1).cpu().numpy()
    pick = keep[rng.choice(len(keep), count, replace=True)]
    normals = N[pick] * torch.where(facing[pick] < 0, -1.0, 1.0)[:, None]
    return np.concatenate([pts[pick], normals.cpu().numpy().astype(np.float64)], axis=-1)


# --------------------------------------------------------------------------- main

def run(job_path: str) -> int:
    t_start = time.time()
    import numpy as np

    archive = np.load(job_path, allow_pickle=False)
    params = json.loads(str(archive["job"]))["params"]
    vertices = np.asarray(archive["vertices"], dtype=np.float64)
    faces = np.asarray(archive["faces"], dtype=np.int64)
    seed = int(params.get("seed", 0))
    max_prims = max(1, min(int(params.get("max_primitives", MODEL_LIMIT)), MODEL_LIMIT))
    dilated_offset = float(params.get("dilated_offset", 0.015))
    watertight = bool(params.get("watertight", True))
    temperature = float(params.get("temperature", 0.0))
    sampler = str(params.get("sampler", "scan"))
    if not (PA_DIR / AR_CHECKPOINT).is_file():
        emit({"type": "error", "message": f"PrimitiveAnything checkpoint not found: {PA_DIR / AR_CHECKPOINT}"})
        return 2

    timings = {}
    os.chdir(PA_DIR)                       # the repository uses paths relative to its root
    sys.path.insert(0, str(PA_DIR))
    os.environ.pop("PYOPENGL_PLATFORM", None)   # demo.py asks for EGL; Windows uses pyglet/WGL
    os.environ["TQDM_DISABLE"] = "1"
    install_shims()
    scan_error = None
    if sampler == "scan":
        try:
            import mesh_to_sdf  # noqa: F401  (must be imported before pyrender / OpenGL)
        except Exception as exc:          # pragma: no cover - depends on the GL setup
            scan_error = f"{type(exc).__name__}: {exc}"

    stage("loading model")
    t = time.time()
    import torch
    import trimesh
    import yaml
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from scipy.spatial.transform import Rotation
    from primitive_anything.michelangelo.models.tsal.asl_pl_module import AlignedShapeAsLatentPLModule
    from primitive_anything.primitive_transformer import PrimitiveTransformerDiscrete

    if not torch.cuda.is_available():
        emit({"type": "error", "message": "PrimitiveAnything needs a CUDA GPU"})
        return 2
    AlignedShapeAsLatentPLModule.init_from_ckpt = lambda self, path, ignore_keys=(): None
    with open(CONFIG, "r") as fp:
        cfg = yaml.load(fp, Loader=yaml.FullLoader)["model"]
    cfg.pop("name")
    transformer = PrimitiveTransformerDiscrete(**cfg)
    transformer.load_state_dict(torch.load(AR_CHECKPOINT, map_location="cpu", weights_only=True))
    device = torch.device("cuda")
    accelerator = Accelerator(mixed_precision="fp16")
    transformer = accelerator.prepare(transformer)
    transformer.eval()
    transformer.bs_pc = transformer.bs_pc.cuda()
    transformer.rotation_matrix_align_coord = transformer.rotation_matrix_align_coord.cuda()
    timings["load"] = time.time() - t

    # ---- demo.do_inference
    set_seed(seed)
    rng = np.random.default_rng(seed)
    mesh = trimesh.Trimesh(vertices, faces)
    lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    c0, e0 = (lo + hi) / 2, float((hi - lo).max())
    mesh.vertices = (mesh.vertices - c0[None, :]) / e0 * NORM_EXTENT
    if watertight:
        stage("watertight remesh")
        t = time.time()
        mesh = export_to_watertight(mesh)
        timings["watertight"] = time.time() - t
    if dilated_offset > 0:
        mesh.vertices = mesh.vertices + mesh.vertex_normals * dilated_offset
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.fix_normals()

    stage("sampling surface")
    t = time.time()
    used_sampler = "scan"
    if sampler == "scan" and scan_error is None:
        try:
            pc_normal = scan_surface_points(mesh, SAMPLE_COUNT, rng)
        except Exception as exc:          # pragma: no cover - depends on the GL setup
            scan_error = f"{type(exc).__name__}: {exc}"
    if sampler != "scan" or scan_error is not None:
        if scan_error:
            print(f"scan sampling unavailable ({scan_error}); using visibility-filtered surface sampling")
        used_sampler = "visibility"
        pc_normal = visible_surface_points(mesh, SAMPLE_COUNT, rng)
    timings["sampling"] = time.time() - t
    pc_coor, normals = pc_normal[:, :3], pc_normal[:, 3:]
    c1, e1 = np.zeros(3), NORM_EXTENT
    if dilated_offset > 0:
        lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
        c1, e1 = (lo + hi) / 2, float((hi - lo).max())
        pc_coor = (pc_coor - c1[None, :]) / e1 * NORM_EXTENT
    if not (np.linalg.norm(normals, axis=-1) > 0.99).all():
        emit({"type": "error", "message": "surface normals are not unit vectors"})
        return 2
    input_pc = torch.tensor(np.concatenate([pc_coor, normals], axis=-1, dtype=np.float16),
                            dtype=torch.float16, device=device)[None]

    stage(f"generating (0/{max_prims})")
    t = time.time()
    steps = [0]
    forward = transformer.forward

    def counting_forward(*args, **kwargs):
        steps[0] += 1
        if steps[0] > 1:
            stage(f"generating ({steps[0] - 1}/{max_prims})")
        return forward(*args, **kwargs)

    transformer.forward = counting_forward
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), accelerator.autocast():
        recon, _ = transformer.generate_w_recon_loss(pc=input_pc, temperature=temperature,
                                                     single_directional=True, max_seq_len=max_prims)
    torch.cuda.synchronize()
    timings["generate"] = time.time() - t
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20

    # ---- convert to the input frame (inverse of both normalizations + axis swap)
    type_code = recon["type_code"][0].cpu().numpy()
    scale = recon["scale"][0].float().cpu().numpy().astype(np.float64)
    euler = recon["rotation"][0].float().cpu().numpy().astype(np.float64)
    trans = recon["translation"][0].float().cpu().numpy().astype(np.float64)
    swap = np.array(AXIS_SWAP)
    k0, k1 = e0 / NORM_EXTENT, e1 / NORM_EXTENT
    primitives, raw = [], []
    for i in range(len(type_code)):
        if type_code[i] == -1:             # demo.write_output stops at the first padding
            break
        rot = swap @ Rotation.from_euler("XYZ", euler[i], degrees=True).as_matrix()
        quat = Rotation.from_matrix(rot).as_quat()
        if quat[3] < 0:
            quat = -quat
        center = c0 + k0 * c1 + k0 * k1 * (swap @ trans[i])
        primitives.append({
            "kind": KIND[int(type_code[i])],
            "center": center.tolist(),
            "half_extents": (k0 * k1 * scale[i]).tolist(),
            "rotation_xyzw": quat.tolist(),
        })
        raw.append({"type_code": int(type_code[i]), "translation": trans[i].tolist(),
                    "rotation_euler_xyz_deg": euler[i].tolist(), "scale": scale[i].tolist()})

    counts = {k: sum(p["kind"] == k for p in primitives) for k in KIND.values()}
    info = {
        "count": len(primitives),
        "counts": counts,
        "stopped_by_eos": len(primitives) < max_prims,
        "sampler": used_sampler,
        "scan_error": scan_error,
        "max_primitives": max_prims,
        "seed": seed,
        "temperature": temperature,
        "dilated_offset": dilated_offset,
        "watertight": watertight,
        "processed_vertices": int(len(mesh.vertices)),
        "processed_faces": int(len(mesh.faces)),
        "frame": {"c0": c0.tolist(), "e0": e0, "c1": c1.tolist(), "e1": e1},
        "timings": timings,
        "peak_vram_allocated_mb": round(peak_alloc, 1),
        "peak_vram_reserved_mb": round(peak_reserved, 1),
        "gpu": torch.cuda.get_device_name(0),
        "raw": raw,
    }
    emit({"type": "result", "primitives": primitives, "time": time.time() - t_start, "info": info})
    return 0


def main() -> int:
    sys.path.insert(0, str(HERE))
    from _watch import watch_parent
    watch_parent()
    if len(sys.argv) != 2:
        emit({"type": "error", "message": "usage: primitiveanything_run.py <job.npz>"})
        return 2
    try:
        return run(sys.argv[1])
    except Exception as exc:
        traceback.print_exc(file=sys.stdout)
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
