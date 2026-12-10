"""Fit one detail zone in its own process, concurrently with the main fit.

Warp's autodiff tape is process-global, so two optimizers cannot train in
parallel threads of one process.  Each zone therefore runs here, in a separate
Python process on the same GPU, while the main window trains the rest of the
mesh.

usage: python detail_zone_worker.py <job.npz>

The job file holds the zone's normalized mesh (``vertices``, ``faces``) and a
JSON ``job`` string: grid ``n``, ``margin``, SDF options, ``device``, ``seed``
and the ``OptimizationWorker`` keyword arguments.  With ``closed_target`` it
also holds the full mesh and the crop box in the zone frame
(``full_vertices``, ``full_faces``, ``crop_lo``, ``crop_hi``); the zone is
then fitted to the full mesh clipped by the crop box (see
``detail_zones.close_zone_target``).  Progress, preview frames
and the result are written to stdout as JSON lines prefixed with
``detail_zones.MESSAGE_PREFIX``; any other output is log text.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import detail_zones as dz  # noqa: E402

FRAME_INTERVAL = 0.25          # seconds between preview frames
_T0 = time.perf_counter()
_TIMING = os.environ.get("DPC_ZONE_TIMING") == "1"


def _t(what: str) -> None:
    if _TIMING:
        print(f"[t] {what} at {time.perf_counter() - _T0:.1f} s", flush=True)


def emit(message: dict) -> None:
    sys.stdout.write(dz.MESSAGE_PREFIX + json.dumps(message) + "\n")
    sys.stdout.flush()


def _start_speculative_retry(job_path: str, job: dict):
    """Start the full-budget refit at once in a child process (see ``run``)."""
    if not _retry_differs(job) or not float(job.get("median_diameter", 0.0) or 0.0) > 0.0:
        return None
    if os.environ.get("DPC_ZONE_SPECULATIVE_RETRY", "1") == "0":
        return None
    import subprocess
    import tempfile
    out = Path(tempfile.mkdtemp(prefix="dz_retry_")) / "retry.npz"
    # stdin stays open as a lifeline: the child exits when this process ends
    child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), job_path,
                              "--retry-only", str(out)],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    return child, out


def _retry_differs(job: dict) -> bool:
    """The full-budget refit is a different fit only when the first fit grows
    into its budget; a zone that starts with its whole share would repeat it."""
    if not job.get("retry", True):
        return False
    kwargs = job.get("kwargs") or {}
    num = int(kwargs.get("num_ellipsoids", job.get("num", 0)) or 0)
    max_count = int(kwargs.get("max_ellipsoids", job.get("max", 0)) or 0)
    return num < max_count


def _speculative_result(spec):
    """Wait for the child's full-budget refit; None if it failed."""
    child, out = spec
    try:
        code = child.wait()
        if code != 0 or not out.exists():
            return None
        with np.load(out, allow_pickle=False) as z:
            shape = z["shape"] if "shape" in z.files else None
            return (z["centers"], z["radii"], z["rotations"], shape)
    finally:
        _cleanup(spec)


def _cleanup(spec) -> None:
    child, out = spec
    if child.poll() is None:
        child.kill()
        child.wait()
    try:
        if out.exists():
            out.unlink()
        out.parent.rmdir()
    except OSError:
        pass


def run(job_path: str, retry_only: str | None = None) -> int:
    """Fit one zone.  The quality refit with the full zone budget, which the
    check below needs whenever the first fit leaves too much uncovered, is
    started at once in a second process (``--retry-only``) and runs next to
    the first fit; it is used exactly as the sequential refit was and killed
    when it is not needed."""
    archive = np.load(job_path, allow_pickle=False)
    job = json.loads(str(archive["job"]))
    spec = None if retry_only else _start_speculative_retry(job_path, job)
    vertices = np.ascontiguousarray(archive["vertices"], dtype=np.float32)
    faces = np.ascontiguousarray(archive["faces"], dtype=np.int32)
    if job.get("seed") is not None:
        np.random.seed(int(job["seed"]))

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore
    _app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])  # noqa: F841

    from optimization import OptimizationWorker
    from sdf_blowup import sparse_band_offsets
    from sdf_compute import SdfComputer

    _t("imports done")
    emit({"type": "stage", "stage": "sdf"})
    computer = SdfComputer(device=job.get("device"))
    computer.set_mesh(vertices, faces)
    margin = float(job["margin"])
    result = computer.compute_voxel_grid(
        n=int(job["n"]), margin=margin, compute_thickness=True,
        thickness_max_resolution=int(job.get("thickness_max_resolution", 128)))
    samples = None
    if job.get("use_sparse_sdf", True):
        samples = computer.compute_sparse_samples(
            n=int(result.n), margin=margin, thickness_result=result,
            offsets_vox=sparse_band_offsets(0.0),
            thickness_sampling_power=float(job.get("thickness_sampling_power", 1.0)))

    grid = np.asarray(result.grid, dtype=np.float32)
    if job.get("closed_target") and "full_vertices" in archive.files:
        # Fit the full mesh clipped by the crop box instead of the open crop.
        full = SdfComputer(device=job.get("device"))
        full.set_mesh(np.ascontiguousarray(archive["full_vertices"], dtype=np.float32),
                      np.ascontiguousarray(archive["full_faces"], dtype=np.int32))
        grid, samples = dz.close_zone_target(
            grid, result.origin, float(result.dx), samples,
            lambda pts: full.query_points(np.ascontiguousarray(pts, np.float32)),
            archive["crop_lo"], archive["crop_hi"])

    base_kwargs = dict(job["kwargs"])
    base_kwargs.update(
        sdf_target_np=grid,
        sdf_samples=samples,
        origin=result.origin,
        dx=result.dx,
        n=result.n,
        thickness_np=getattr(result, "thickness", None),
        sdf_blowup_fraction=0.0,
        sdf_computer=computer,
    )
    # Bone awareness of the base fit, in this zone's normalized frame.
    from bone_motion import RigMotionData, zone_fit_kwargs
    zone_fit_kwargs(base_kwargs, RigMotionData.from_arrays(archive),
                    float(job.get("bone_motion_voxel", 0.0)), float(result.dx))
    total = int(base_kwargs.get("num_steps", 0) or 0)
    state = {"sent": 0.0}

    def fit(num: int, max_count: int):
        kwargs = dict(base_kwargs, num_ellipsoids=int(num), max_ellipsoids=int(max_count))
        worker = OptimizationWorker(**kwargs)
        frame = {"last": None}

        def on_step(step, loss, centers, radii, rotations, shape):
            frame["last"] = (np.asarray(centers, np.float32).copy(), np.asarray(radii, np.float32).copy(),
                             np.asarray(rotations, np.float32).copy(),
                             None if shape is None else np.asarray(shape, np.float32).copy())
            now = time.perf_counter()
            if now - state["sent"] >= FRAME_INTERVAL:
                state["sent"] = now
                emit({"type": "frame", "step": int(step), "total": total, "loss": float(loss),
                      **dz.pack_params(*frame["last"])})

        worker.step_visual.connect(on_step, QtCore.Qt.DirectConnection)
        worker.run()                   # synchronous: this process is the worker thread
        return frame["last"], getattr(worker, "error_message", None)

    _t("SDF done")
    num, max_count = int(base_kwargs.get("num_ellipsoids", 8)), int(base_kwargs.get("max_ellipsoids", 8))
    if retry_only:
        params, error = fit(max_count, max_count)
        if error or params is None:
            return 2
        c, r, q, shape = params
        extra = {} if shape is None else {"shape": shape}
        np.savez(retry_only, centers=c, radii=r, rotations=q, **extra)
        return 0
    emit({"type": "stage", "stage": "fit", "total": total})
    params, error = fit(num, max_count)
    if error or params is None:
        if spec is not None:
            _cleanup(spec)
        emit({"type": "error", "message": str(error) if error else "zone fit produced no primitives"})
        return 2 if error else 3

    # Quality check: a whole finger or toe left uncovered is a few percent of
    # the zone surface.  Refit once and keep the better.  ``max_count`` is the
    # zone's share of the user's total budget, so the refit may not exceed it:
    # it starts with the whole share instead of growing into it.
    _t("first fit done")
    capsule = base_kwargs.get("primitive_shape") == "capsule"
    inset = 0.25 * float(job.get("median_diameter", 0.0) or 0.0)
    query = lambda pts: computer.query_points(np.ascontiguousarray(pts, np.float32))  # noqa: E731
    limit = float(job.get("max_uncovered", 0.04))
    if inset > 0.0:
        missing = dz.uncovered_fraction(vertices, faces, query, params, inset, capsule=capsule)
        emit({"type": "check", "uncovered": missing, "primitives": int(len(params[0]))})
        if missing > limit and num < max_count and job.get("retry", True):
            retry = _speculative_result(spec) if spec is not None else None
            spec = None
            error = None
            if retry is None:              # no child, or it failed: refit here as before
                retry, error = fit(max_count, max_count)
            if retry is not None and not error:
                retry_missing = dz.uncovered_fraction(vertices, faces, query, retry, inset,
                                                      capsule=capsule)
                emit({"type": "check", "uncovered": retry_missing,
                      "primitives": int(len(retry[0])), "retry": True})
                if retry_missing < missing:
                    params = retry
    if spec is not None:
        _cleanup(spec)
    _t("check/retry done")
    emit({"type": "result", **dz.pack_params(*params)})
    return 0


def _exit_with_parent() -> None:
    """Speculative child: stop as soon as the zone process that started it ends."""
    import threading

    def watch():
        try:
            sys.stdin.read()
        finally:
            os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[2] == "--retry-only":
        _exit_with_parent()
        return run(sys.argv[1], retry_only=sys.argv[3])
    if len(sys.argv) != 2:
        print(__doc__)
        return 64
    try:
        return run(sys.argv[1])
    except Exception as exc:          # report instead of a silent crash
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
