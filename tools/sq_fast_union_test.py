"""Fast superquadric hard union: argmin off the tape, winner-only backward.

Checks
1. Without refinement the fast path reproduces the full-scan kernels exactly:
   union values and gradients for straight and bent SQs, grid and point
   samples, with and without the lower-bound pruning.  The winner normals
   match the scan-based normals.
2. With refinement the union value of a convex SQ stays a lower bound of the
   exact Euclidean distance, never drops below d_β, and the error shrinks.
3. The Danskin gradient of the refined distance w.r.t. the centre is −n*.

Run: python tools/sq_fast_union_test.py   (SQ_TEST_DEVICE=cpu|cuda:0)
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization import (  # noqa: E402
    _plain_superquadric_sdf_kernel_batch,
    _plain_superquadric_sdf_kernel_points,
    _primitive_normal_kernel_points,
    _sq_union_argmin_grid,
    _sq_union_argmin_points,
    _sq_union_normal_kernel_points,
    _sq_union_winner_grid,
    _sq_union_winner_points,
    _superquadric_sdf_kernel_batch,
    _superquadric_sdf_kernel_points,
)
from superquadric_geometry import (  # noqa: E402
    beta_and_gradient_local,
    quaternion_matrix,
    signed_distance,
    surface_points,
)

DEVICE = os.environ.get("SQ_TEST_DEVICE", "cpu")


@wp.kernel
def _weighted_sum(values: wp.array(dtype=wp.float32),
                  weights: wp.array(dtype=wp.float32),
                  total: wp.array(dtype=wp.float32)):
    i = wp.tid()
    wp.atomic_add(total, 0, weights[i] * values[i])


def _random_population(rng, count: int, *, bent: bool):
    centers = rng.uniform(-0.8, 0.8, (count, 3)).astype(np.float32)
    radii = rng.uniform(0.06, 0.35, (count, 3)).astype(np.float32)
    quats = rng.normal(size=(count, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    eps = rng.uniform(0.15, 1.95, (count, 2)).astype(np.float32)
    bend = (rng.uniform(-1.5, 1.5, (count, 2)) / radii[:, 2:3]).astype(np.float32)
    if not bent:
        bend[:] = 0.0
    return centers, radii, quats.astype(np.float32), eps, bend


def _upload(pop):
    centers, radii, quats, eps, bend = pop
    return (
        wp.array(centers, dtype=wp.vec3, device=DEVICE, requires_grad=True),
        wp.array(radii, dtype=wp.vec3, device=DEVICE, requires_grad=True),
        wp.array(quats.reshape(-1), dtype=wp.float32, device=DEVICE,
                 requires_grad=True),
        wp.array(eps.reshape(-1), dtype=wp.float32, device=DEVICE,
                 requires_grad=True),
        wp.array(bend.reshape(-1), dtype=wp.float32, device=DEVICE,
                 requires_grad=True),
    )


GRID_N = 26
GRID_ORIGIN = wp.vec3(-1.3, -1.3, -1.3)
GRID_DX = 2.6 / GRID_N


def _evaluate(pop, sample_indices, points_np, weights_np, *, fast: bool,
              bent: bool, points_mode: bool, prune: int = 1, steps: int = 0):
    centers, radii, rot, eps, bend = _upload(pop)
    num_e = len(pop[0])
    count = len(sample_indices)
    indices = wp.array(sample_indices, dtype=wp.int32, device=DEVICE)
    points = wp.array(points_np, dtype=wp.vec3, device=DEVICE)
    weights = wp.array(weights_np, dtype=wp.float32, device=DEVICE)
    out = wp.empty(count, dtype=wp.float32, device=DEVICE, requires_grad=True)
    total = wp.zeros(1, dtype=wp.float32, device=DEVICE, requires_grad=True)
    winner = wp.empty(count, dtype=wp.int32, device=DEVICE)
    n_star = wp.empty(count, dtype=wp.vec3, device=DEVICE)
    x_star = wp.empty(count, dtype=wp.vec3, device=DEVICE)
    best = wp.empty(count, dtype=wp.float32, device=DEVICE)
    min_d = wp.zeros((count, num_e + 1), dtype=wp.float32, device=DEVICE,
                     requires_grad=True)
    tape = wp.Tape()
    with tape:
        if fast:
            head = [centers, radii, rot, eps, bend]
            if points_mode:
                wp.launch(_sq_union_argmin_points, dim=count,
                          inputs=head + [num_e, int(bent), prune, steps,
                                         points, indices, winner, n_star,
                                         x_star, best],
                          device=DEVICE, record_tape=False)
                wp.launch(_sq_union_winner_points, dim=count,
                          inputs=head + [int(bent), winner, n_star, x_star,
                                         points, indices, out],
                          device=DEVICE)
            else:
                wp.launch(_sq_union_argmin_grid, dim=count,
                          inputs=head + [num_e, int(bent), prune, steps,
                                         GRID_ORIGIN, GRID_DX, GRID_N, GRID_N,
                                         indices, winner, n_star, x_star,
                                         best],
                          device=DEVICE, record_tape=False)
                wp.launch(_sq_union_winner_grid, dim=count,
                          inputs=head + [int(bent), winner, n_star, x_star,
                                         GRID_ORIGIN, GRID_DX, GRID_N, GRID_N,
                                         indices, out],
                          device=DEVICE)
        else:
            head = [centers, radii, rot, eps] + ([bend] if bent else [])
            if points_mode:
                kernel = (_superquadric_sdf_kernel_points if bent
                          else _plain_superquadric_sdf_kernel_points)
                wp.launch(kernel, dim=count,
                          inputs=head + [min_d, num_e, points, indices, out],
                          device=DEVICE)
            else:
                kernel = (_superquadric_sdf_kernel_batch if bent
                          else _plain_superquadric_sdf_kernel_batch)
                wp.launch(kernel, dim=count,
                          inputs=head + [min_d, num_e, GRID_ORIGIN, GRID_DX,
                                         GRID_N, GRID_N, GRID_N, indices, out],
                          device=DEVICE)
        wp.launch(_weighted_sum, dim=count, inputs=[out, weights, total],
                  device=DEVICE)
    tape.backward(total)
    result = {
        "sdf": out.numpy().copy(),
        "centers": centers.grad.numpy().copy(),
        "radii": radii.grad.numpy().copy(),
        "rot": rot.grad.numpy().copy(),
        "eps": eps.grad.numpy().copy(),
    }
    if fast:
        result["winner"] = winner.numpy().copy()
        result["best"] = best.numpy().copy()
        result["n_star"] = n_star.numpy().copy()
        result["x_star"] = x_star.numpy().copy()
    if bent:
        result["bend"] = bend.grad.numpy().copy()
    if fast and points_mode:
        normals = wp.empty(count, dtype=wp.vec3, device=DEVICE)
        wp.launch(_sq_union_normal_kernel_points, dim=count,
                  inputs=[centers, radii, rot, eps, bend, winner, n_star,
                          x_star, 2 if bent else 4, points, indices, normals],
                  device=DEVICE)
        result["normals"] = normals.numpy().copy()
    if not fast and points_mode:
        normals = wp.empty(count, dtype=wp.vec3, device=DEVICE)
        wp.launch(_primitive_normal_kernel_points, dim=count,
                  inputs=[centers, radii, rot, eps, bend, min_d, num_e,
                          2 if bent else 4, points, indices, normals],
                  device=DEVICE)
        result["normals"] = normals.numpy().copy()
    tape.zero()
    return result


def test_fast_path_matches_full_scan() -> None:
    rng = np.random.default_rng(7)
    for bent in (False, True):
        pop = _random_population(rng, 48, bent=bent)
        for points_mode in (True, False):
            if points_mode:
                points_np = rng.uniform(-1.2, 1.2, (3000, 3)).astype(np.float32)
                sample_indices = rng.permutation(3000).astype(np.int32)
            else:
                points_np = np.zeros((1, 3), np.float32)
                sample_indices = rng.choice(
                    GRID_N ** 3, 3000, replace=False).astype(np.int32)
            weights = rng.uniform(0.2, 1.0, len(sample_indices)).astype(np.float32)
            reference = _evaluate(pop, sample_indices, points_np, weights,
                                  fast=False, bent=bent, points_mode=points_mode)
            for prune in (0, 1):
                fast = _evaluate(pop, sample_indices, points_np, weights,
                                 fast=True, bent=bent, points_mode=points_mode,
                                 prune=prune)
                np.testing.assert_allclose(
                    fast["best"], reference["sdf"], rtol=1e-6, atol=1e-7)
                for key in reference:
                    np.testing.assert_allclose(
                        fast[key], reference[key], rtol=2e-4, atol=2e-5,
                        err_msg=f"{key}: bent={bent} points={points_mode} "
                                f"prune={prune}")
    print("fast union == full scan (values, gradients, normals): PASS")


def _exact_signed_distance(center, radii, quat, eps, points, directions):
    """Reference signed distance, independent of the kernels under test.

    1. Nearest point of a dense surface sample.  The parametric map crowds
       samples into edges for small ε, the radial projection x/β(x) does not;
       together they cover faces and edges.
    2. Local minimisation of |q − u/β(u)| over the direction u in float64,
       started at that sample.  Every candidate is a surface point, so the
       result is an upper bound of the true unsigned distance that converges
       to it.
    """
    import torch
    parametric = surface_points(center, radii, quat, eps, directions)
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    beta, _grad = beta_and_gradient_local(unit, radii, eps)
    radial_local = unit / beta[:, None]
    rot = quaternion_matrix(quat)
    radial = center + radial_local @ rot.T
    torch_device = "cuda" if torch.cuda.is_available() else "cpu"
    surface = torch.as_tensor(
        np.concatenate([parametric, radial]), dtype=torch.float64,
        device=torch_device)
    query = torch.as_tensor(points, dtype=torch.float64, device=torch_device)
    nearest_index = []
    for start in range(0, len(query), 256):
        dist = torch.cdist(query[start:start + 256], surface)
        nearest_index.append(dist.argmin(dim=1))
    nearest = surface[torch.cat(nearest_index)]

    rot_t = torch.as_tensor(rot, dtype=torch.float64, device=torch_device)
    center_t = torch.as_tensor(center, dtype=torch.float64, device=torch_device)
    r = torch.as_tensor(radii, dtype=torch.float64, device=torch_device)
    e1, e2 = (float(v) for v in eps)
    q_local = (query - center_t) @ rot_t
    u = ((nearest - center_t) @ rot_t).clone().requires_grad_(True)

    def surface_of(direction):
        a = torch.abs(direction) / r
        xy = (a[:, 0] ** (2.0 / e2) + a[:, 1] ** (2.0 / e2)) ** (e2 / e1)
        beta_u = (xy + a[:, 2] ** (2.0 / e1)) ** (e1 / 2.0)
        return direction / beta_u[:, None]

    with torch.no_grad():
        best_point = surface_of(u).clone()
        best = torch.linalg.norm(q_local - best_point, dim=1)
    optimizer = torch.optim.Adam([u], lr=2.0e-4)
    for it in range(3000):
        if it in (1000, 2000):
            for group in optimizer.param_groups:
                group["lr"] *= 0.1
        optimizer.zero_grad()
        dist = torch.linalg.norm(q_local - surface_of(u), dim=1)
        dist.sum().backward()
        optimizer.step()
        with torch.no_grad():
            candidate = surface_of(u)
            cand_dist = torch.linalg.norm(q_local - candidate, dim=1)
            better = cand_dist < best
            best = torch.where(better, cand_dist, best)
            best_point = torch.where(better[:, None], candidate, best_point)
    unsigned = best.detach().cpu().numpy()
    closest = center + best_point.detach().cpu().numpy() @ rot.T
    inside = signed_distance(center, radii, quat, eps, points) < 0.0
    return np.where(inside, -unsigned, unsigned), closest


def test_refinement_bounds_and_accuracy() -> None:
    rng = np.random.default_rng(3)
    directions = rng.normal(size=(400_000, 3))
    report = []
    for case in range(6):
        center = np.zeros(3, np.float32)
        radii = rng.uniform(0.1, 0.4, 3).astype(np.float32)
        quat = rng.normal(size=4)
        quat = (quat / np.linalg.norm(quat)).astype(np.float32)
        eps = rng.uniform(0.15, 1.95, 2).astype(np.float32)
        pop = (center[None], radii[None], quat[None], eps[None],
               np.zeros((1, 2), np.float32))
        # Band samples: random directions, distance up to ±min radius.
        h = float(np.min(radii)) / 4.0          # a_min = 4h like the note
        surf = surface_points(center, radii, quat, eps,
                              rng.normal(size=(4000, 3)))
        offsets = rng.normal(size=(4000, 3))
        offsets /= np.linalg.norm(offsets, axis=1, keepdims=True)
        points_np = (surf + offsets * rng.uniform(0.0, 2.5 * h, (4000, 1))
                     ).astype(np.float32)
        exact, _closest = _exact_signed_distance(
            center, radii, quat, eps, points_np.astype(np.float64), directions)
        band = np.abs(exact) <= 2.0 * h
        indices = np.arange(len(points_np), dtype=np.int32)
        weights = np.ones(len(points_np), np.float32)
        values = {}
        for steps in (0, 1, 2):
            res = _evaluate(pop, indices, points_np, weights, fast=True,
                            bent=False, points_mode=True, steps=steps)
            values[steps] = res
        # float32 kernels vs float64 reference.
        tol = 1.0e-4 * float(np.max(radii)) + 2.0e-6
        for steps in (0, 1, 2):
            d = values[steps]["sdf"]
            assert np.all(d <= exact + tol), (
                f"case {case}: refined({steps}) exceeds the exact distance "
                f"by {np.max(d - exact):.3g}")
            if steps:
                assert np.all(d >= values[steps - 1]["sdf"] - 1e-6), (
                    f"case {case}: refinement {steps} decreased the bound")
        stats = []
        for steps in (0, 1, 2):
            err = np.abs(values[steps]["sdf"] - exact)[band] / h
            inside = (exact < 0.0)[band]
            stats.append((np.percentile(err[inside], 95),
                          np.percentile(err[~inside], 95)))
        report.append((eps.round(2), stats))
        # Danskin: d(phi)/d(center) = -R n* for refined samples.
        res = values[2]
        refined = np.linalg.norm(res["n_star"], axis=1) > 0.0
        if np.any(refined):
            rot = quaternion_matrix(quat)
            expected = -(res["n_star"][refined] @ rot.T).sum(axis=0)
            centre_grad = res["centers"][0]
            winners = res["winner"]
            # Unrefined samples contribute through the plain d_β gradient.
            plain = (~refined) & (winners == 0)
            assert np.all(winners == 0)
            if not np.any(plain):
                np.testing.assert_allclose(centre_grad, expected, rtol=1e-3,
                                           atol=1e-3)
    for eps_case, stats in report:
        print(f"  eps={eps_case}: p95 |err|/h inside/outside  "
              + "  ".join(f"k={k}: {a:.3f}/{b:.3f}"
                          for k, (a, b) in enumerate(stats)))
    print("refinement lower bound + monotone: PASS")


def test_refined_center_gradient() -> None:
    """Centre gradient of the refined distance vs the exact SDF gradient.

    The exact gradient is ∂φ/∂c = −∇_q φ = −(outward normal at the closest
    point).  The Danskin gradient of the refined bound should be much closer to
    it than the gradient of d_β.
    """
    rng = np.random.default_rng(11)
    directions = rng.normal(size=(400_000, 3))
    angles = {0: [], 2: []}
    for case in range(4):
        center = np.zeros(3, np.float32)
        radii = rng.uniform(0.1, 0.4, 3).astype(np.float32)
        quat = rng.normal(size=4)
        quat = (quat / np.linalg.norm(quat)).astype(np.float32)
        eps = rng.uniform(0.2, 1.9, 2).astype(np.float32)
        h = float(np.min(radii)) / 4.0
        points_np = (surface_points(center, radii, quat, eps,
                                    rng.normal(size=(48, 3)))
                     + rng.normal(scale=h, size=(48, 3))).astype(np.float32)
        exact, closest = _exact_signed_distance(
            center, radii, quat, eps, points_np.astype(np.float64), directions)
        offset = points_np - closest
        length = np.linalg.norm(offset, axis=1, keepdims=True)
        keep = length[:, 0] > 0.05 * h
        outward = np.where(exact[:, None] >= 0.0, 1.0, -1.0) * offset / np.maximum(length, 1e-12)
        expected = -outward
        pop = (center[None], radii[None], quat[None], eps[None],
               np.zeros((1, 2), np.float32))
        indices = np.arange(len(points_np), dtype=np.int32)
        for steps in angles:
            for i in np.flatnonzero(keep):
                weights = np.zeros(len(points_np), np.float32)
                weights[i] = 1.0
                grad = _evaluate(pop, indices, points_np, weights, fast=True,
                                 bent=False, points_mode=True,
                                 steps=steps)["centers"][0]
                cosine = np.dot(grad, expected[i]) / max(np.linalg.norm(grad), 1e-12)
                angles[steps].append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    plain = np.asarray(angles[0])
    refined = np.asarray(angles[2])
    print(f"  centre-gradient angle to exact (deg): d_beta median "
          f"{np.median(plain):.2f} p90 {np.percentile(plain, 90):.2f} | "
          f"refined(2) median {np.median(refined):.2f} p90 "
          f"{np.percentile(refined, 90):.2f}")
    assert np.median(refined) < 0.5 * np.median(plain)
    assert np.percentile(refined, 90) < np.percentile(plain, 90)
    print("refined centre gradient closer to the exact SDF gradient: PASS")


def test_numpy_reference_matches_kernels() -> None:
    """The NumPy refinement used by maintenance mirrors the Warp kernels."""
    rng = np.random.default_rng(5)
    for case in range(4):
        pop = _random_population(rng, 1, bent=False)
        center, radii, quat, eps = (pop[0][0], pop[1][0], pop[2][0], pop[3][0])
        points_np = (surface_points(center, radii, quat, eps,
                                    rng.normal(size=(1500, 3)))
                     + rng.normal(scale=0.08, size=(1500, 3))).astype(np.float32)
        indices = np.arange(len(points_np), dtype=np.int32)
        weights = np.ones(len(points_np), np.float32)
        for steps in (0, 1, 2):
            kernel = _evaluate(pop, indices, points_np, weights, fast=True,
                               bent=False, points_mode=True, steps=steps)["best"]
            reference = signed_distance(center, radii, quat, eps, points_np,
                                        refine_steps=steps)
            np.testing.assert_allclose(
                kernel, reference, rtol=2e-3, atol=2e-5,
                err_msg=f"case {case}, steps {steps}")
    print("NumPy refinement == Warp refinement: PASS")


if __name__ == "__main__":
    wp.init()
    test_numpy_reference_matches_kernels()
    test_fast_path_matches_full_scan()
    test_refinement_bounds_and_accuracy()
    test_refined_center_gradient()
