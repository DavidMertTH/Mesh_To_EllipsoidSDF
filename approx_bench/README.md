# ApproxBench

ApproxBench compares shape approximation methods on one mesh. You load an
object, approximate it with several methods side by side, measure each result
against the input surface, and compare the measurements in charts. EllipSDF
is the reference.

Start it from the repository root (same virtual environment as EllipSDF):

```powershell
.venv\Scripts\python.exe -m approx_bench meshes\bunny.obj
```

You can also double-click `approx_bench\Start.bat`. The mesh path is
optional; you can also drop a file onto the window.

## Workflow

1. **Load a mesh.** OBJ, PLY, STL, GLB and FBX work; EllipSDF's loader is used.
   Like EllipSDF, the mesh is centred and scaled so its longest axis spans
   [-1, 1]. Every method receives this normalized mesh.
2. **Approximation page.** Each method has its own column: a settings panel
   on top and a 3-D view of its result below. The leftmost column shows the
   input. **Run all** runs the selected columns one after another, so the GPU
   is never shared and the fit times stay comparable. You can add the same
   method several times with different settings (**+ Add method**), for
   example for a parameter study.
3. **Measure.** This computes every metric for all finished columns, then
   switches to the evaluation page.
4. **Evaluation page.** It shows bar charts per metric, distance distributions
   (histogram and CDF), error heat maps on the input surface, accuracy against
   complexity, and a table. Results can be exported as CSV or JSON.

## Methods

| Method | Representation | Implementation |
| --- | --- | --- |
| EllipSDF | ellipsoids / superquadrics / spheres | The original code, run headless in a subprocess (`bridge/ellipsdf_fit.py`) |
| MorphIt | spheres | Re-implementation in PyTorch, aligned line by line with the official code |
| MorphIt (original code) | spheres | The authors' code, unchanged, run in a subprocess (`bridge/morphit_original.py`) |
| Marching-Primitives | superquadrics | Port of the MATLAB reference `MPS.m` to PyTorch |
| Light-SQ | superquadrics | Port of the released code (without the unreleased CoACD stage) |
| EMS (hierarchical) | superquadrics | Original Python core in its own environment; hierarchy ported from the MATLAB original |
| PrimitiveAnything | cuboids, cylinders, ellipsoids | Original code and weights in their own environment (learned) |
| SuperFit | SuperFrusta (or superquadrics / cuboids) | Original code in its own environment (`bridge/superfit_run.py`) |

All of them work on arbitrary objects. None of them needs training data.

### EllipSDF

`bridge/ellipsdf_fit.py` runs EllipSDF's full-object fit:

- the mesh SDF grid with feature thickness, then sparse SDF samples
- the optional size-region budget
- `OptimizationWorker`, with keyword arguments built the same way
  `MainWindow.start_optimization` builds them

The settings come from your EllipSDF configuration. The shape panel values
come from `panel_settings.json` and the Settings dialog values from
`app_settings.json`. The column's own values override both. Turn off **Use
EllipSDF app settings** to use the code defaults instead.

**Detail zones** run as in the EllipSDF window. The default is your app
setting. `bridge/ellipsdf_zones.py` runs the pipeline without a window and
uses EllipSDF's own functions for every step:

1. `plan_full_fit` finds the zones and splits the primitive budget.
2. `carve_global_target` and `main_zone_cores` remove the zone cores from the
   main fit's target.
3. Each zone runs in its own `detail_zone_worker.py` process, in parallel with
   the main fit. A zone whose process fails is fitted again inside the main
   process.
4. `merge_zone_results` merges the zones, and `detail_zone_stitch` refits the
   seams.

Only the orchestration (`DetailZoneRun` in the window) is replaced. When you
press **Stop**, the bridge also ends its zone processes. If ApproxBench itself
is killed, the bridge and its zone processes exit on their own.

Example: T-Pose, superquadrics, symmetry on, 150/200 primitives, 3000 steps,
grid 256. Mean vertex error in % of the diagonal:

| Region | Without zones | With zones |
| --- | --- | --- |
| Hands | 0.131 | 0.017 |
| Feet | 0.100 | 0.059 |
| Rest of the body | 0.030 | 0.036 |

The surface-wide metrics barely change. The hands are a small part of the
surface, and the body loses a little budget to the zones.

Not included: rig and bone awareness (including the zone record for morph
poses) and SDF blow-up. **Symmetry** is off by default, because most test
objects are not mirror-symmetric. Zones are mirrored in pairs only when it is
on.

A separate process is needed because Warp's autodiff tape is process-global.
It also means a crash in the fit cannot take down the comparison app.

### MorphIt

Source: Nechyporenko et al., *MorphIt: Flexible Spherical Approximation of
Robot Morphology*, arXiv:2507.14061. Official code:
github.com/HIRO-group/MorphIt-1.

Where the paper and the code differ, the code is followed:

- Radii are `softplus(raw)`.
- Centres start on a voxel grid inside the mesh.
- The loss has the six paper terms plus the code's Hausdorff and
  mesh-containment terms.
- The preset weights are the code's (B, V, S). The paper's weights can also be
  selected.
- Adam, gradient clipping, and the code's per-step projection: a centre on the
  outer side of its nearest surface sample's tangent plane is moved back along
  that normal.
- The boundary term averages over every (surface sample, sphere) pair, and the
  Hausdorff term averages the squared top 15 % of the positive gaps, both as in
  the code.
- Density control replaces the spheres with the lowest marginal value every
  160 iterations. The replaced share starts at 40 % and cools by a factor of
  0.85 per pass.

The learning rates and weights are absolute numbers. MorphIt therefore runs in
a frame whose bounding-box diagonal is **Working diagonal** (default 1).

One difference remains: the re-implementation tests inside/outside with the
generalized winding number. The original casts rays and counts how often they
cross the surface. On closed meshes both give the same answer. On meshes with
holes the original misclassifies some points, see below.

### MorphIt (original code)

This column runs the authors' code (github.com/HIRO-group/MorphIt-1, MIT
licence) unchanged in a subprocess. It uses the same working frame and the
same settings as the re-implementation, so the two can be compared directly.
The sources are not in this repository. Clone them once:

```powershell
git clone https://github.com/HIRO-group/MorphIt-1 approx_bench/third_party/MorphIt-1
```

Two of its dependencies are not in the EllipSDF environment, so they are
replaced inside the subprocess only:

- **`triangle_hash`.** This Cython extension is used by MorphIt's inside test.
  It is replaced by the NumPy port in `bridge/morphit_shims/triangle_hash.py`,
  which returns the same index pairs. `tools/approx_bench_test.py` checks this
  port.
- **`trimesh.Trimesh.contains`.** It needs `rtree` and is used only by the
  voxel initialization. It is answered with the winding number instead.

Comparison over 5 seeds, 25 spheres and 300 iterations. Values are Chamfer-L1
in % of the diagonal and volume IoU.

| Mesh | Preset | Re-implementation | Original code |
| --- | --- | --- | --- |
| T-Pose (closed) | B | 0.796 ± 0.026, 58.0 % | 0.796 ± 0.043, 58.0 % |
| T-Pose (closed) | V | 2.15 ± 0.09, 28.5 % | 2.10 ± 0.06, 28.1 % |
| Bunny (open) | B | 0.66 ± 0.03, 88.4 % | 0.86 ± 0.07, 85.3 % |
| Bunny (open) | V | 2.24 ± 0.08, 65.3 % | 2.31 ± 0.15, 64.6 % |

On closed meshes the two agree within the seed spread. On the open bunny the
original's ray-cast inside test classifies about 2.4 % of the points wrongly.
Its final prune then deletes on average 3.4 of the 25 spheres, because their
centres count as outside.

### Marching-Primitives

Source: Liu et al., *Marching-Primitives: Shape Abstraction from Signed
Distance Function*, CVPR 2023. Reference code:
github.com/ChirikjianLab/Marching-Primitives. Only a MATLAB version exists.

The port follows `MPS.m` line by line:

- **SDF grid.** The truncated SDF uses τ = 1.2 voxels. The object fills 80 %
  of the grid.
- **Marching.** Each round splits the voxels below a level into 26-connected
  regions. The level starts at the current minimum SDF and is lowered by a
  factor of 3/5 at a time, up to nine levels.
- **Region fit.** Each region gets one superquadric, fitted with EM-weighted
  least squares on the truncated radial distance.
- **Switching.** When the fit stagnates, axis-permuted and 45° dual candidates
  are tried.
- **Rejection.** A fit is rejected when more than 30 % of its interior lies
  outside the object.

Differences from the reference:

- MATLAB's `lsqnonlin` (trust-region-reflective, two iterations per call) is
  replaced by a bounded Levenberg–Marquardt with exact forward-mode Jacobians.
- The lower bound of the exponents is 0.05 instead of 0, for numerical
  stability.

MATLAB is not installed here, so the port could not be compared against the
original numerically.

The reference stops a region fit when the mean weighted cost drops below the
absolute tolerance 1e-6. Inside large compact regions, such as a box, the EM
weights are so small that this triggers after two iterations, while the
superquadric is still small. The object is then split into several parts.
**Absolute cost tolerance** is an advanced setting. 0 disables the early stop.

### Light-SQ

Source: Wang et al., *Light-SQ: Structure-aware Shape Abstraction with
Superquadrics for Generated Meshes*, SIGGRAPH Asia 2025. Code:
github.com/Tencent/Light-SQ (MIT), cloned to `third_party/Light-SQ`.

`methods/light_sq.py` ports the released pipeline `main_wo_coacd.py`, using
`SDFManager_wbrush`, `BayesEPSOptimizer` and `SuperQuadrics`. It builds on the
same fitting core as Marching-Primitives, with these differences:

- **Grow to the surface.** Convergence and switching are only tested once the
  active band contains outside voxels, so a superquadric keeps growing until
  it reaches the surface.
- **Variance floor.** σ² never falls below τ².
- **Regions.** Every 6-connected region is processed, largest first. Each
  starts at its deepest voxel, with the inscribed radius as its size.
- **Carving.** An accepted superquadric carves the SDF instead of deleting
  voxels.
- **Pruning by class.** Each superquadric is classed as main, connector or
  offcut, and thin ones are dropped (thresholds 0.5, 1.0 and 1.5 voxels).

Not released, and therefore not included:

- the structure-aware CoACD decomposition (the paper's block and regrow
  stages; available only as a Linux binary, and not finished)
- multiscale fitting

The released code calls the pipeline without them `MPS_Naive`.

The bound-constrained TRF solver is replaced by the shared Levenberg–Marquardt
solver.

**SDF.** The released default, "eps", is the surface dilated by one voxel and
rescaled to the object's size; it is made for closing generated meshes. "raw"
is the plain SDF.

Results with default settings (grid 100; Chamfer-L1 in % of the diagonal):

| Mesh | Light-SQ, eps | Light-SQ, raw | Marching-Primitives |
| --- | --- | --- | --- |
| Box 2×1×0.6 | 1 SQ, 0.60 %, IoU 91.8 % | **1 SQ, 0.044 %, IoU 99.3 %** | 13 SQ, 0.39 %, IoU 95.3 % |
| Bunny | 44 SQ, 0.84 %, IoU 87.4 % | 50 SQ, 0.76 %, IoU 89.7 % | 44 SQ, 0.22 %, IoU 95.9 % |
| T-Pose | 20 SQ, 0.70 %, IoU 62.6 % | 19 SQ, 0.39 %, IoU 78.4 % | 17 SQ, 0.24 %, IoU 85.8 % |

- **Eps variant.** The dilation inflates thin parts such as ears and arms.
- **Organic shapes.** Without the block stage, the first superquadric of an
  organic shape swallows most of the body (on the bunny: one near-ellipsoid
  over 100,000 voxels), and many small offcuts fill the rest.
- **Boxy shapes.** Here the released pipeline is clearly better than
  Marching-Primitives.

### EMS (hierarchical)

Source: Liu, Wu, Ruan, Chirikjian, *Robust and Accurate Superquadric Recovery:
a Probabilistic Approach*, CVPR 2022. Code:
github.com/bmlklwx/EMS-superquadric_fitting (MIT), cloned to
`third_party/EMS`.

EMS fits one superquadric to a point cloud with an outlier-aware EM and a
similarity switch. The hierarchical extension takes the outliers, splits them
into Euclidean clusters and fits each cluster again, up to a maximum depth
(default 3).

The mesh is sampled to a surface point cloud of 6,000 points, the size of the
authors' example clouds. As in their example script, the cloud is centred and
scaled so its largest coordinate is 10.

**Python core.** The core (`EMS_recovery.py`) runs unchanged in
`third_party/EMS/.venv` (numpy, scipy, numba). Three substitutions happen at
runtime; no repository file is edited:

- The visualization-only imports (mayavi, plyfile) are stubbed.
- `np.int` is aliased to `int`. NumPy removed it in 1.24.
- An initial point outside the solver bounds is moved inside. MATLAB's
  `lsqnonlin` in the reference does this itself; scipy raises instead. The
  adaptive upper bound can shrink below the current estimate.

**Hierarchical driver.** It is a port of the MATLAB `Hierarchical_EMS.m`
(`bridge/ems_run.py`). The Python repository only contains an unofficial test
script with other settings. `pcsegdist` is reproduced with a k-d tree and
connected components.

**Primitive count.** The count follows from depth and cluster limits and
cannot be set directly.

**Results.** It is very fast (about 1 s). With 9 superquadrics, Chamfer-L1 is
0.91 % with IoU 84 % on the bunny, and 1.47 % with IoU 55 % on the T-Pose. On
a box the first superquadric is the box. The deeper layers fit the edge points
again, because the rounded first superquadric misses them.

### PrimitiveAnything

Source: Ye et al., *PrimitiveAnything: Human-Crafted 3D Primitive Assembly
Generation with Auto-Regressive Transformer*, SIGGRAPH 2025. Code and weights
are GPL-3.0.

An autoregressive transformer, trained on human-made decompositions, emits
cuboids, elliptic cylinders and ellipsoids from a surface point cloud. It
runs with the original code and weights in its own environment
(`third_party/PrimitiveAnything/.venv`) through
`bridge/primitiveanything_run.py`.

The primitive count can only be capped. The model decides when to stop, at
most 144 primitives. ApproxBench supports cuboids and cylinders as primitive
types, with an exact inside test and tessellation, so these results are
measured like all others.

### SuperFit

Source: Ganeshan et al., *Residual Primitive Fitting of 3D Shapes with
SuperFrusta*, CVPR 2026 (github.com/BardOfCodes/superfit). The code is under
the Adobe Research License: non-commercial research only.

ResFit seeds primitives from a morphological shape decomposition, optimizes
them by gradient descent on the SDF, prunes them, and repeats on the part of
the shape that is still uncovered. The default primitive is the SuperFrustum
(size, roundness, dilation, taper, bulge, onion); superquadrics, cuboids and
SuperGeons are available as in the paper's ablations.

It runs with the original code in its own environment
(`third_party/superfit/.venv`: Python 3.12, torch 2.9.1 + CUDA 12.8, cubvh
built from `third_party/superfit_deps/cubvh`) through `bridge/superfit_run.py`.
kaolin is not installed: its only use, `FlexiCubes`, comes from the standalone
release (`third_party/superfit_deps/FlexiCubes`, Apache-2.0) through
`bridge/superfit_shims/kaolin`. `torch.compile` (the README's `--fastmode`) is
off by default because it needs Triton.

The primitive count cannot be set. Pruning keeps the assembly that maximizes
surface IoU − *parsimony* · N, so the **Parsimony weight** setting moves the
count (larger = fewer). The primitives are joined by a smooth union, which
ApproxBench cannot evaluate, so the result is the assembly SDF meshed with
FlexiCubes on a 256³ grid. The metrics measure that mesh. The primitive count
is reported separately, and each mesh vertex is coloured by the primitive with
the smallest SDF there.

## Metrics

All metrics are computed in the normalized frame. The evaluation view can
show them in % of the bounding-box diagonal, in normalized units, or in the
original mesh units.

- **Surface distances.** 200 000 area-uniform samples on each surface are
  projected exactly onto the other surface (Warp BVH queries), in both
  directions. From these come:
  - the mean distance in each direction and Chamfer-L1 (their mean)
  - Chamfer-L2 (mean squared distance) and RMS
  - the Hausdorff distance and the 95 % Hausdorff distance
  - the mean signed distance (+ where the approximation is too small)
  - normal consistency
  - the F-score at τ = 1 % of the diagonal
- **Primitive unions.** For a union of primitives, the surface is the
  tessellated union with the triangles hidden inside other primitives
  removed. Inner surfaces therefore do not count.
- **Volume.** These are Monte-Carlo estimates on 500 000 points in the joint
  bounding box:
  - IoU
  - the share of the input volume that is covered
  - the share of the approximation volume that lies outside the input
  - the volume ratio

  The input uses the generalized winding number, which also works for meshes
  that are not watertight. Primitives use their exact inside test.
- **Complexity.** The number of primitives; the parameters (sphere 4,
  ellipsoid 9, superquadric 11 floats); and the fit time, which includes each
  method's own preprocessing.

The sample counts and τ can be changed in the measure settings (gear button).

`tools/approx_bench_test.py` checks the geometry, the metrics and the methods
on shapes with known answers. For example, a sphere measured against itself
must give distance 0 and IoU 1, and a sphere 10 % too large must give distance
0.1 and IoU 0.751.

## Adding a method

Create a module in `approx_bench/methods/`. It is discovered automatically.

```python
import time
from .base import ApproxMethod, ApproxResult, Param, register
from ..core.primitives import PrimitiveSet

@register
class BoundingSphere(ApproxMethod):
    id = "bounding_sphere"
    name = "Bounding sphere"
    description = "One sphere around the object."
    color = (200, 80, 80)

    @classmethod
    def params(cls):
        return [Param("scale", "Scale", "float", 1.0, 0.1, 10.0)]

    def run(self, mesh, params, ctx):
        t0 = time.perf_counter()
        ctx.progress(0.5, "fitting")          # progress bar text
        ctx.check()                           # raises when the user pressed Stop
        r = 0.5 * mesh.diagonal * params["scale"]
        result = ApproxResult(primitives=PrimitiveSet.spheres([[0, 0, 0]], [r]),
                              fit_time=time.perf_counter() - t0)
        ctx.preview(result)                   # live preview (throttled)
        return result
```

The settings panel is built from `params()`. Settings with `advanced=True` go
into a collapsible section. `param_updates()` can change other settings when
one is edited (MorphIt uses it for its presets).

A method can return either a `PrimitiveSet` (sphere, ellipsoid or
superquadric union) or a triangle mesh (`ApproxResult(mesh=TriMesh(...))`).
The 3-D view, the metrics and the export then work without further changes.

A method whose code needs its own environment can run it in a subprocess, as
`methods/ellipsdf.py` does.

## Layout

```text
approx_bench/
  core/        mesh loading and normalization, Warp mesh queries, sampling, primitive unions
  methods/     plugin interface (base.py) and the methods
  bridge/      headless EllipSDF fit and original-MorphIt runner (subprocesses)
  third_party/ clone of the original MorphIt code (not committed)
  metrics/     metric definitions (definitions.py) and evaluation (evaluate.py)
  ui/          main window, method columns, settings panels, 3-D view, evaluation view
```
