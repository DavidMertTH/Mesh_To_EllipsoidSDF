"""app_settings.py — persistent *advanced* fitting / maintenance settings.

These are the detailed knobs that would clutter the main window: SuperFit
maintenance limits (how many ellipsoids merge / spawn / split per cycle), the
high-res local-fit resolution, the loss weights, the sampling budget, etc.

The values are stored as one flat ``{key: value}`` dict and persisted to
``app_settings.json`` next to this file.  Most keys are forwarded into
``OptimizationWorker``; global SDF/UI keys (for example sparse SDF and
thickness resolution) are consumed by the window before worker creation.

``SETTINGS_SPEC`` is a 3-level structure that drives the settings dialog UI:

    tab title → [ (group-box title, [field, ...]), ... ]

Each *field* is a tuple::

    (key, label, kind, minimum, maximum, step, decimals, default, tooltip)

with ``kind`` ``"bool"`` (→ QCheckBox), ``"int"`` (→ QSpinBox),
``"float"`` (→ QDoubleSpinBox), or ``"color"`` (→ colour picker).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

_FILE = Path(__file__).with_name("app_settings.json")


# ── The spec — single source of truth for the dialog AND the defaults ─────────
SETTINGS_SPEC = [
    ("Maintenance", [
        ("Regional population budget", [
            ("size_region_budget_enabled", "Limit ellipsoids per mesh region", "bool",
             0, 1, 1, 0, True,
             "Partition the mesh into coloured surface regions and enforce a\n"
             "size-dependent hard cap on spawn and split operations."),
            ("size_region_target_capacity", "Target ellipsoids per region", "int",
             2, 24, 1, 0, 6,
             "Controls the partition granularity. Lower values create more,\n"
             "smaller regions with tighter local population caps."),
            ("size_region_min_capacity", "Minimum per region", "int",
             1, 8, 1, 0, 2,
             "Minimum capacity reserved for every visible mesh region."),
            ("size_region_area_power", "Size weighting", "float",
             0.1, 1.0, 0.05, 2, 0.65,
             "How strongly region surface area controls its cap. Values below\n"
             "1 give small regions proportionally more capacity; 1 is linear."),
        ]),
        ("Merge", [
            ("merge_per_round", "Merges per cycle", "int", 0, 50, 1, 0, 3,
             "How many overlapping ellipsoid pairs may be fused into one per\n"
             "SuperFit maintenance cycle."),
            ("merge_tol", "Merge tolerance", "float", 0.0, 1.0, 0.01, 2, 0.12,
             "Allowed change of the union surface when fusing two ellipsoids.\n"
             "Higher = more aggressive merging."),
        ]),
        ("Spawn", [
            ("spawn_per_round", "Spawns per cycle", "int", 0, 50, 1, 0, 3,
             "How many 60%-of-local-thickness growth seeds may be spawned\n"
             "directly at under-represented regions per maintenance cycle."),
            ("spawn_fill_budget", "Fill the budget", "bool", 0, 1, 1, 0, False,
             "When fewer regions than 'Spawns per cycle' miss by more than the\n"
             "severity floor, spawn at the next-worst regions anyway, so the\n"
             "primitives grow to 'Max' instead of stalling. Without it the lion\n"
             "and mug test meshes stayed at ~155 of 200 primitives.\n"
             "8 meshes, 2 seeds (150 → 200 SQ, 5000 steps): alone −4 % Chamfer;\n"
             "with SuperFit every 150, 6 splits/spawns per cycle and densify\n"
             "until 60 %: −14 % Chamfer, −16 % Hausdorff-95, better on 16/16."),
        ]),
        ("Relocation", [
            ("relocate_at_cap", "Relocate at the cap", "bool", 0, 1, 1, 0, True,
             "Once the primitive count reaches 'Max', split and spawn stop, so a\n"
             "primitive the start put in the wrong place stays there (a 15-SQ\n"
             "bunny gets 14 primitives in the body and none in the ears).\n"
             "Relocation removes the primitive whose loss contribution is\n"
             "smallest and spawns it again in the worst uncovered region, and\n"
             "moves it back when the new place did not pay off.\n"
             "ApproxBench, 10 cases with 8-30 SQ at the cap, 3 seeds: -26 %\n"
             "Chamfer, -38 % Hausdorff-95, better on 10/10 (bunny 15: -31 %,\n"
             "giraffe 16: -51 %, fish 16: -46 %); 150 -> 200 SQ: -1 %, same time.\n"
             "Not used in rig (bone-aware) fits."),
            ("relocate_per_round", "Moves per cycle", "int", 1, 20, 1, 0, 2,
             "How many primitives may be relocated per SuperFit cycle."),
            ("relocate_gain_ratio", "Gain / cost ratio", "float", 1.0, 10.0, 0.1, 1, 2.0,
             "A primitive is moved only when the uncovered region's loss is at\n"
             "least this many times the loss its removal adds."),
            ("relocate_miss_fraction", "Miss depth (× thickness)", "float",
             0.1, 2.0, 0.05, 2, 0.5,
             "A surface point counts as uncovered when the primitive union lies\n"
             "deeper inside than this share of the local feature thickness."),
            ("relocate_min_age_rounds", "Check after (cycles)", "int", 1, 10, 1, 0, 2,
             "A moved primitive may grow for this many cycles; then it must cover\n"
             "at least what the removed one covered, without leaving a hole in\n"
             "the body, or the move is undone."),
        ]),
        ("Split", [
            ("split_per_round", "Splits per cycle", "int", 0, 50, 1, 0, 7,
             "How many oversized / bridging ellipsoids may be split per cycle."),
            ("split_size_factor", "Oversize factor", "float", 1.0, 3.0, 0.05, 2, 1.2,
             "An ellipsoid is considered oversized (split candidate) when it is\n"
             "this many times larger than the local target scale."),
            ("split_margin_vox", "Split margin (vox)", "float", 0.0, 5.0, 0.1, 1, 0.5,
             "Voxel margin used when separating the two halves of a split."),
            ("min_split_radius_vox", "Min split radius (vox)", "float", 0.5, 10.0, 0.5, 1, 2.0,
             "Ellipsoids smaller than this (in voxels) are never split."),
            ("bridge_min_outside", "Bridge min outside", "float", 0.0, 1.0, 0.05, 2, 0.1,
             "Minimum fraction of an ellipsoid that must stick outside the mesh\n"
             "for it to count as a 'bridge' worth splitting."),
        ]),
        ("Fuse (divide & conquer)", [
            ("fuse_per_round", "Fuses per cycle", "int", 0, 50, 1, 0, 2,
             "How many fuse operations the divide-and-conquer pass may do per cycle."),
            ("fuse_overlap_frac", "Fuse overlap fraction", "float", 0.0, 1.0, 0.05, 2, 0.9,
             "Required overlap fraction before two ellipsoids are fused."),
            ("fuse_samples", "Fuse samples", "int", 8, 512, 8, 0, 96,
             "Number of unit-ball sample points used to estimate fuse overlap."),
        ]),
        ("Pruning", [
            ("max_prune_fraction", "Max prune fraction / round", "float", 0.0, 0.5, 0.01, 2, 0.15,
             "At most this fraction of the population may be pruned per round\n"
             "(keeps training stable)."),
            ("degenerate_flat_ratio", "Degenerate flat ratio", "float", 0.0, 1.0, 0.01, 2, 0.12,
             "Hard-delete an ellipsoid that collapsed into a flat disk:\n"
             "min-axis / median-axis below this ratio."),
            ("degenerate_spike_ratio", "Degenerate spike ratio", "float", 1.0, 20.0, 0.5, 1, 8.0,
             "Maximum long-axis / median-axis ratio. Superquadrics above this\n"
             "are prioritised for splitting; other primitive types are deleted."),
        ]),
    ]),

    ("Local fit", [
        ("High-res region (SuperFit)", [
            ("region_radius_vox", "Region radius (vox)", "float", 1.0, 30.0, 0.5, 1, 6.0,
             "Base/minimum half-extent of a local-fit box, measured in global\n"
             "SDF voxels. The actual box may be larger for a split primitive\n"
             "and always includes a safety/blowup margin. All boxes use the\n"
             "same Region resolution, so a larger box has less spatial detail."),
            ("region_res", "Region resolution", "int", 32, 256, 16, 0, 128,
             "Voxel resolution of the fresh high-res SDF box used for local fit."),
            ("region_steps", "Region steps", "int", 100, 20000, 100, 0, 400,
              "Total Adam steps spent per region local fit."),
            ("region_dc_cycles", "Divide & conquer cycles", "int", 1, 10, 1, 0, 3,
             "Number of divide-and-conquer passes within one region fit."),
            ("local_steps", "Local steps", "int", 100, 10000, 100, 0, 400,
              "Minimum Adam steps for an isolated local fit."),
            ("local_lr", "Local learning rate", "float", 0.0001, 0.5, 0.0001, 4, 0.001,
              "Learning rate used while fitting a newly spawned region in isolation."),
            ("local_center_trust_radius_factor", "Center trust radius", "float",
             0.0, 4.0, 0.05, 2, 0.75,
             "Maximum cumulative centre movement during one local fit, as a\n"
             "fraction of the ellipsoid's starting mean radius. 0 disables it."),
            ("local_radii_trust_factor", "Radii trust factor", "float",
             1.0, 4.0, 0.05, 2, 1.5,
             "Maximum factor by which each radius may grow or shrink during\n"
             "one local fit (symmetric in log space)."),
        ]),
        ("Detail zones (thin features)", [
            ("detail_zones", "Detail zones", "bool", 0, 1, 1, 0, True,
             "Fit regions thinner than the SDF grid can resolve (fingers, toes)\n"
             "in their own finer grid, in parallel with the main fit. The main\n"
             "fit leaves these regions out; their primitives come only from the\n"
             "zone fits."),
            ("detail_zone_relative", "Zone threshold (share of thickness)", "float",
             0.0, 1.0, 0.01, 2, 0.24,
             "The thinnest regions of the mesh become detail zones: those whose\n"
             "local feature diameter is below this share of the mesh's median\n"
             "thickness (human: fingers and toes are below 0.24). Independent\n"
             "of the grid resolution. 0: use only the voxel threshold."),
            ("detail_zone_threshold_vox", "Zone threshold (vox)", "float",
             0.5, 4.0, 0.1, 1, 1.5,
             "Regions thinner than this many global SDF voxels also become\n"
             "detail zones (features the grid cannot resolve)."),
            ("detail_zone_budget", "Zone budget weight", "float",
             0.0, 4.0, 0.1, 2, 1.0,
             "Share of the primitive budget for the zones. Every region gets\n"
             "primitives in proportion to area / diameter^1.25; this weight\n"
             "scales the zones' share."),
            ("detail_zone_min_primitives", "Zone min. primitives", "int", 0, 200, 1, 0, 20,
             "A detail zone is only fitted when its share of the budget is at\n"
             "least this many primitives; otherwise the main fit covers that\n"
             "region and keeps the share. Hands with 9-13 primitives were 2-6x\n"
             "worse than no zone, with 16-32 primitives 2-4x better (4 figures).\n"
             "With 200 primitives a figure keeps its hand zones; with 100 or\n"
             "fewer it fits without zones. 0: every detected zone is fitted."),
            ("detail_zone_max_core_ratio", "Zone max. core thickness", "float",
             0.0, 50.0, 0.5, 1, 4.0,
             "A zone whose core box cuts through a body more than this many\n"
             "times thicker than its own features stays with the main fit\n"
             "(ratio = 2 x deepest point in the core / zone feature diameter).\n"
             "Hands, feet and toes: 1.8-2.6. A face on a head: 5.6-15; there the\n"
             "seam runs across the skull, and the zone was no better than the\n"
             "main fit (SMPL-X, 2026-12-14) while costing the body 39 SQ.\n"
             "0: no limit."),
            ("detail_zone_voxels_per_feature", "Zone voxels per feature", "float",
             2.0, 24.0, 1.0, 1, 8.0,
             "Zone grid resolution: a zone's median feature diameter spans this\n"
             "many voxels (at least the global grid n)."),
            ("detail_zone_max_grid", "Zone max grid n", "int", 64, 512, 16, 0, 320,
             "Upper bound for a zone's grid resolution."),
            ("detail_zone_processes", "Fit zones in parallel processes", "bool",
             0, 1, 1, 0, True,
             "Run every zone in its own process at the same time as the main\n"
             "fit. Off: zones are fitted one after another after the main fit."),
            ("detail_zone_morph_poses", "Use zones in morph poses", "bool",
             0, 1, 1, 0, True,
             "Morph-pose fits refit the zone primitives (fingers, toes) on\n"
             "their own fine grid, following the hand or foot, and the rest\n"
             "with the zones carved out, like the base fit. Needs a base fit\n"
             "with detail zones; each pose takes longer."),
            ("detail_zone_reuse_unchanged", "Reuse unchanged zones", "bool",
             0, 1, 1, 0, True,
             "Morph poses: when a zone's own joints (wrist and fingers, ankle\n"
             "and toes) did not move against an already fitted pose, copy that\n"
             "zone fit instead of refitting it; the same for its seam when the\n"
             "primitives next to it did not move either. Exact for skinned\n"
             "targets; a single-joint sweep then refits only the zones it moves."),
        ]),
        ("Detail-zone seams", [
            ("detail_zone_seams", "Seam handling", "bool", 0, 1, 1, 0, True,
             "Everything that joins a detail zone to the main fit at its seam\n"
             "(wrist, ball of the foot). Off: minimal zone crop (10 % of the\n"
             "zone), no free band for the main fit at the cut, open cropped\n"
             "zone target, and no seam refit, neither after the base fit nor\n"
             "in morph poses (so no frozen seam primitives and no copied\n"
             "seams). The settings below only apply while this is on.\n"
             "Crop and target changes take effect with the next base fit."),
            ("detail_zone_pad_vox", "Zone overlap (vox)", "float",
             0.0, 12.0, 0.5, 1, 4.0,
             "How far each zone's fit reaches past its core into the main\n"
             "fit, in global SDF voxels (at least 10 % of the zone size).\n"
             "Both fits round off before their cut; a short overlap leaves a\n"
             "waist at the seam (wrist), 4 voxels close it. Zones on a thick\n"
             "body (an ear on a head) keep 2 voxels."),
            ("detail_zone_closed_target", "Closed zone target", "bool",
             0, 1, 1, 0, True,
             "Fit each zone to the mesh around it clipped by its crop box.\n"
             "Off: fit the open cropped mesh, whose distance field is wrong\n"
             "near the cut and leaves a lumpy stub at the seam."),
            ("detail_zone_stitch_steps", "Seam refit steps", "int",
             0, 3000, 50, 0, 300,
             "After merging, refit only the primitives at each seam between a\n"
             "zone and the main fit against the exact mesh distance (everything\n"
             "else frozen). Removes steps and bulges at the seams; about 1-2 s\n"
             "per seam on the GPU. 0 turns it off. Ellipsoids and\n"
             "superquadrics only."),
            ("detail_zone_morph_stitch_steps", "Seam refit steps (morph poses)", "int",
             0, 3000, 25, 0, 100,
             "Seam refit steps per morph pose. Each pose starts from the stitched\n"
             "seams of the most similar fitted pose, so fewer steps than after\n"
             "the base fit suffice. All seams of a pose are solved together.\n"
             "0 turns the morph-pose seam refit off."),
            ("zone_intrusion_weight", "Zone intrusion penalty", "float",
             0.0, 20.0, 0.25, 2, 2.0,
             "Keep main-fit primitives out of the detail zones (hand, foot):\n"
             "26 points on every primitive's surface are tested against each\n"
             "zone core; reaching deeper than the free seam band is penalised.\n"
             "At a joint on the cut (wrist) the band ends at the joint, so a\n"
             "forearm primitive cannot run into the hand. Acts in the base fit\n"
             "and in the morph-pose fits. 0 disables it."),
        ]),
        ("Final result", [
            ("use_best_validation_result", "Use best validation result", "bool",
             0, 1, 1, 0, True,
             "Restore the checkpoint with the lowest validation loss when the\n"
             "fit finishes. Disable this to keep the final optimiser state,\n"
             "including changes made by the last local fit."),
            ("validation_patience", "Early stop after", "int", 0, 200, 1, 0, 12,
             "Stop the fit early when the validation loss has not improved for\n"
             "this many validation checks in a row (one check every 100 steps,\n"
             "counted only after growth and shape unlocks have ended).\n"
             "0: no early stop, the fit always runs all its steps."),
        ]),
    ]),

    ("Pose refit", [
        ("Live preview and size changes", [
            ("pose_fit_live_preview", "Live pose-fitting preview", "bool",
             0, 1, 1, 0, True,
             "Show intermediate ellipsoids during pose fitting, including Unity\n"
             "pose batches. Disable for faster batch processing."),
            ("pose_fit_color_changes", "Color size changes", "bool",
             0, 1, 1, 0, True,
             "Color ellipsoids by their volume change relative to the base\n"
             "configuration, during fitting and when viewing fitted poses."),
            ("pose_fit_size_tolerance_pct", "Neutral volume tolerance (%)", "float",
             0.0, 100.0, 0.1, 1, 1.0,
             "Volume changes within this percentage of the base volume stay\n"
             "neutral. Position and rotation changes do not affect the color."),
            ("pose_fit_color_span_pct", "Color transition span (%)", "float",
             0.1, 1000.0, 1.0, 1, 25.0,
             "Outside the neutral tolerance, blend toward the growing/shrinking\n"
             "color over this additional percentage of base volume change.\n"
             "Larger values produce a more gradual color transition."),
            ("pose_fit_growth_color", "Growing", "color",
             0, 0, 0, 0, "#ef7d32", "Larger volume than the base configuration."),
            ("pose_fit_shrink_color", "Shrinking", "color",
             0, 0, 0, 0, "#398de3", "Smaller volume than the base configuration."),
            ("pose_fit_neutral_color", "Unchanged", "color",
             0, 0, 0, 0, "#a0a7b4", "Within the neutral volume tolerance."),
        ]),
        ("Allowed changes after the base fit", [
            ("pose_fit_position", "Refit position", "bool", 0, 1, 1, 0, True,
             "Allow primitive positions to be refined during native pose fitting\n"
             "and /fit-pose.\n"
             "With bone-local fitting, locked primitives still follow their\n"
             "bones. The initial base fit is unaffected."),
            ("pose_fit_rotation", "Refit rotation", "bool", 0, 1, 1, 0, True,
             "Allow primitive rotations to be refined during native pose fitting\n"
             "and /fit-pose.\n"
             "With bone-local fitting, locked primitives still rotate with\n"
             "their bones. The initial base fit is unaffected."),
            ("pose_fit_scale", "Refit scale", "bool", 0, 1, 1, 0, True,
             "Allow primitive radii (scale) to change during subsequent\n"
             "native pose fitting and /fit-pose operations. Shape exponents and bend\n"
             "remain controlled separately; the base fit is unaffected."),
            ("pose_fit_exponents", "Refit exponents", "bool", 0, 1, 1, 0, True,
             "Allow superquadric shape exponents to be refined during native\n"
             "pose fitting and /fit-pose. Disable to keep each primitive's\n"
             "fitted base exponents. This is independent of scale; the initial\n"
             "base fit and the shape panel's exponent mode are unaffected."),
        ]),
        ("Consistency", [
            ("pose_fit_neutral_reference", "Neutral reference fit", "bool", 0, 1, 1, 0, True,
             "Before the morph poses, refit the base pose with the pose-fit\n"
             "pipeline and start unchanged primitives from that result instead\n"
             "of the raw base fit. The base fit optimises a different objective\n"
             "(its own sampling, local fits, zone crops); without this every\n"
             "pose re-converges from it and carries a slightly different\n"
             "'correction' for primitives that did not move. The neutral key of\n"
             "a sweep stays exactly the base. Costs one extra pose fit."),
        ]),
        ("Trust region", [
            ("parameter_radii_trust_factor", "Radii trust factor", "float",
             0.0, 20.0, 0.25, 2, 6.0,
             "How far a pose fit may change each radius: at most this factor\n"
             "smaller or larger than the seed pose, and than the base fit.\n"
             "6 = a radius may shrink to ~17 % of the base (the old fixed value\n"
             "2.5 allowed only 40 %). Larger values let long primitives retract\n"
             "at bent joints instead of turning pointy, but neighbouring poses\n"
             "may differ more.\n"
             "0 (or any value ≤ 1) = no limit. To keep radii fixed, turn off\n"
             "'Refit scale'. Native pose fitting and /fit-pose; the base fit is\n"
             "unaffected."),
            ("parameter_center_trust_radius_factor", "Center trust radius", "float",
             0.0, 10.0, 0.25, 2, 1.75,
             "How far a pose fit may move each centre: at most this many times\n"
             "the primitive's largest radius away from the seed pose, and from\n"
             "the base fit. Only used when 'Refit position' is on.\n"
             "0 = no limit. Native pose fitting and /fit-pose; the base fit is\n"
             "unaffected."),
        ]),
        ("Direct joint-function fit", [
            ("direct_fit_position", "Move centres", "bool", 0, 1, 1, 0, True,
             "Let the joint functions of the direct fit also move primitive\n"
             "centres (bone-local), not only radii, rotation and exponents.\n"
             "Independent of 'Refit position', which only governs the per-pose\n"
             "fits of the morph-key method. In the direct fit all poses share\n"
             "one smooth function, so free centres do not add pose-to-pose\n"
             "noise: on random poses and clips they lowered the error by\n"
             "~5-6 %, with 1000 random poses by ~7-8 %. The bind pose is\n"
             "unchanged either way."),
            ("direct_fit_ignore_buried", "Ignore buried skin", "bool", 0, 1, 1, 0, True,
             "In strongly bent knees, hips and elbows the skinning pushes\n"
             "the skin of the inner fold into the neighbouring body part.\n"
             "Those samples ask for a surface inside the body and fight the\n"
             "outer skin next to them, so the primitives there get squashed\n"
             "or pointy. On: such samples are left out of the fit, its live\n"
             "errors and the Pose Error panel (visible skin only; the panel\n"
             "shows how much it left out), and points where two body\n"
             "parts overlap count as inside (winding-number sign). On the\n"
             "T-Pose rig this lowered the error on visible skin by ~26 %\n"
             "(knee ~32 %, hip ~21 %). Sampling takes about twice as long."),
            ("direct_fit_fast", "Fast GPU path", "bool", 0, 1, 1, 0, True,
             "Run the direct fit with fused GPU kernels: only each sample's\n"
             "nearest primitive is differentiated, the training step is\n"
             "replayed as a CUDA graph, and the skinned mesh is sampled for\n"
             "16 poses at once. Same loss and quality; on the T-Pose rig a\n"
             "whole fit took ~12 s instead of ~2 min. Repeated runs differ\n"
             "slightly (GPU atomics), like a different seed.\n"
             "Off: the plain torch path (bit-reproducible). CUDA only."),
            ("direct_fit_motion", "Motion penalty (×1e-4)", "float", 0.0, 100.0, 0.5, 1, 3.0,
             "Keeps mostly hidden primitives calm in motion. A primitive that is\n"
             "largely covered by others gets fit samples only on its small\n"
             "visible part, so without this it may turn and reshape as a whole\n"
             "(a pelvis core turning ~30° with one leg). Penalises each\n"
             "primitive's surface motion (size × delta), scaled by how hidden\n"
             "it is in the training samples. SMPL-X female, 258 SQ: 3 =\n"
             "rotation of the pelvis core 24° -> 12°, primitives turning more\n"
             "than 45° 28 -> 8, error +2 %; 10 = 8° / 2, error +3 %.\n"
             "0 = off (the fits before 2026-12-07)."),
            ("direct_fit_mirror", "Mirror tie", "float", 0.0, 100.0, 0.5, 1, 1.0,
             "Keeps left/right twins mirror images of each other on a mirror-\n"
             "symmetric mesh. Half of the training poses are the mirror images\n"
             "of the other half, the bind refit of the motion split keeps the\n"
             "twins (and the midline primitives) exactly symmetric, and this\n"
             "weight ties the twins' joint functions: a twin in a pose must\n"
             "match the mirror image of its partner in the mirrored pose.\n"
             "Without it the SMPL-X twins drifted up to 0.86x their smallest\n"
             "radius apart. 0 = off (the fits before 2026-12-14)."),
            ("direct_fit_exponent_trust", "Exponent trust factor", "float", 0.0, 4.0, 0.05, 2, 1.25,
             "How far the joint functions may change a superquadric's shape\n"
             "exponents in a pose: at most ×/÷ this factor of the bind value.\n"
             "With free exponents an end that pokes out of the skin (an\n"
             "upper-arm SQ through the shoulder when the arm moves) turns\n"
             "into a thin point the fit samples barely meet, instead of being\n"
             "pulled back. T-Pose rig, 3 seeds: free = 0.072 % error, worst\n"
             "protrusion per pose 40 mm; 1.25 = 0.065 %, 26 mm; 1.1 = 0.066 %,\n"
             "24 mm. 0 or 1 = free (the fits before 2026-12-14)."),
            ("direct_fit_tip_weight", "Tip samples", "float", 0.0, 10.0, 0.5, 1, 1.0,
             "Catches primitive ends far outside the skin. The fit samples lie\n"
             "in a band of a few voxels around the skin; every 250 steps the\n"
             "axis ends of all primitives in all training poses are checked\n"
             "against the skinned mesh, and those outside become extra\n"
             "samples that the primitive must not cover. With exponent trust\n"
             "1.25: worst protrusion max 54 -> 46 mm, poses with an end more\n"
             "than 40 mm out 10 -> 4 %, same error; training ~20 s longer.\n"
             "3 was worse than 1. 0 = off."),
        ]),
    ]),

    ("Loss", [
        ("Surface & penalties", [
            ("surface_weight", "Surface weight", "float", 0.0, 20.0, 0.5, 1, 4.0,
             "Extra weight on samples near the zero level set (the surface)."),
            ("surface_sigma_vox", "Surface sigma (vox)", "float", 0.2, 10.0, 0.1, 1, 1.5,
             "Width (in voxels) of the surface-emphasis Gaussian."),
            ("normal_loss_weight", "Normal loss weight", "float", 0.0, 10.0, 0.1, 1, 1.0,
             "Match approximation normals to mesh normals near the surface.\n"
             "0 disables the normal loss."),
            ("normal_band_vox", "Normal band (vox)", "float", 0.5, 6.0, 0.25, 2, 2.0,
             "Half-width of the target-SDF band used for normal matching."),
            ("normal_warmup_frac", "Normal warm-up", "float", 0.0, 1.0, 0.05, 2, 0.20,
             "Fraction of training used for SDF placement before normal matching starts."),
            ("normal_ramp_frac", "Normal ramp", "float", 0.0, 1.0, 0.05, 2, 0.20,
             "Fraction of training over which the normal-loss weight reaches full strength."),
            ("miss_penalty_weight", "Miss penalty", "float", 0.0, 30.0, 0.5, 1, 3.0,
             "Penalty when the target is inside the mesh but the ellipsoids miss it."),
            ("outside_penalty_weight", "Protrusion penalty", "float", 0.0, 50.0, 0.5, 1, 14.0,
             "Quadratic per-location penalty when an ellipsoid bulges out past the true surface."),
            ("containment_weight", "Containment weight", "float", 0.0, 30.0, 0.5, 1, 6.0,
             "Pull an ellipsoid whose centre drifts outside the mesh back inside."),
            ("flat_weight", "Flatness penalty", "float", 0.0, 10.0, 0.1, 2, 0.5,
             "Penalise ellipsoids collapsing into flat disks (needles stay free)."),
            ("flat_min_ratio", "Flatness min ratio", "float", 0.0, 1.0, 0.05, 2, 0.35,
             "Min allowed min-axis / median-axis ratio before the flatness penalty bites."),
            ("elongation_weight", "Elongation penalty", "float", 0.0, 10.0, 0.1, 2, 1.0,
             "Penalise needles: the longest semi-axis growing past 'Max elongation\n"
             "ratio' times the median one. Acts throughout the base fit, the local\n"
             "fits and the pose fits (unlike 'Degenerate spike ratio', which only\n"
             "splits during growth); the seam refit may not exceed the ratio\n"
             "either. Capsules are exempt. 0 disables it."),
            ("elongation_max_ratio", "Max elongation ratio", "float", 1.5, 20.0, 0.5, 1, 8.0,
             "Longest / median semi-axis that is still free of the elongation\n"
             "penalty. Finger and toe primitives reach about 7-8."),
            ("surface_probe_weight", "Primitive-surface samples", "float", 0.0, 20.0, 0.25, 2, 0.0,
             "Extra samples on every primitive's own surface (26 points: axis\n"
             "tips, edges, corners). A point outside the mesh is a protrusion of\n"
             "the union, so tips and needles that the samples around the mesh\n"
             "rarely hit are pulled back. Acts in the base, zone, local and pose\n"
             "fits. 0 disables it."),
            ("surface_probe_tol_vox", "Primitive-surface tolerance (vox)", "float", 0.0, 4.0, 0.25, 2, 0.5,
             "How far (in voxels) a primitive's surface may stick out of the mesh\n"
             "before the primitive-surface samples penalise it."),
        ]),
        ("Thin features", [
            ("thin_loss_weight", "Thin loss weight", "float", 0.0, 10.0, 0.1, 1, 1.0,
             "Additional inverse-thickness loss boost, applied on top of the\n"
             "sampling distribution. Set to 0 for sampling-only emphasis."),
            ("thin_max_factor", "Thin max factor", "float", 1.0, 20.0, 0.5, 1, 6.0,
             "Cap on the thin-feature loss boost."),
        ]),
        ("Under-representation", [
            ("underrep_rel_threshold", "Detection threshold", "float", 0.05, 2.0, 0.05, 2, 0.6,
             "Relative miss (gap / local thickness) a region must reach to count\n"
             "as under-represented (drives spawn/split + the overlay).\n"
             "Lower = more sensitive (flags smaller gaps), higher = only gross misses."),
            ("underrep_min_gap_vox", "Min gap (vox)", "float", 0.0, 3.0, 0.1, 1, 0.5,
             "Absolute miss floor in voxels — kills sub-voxel surface noise.\n"
             "Lower = more sensitive."),
            ("underrep_min_thickness_vox", "Min feature thickness (vox)", "float", 0.0, 12.0, 0.5, 1, 4.0,
             "Floor (in voxels) on the local feature thickness used as the\n"
             "relative-miss scale.  Thin structures (fingers) below the grid\n"
             "resolution otherwise inflate the relative error without bound, so\n"
             "spawn fires endlessly and carpets them with tiny spheres.  Higher =\n"
             "fewer tiny ellipsoids on thin features; 0 = old (unbounded) behaviour."),
        ]),
    ]),

    ("Sampling", [
        ("SDF target", [
            ("use_sparse_sdf", "Use sparse SDF samples", "bool", 0, 1, 1, 0, True,
             "Train the optimiser on sparse surface-focused SDF samples.\n"
             "Disable to use the full dense SDF grid for the loss."),
            ("thickness_max_resolution", "Thickness max resolution", "int", 0, 512, 16, 0, 128,
             "Compute the expensive local-thickness field at at most this\n"
             "longest-axis resolution and upsample it to the SDF grid.\n"
             "0 = full-resolution thickness."),
        ]),
        ("Batch sampling", [
            ("sample_budget", "Sample budget (voxels)", "int", 64, 262144, 64, 0, 4096,
             "Voxels sampled per optimisation step — resolution-independent cost."),
            ("surface_band_vox", "Surface band (vox)", "float", 0.5, 10.0, 0.5, 1, 3.0,
             "Half-width (in voxels) of the surface band for importance sampling."),
            ("surface_fraction", "Surface fraction", "float", 0.0, 1.0, 0.05, 2, 0.75,
             "Fraction of each batch drawn from the surface band."),
            ("thickness_sampling_power", "Thickness sampling power", "float",
             0.0, 2.0, 0.10, 2, 1.00,
             "Continuously weight surface sampling by local feature thickness.\n"
             "0 = area-uniform, 1 = probability proportional to 1 / thickness,\n"
             "2 = stronger 1 / thickness² weighting. There is no thin/thick split.\n"
             "Thin loss weight can independently add further emphasis."),
            ("coverage_sample_size", "Coverage sample size", "int", 1000, 100000, 1000, 0, 20000,
             "Number of samples used to estimate coverage / under-representation."),
        ]),
    ]),

    ("Advanced", [
        ("Learning-rate multipliers", [
            ("lr_mult_centers", "LR × position", "float", 0.0, 10.0, 0.5, 1, 1.0,
             "Per-group learning-rate multiplier for primitive centres."),
            ("lr_mult_radii", "LR × radii", "float", 0.0, 10.0, 0.5, 1, 2.0,
             "Per-group learning-rate multiplier for the (log-space) radii."),
            ("lr_mult_rot", "LR × rotation", "float", 0.0, 10.0, 0.5, 1, 1.0,
             "Per-group learning-rate multiplier for the rotations."),
            ("sq_eps_lr_mult", "LR × SQ exponents", "float", 0.0, 10.0, 0.05, 2, 0.25,
             "Per-group learning-rate multiplier for the superquadric shape\n"
             "exponents (ε1, ε2). Only used for superquadric fits.\n"
             "Lower = exponents change more slowly; 0 freezes them."),
            ("center_step_radius_frac", "Center step radius frac", "float", 0.0, 2.0, 0.05, 2, 0.5,
             "Limit one centre update to this fraction of the ellipsoid's\n"
             "mean radius. 0 disables the limiter."),
            ("center_step_min_vox", "Center step min (vox)", "float", 0.0, 5.0, 0.05, 2, 0.25,
             "Minimum allowed centre movement per Adam step, in voxels."),
            ("center_step_max_vox", "Center step max (vox)", "float", 0.1, 20.0, 0.1, 1, 4.0,
             "Maximum allowed centre movement per Adam step, in voxels."),
        ]),
        ("Superquadric distance", [
            ("sq_fast_union", "Fast union (winner-only backward)", "bool", 0, 1, 1, 0, True,
             "Find the nearest superquadric per sample without recording it for\n"
             "autodiff, then differentiate only that primitive. Same values and\n"
             "gradients as the full scan, but faster. Straight SQs also skip\n"
             "primitives that cannot be the nearest one (cheap distance bound)."),
            ("sq_distance_refine_steps", "Distance refinement steps", "int", 0, 4, 1, 0, 0,
             "Foot-point steps that move the gradient-based SQ distance towards\n"
             "the exact Euclidean distance (straight SQs only; bent SQs are not\n"
             "convex). 0 = gradient-based estimate (β − 1)/|∇β| as before.\n"
             "Only the off-surface distance values in the loss change, not the\n"
             "surface. Costs about 3 % fit time; in tests the fitted surface\n"
             "did not get measurably better."),
        ]),
        ("Symmetry", [
            ("symmetry_every", "Symmetry every (steps)", "int", 1, 1000, 10, 0, 100,
             "Re-project onto the mirror plane every N steps (when symmetry is on)."),
        ]),
        ("Bone-awareness", [
            ("bone_motion_weight", "Motion drift weight", "float", 0.0, 50.0, 0.25, 2, 1.0,
             "Bone-aware base fit: penalise primitive surface that would drift\n"
             "off the skin when the joints bend. Each primitive later follows\n"
             "its bones rigidly; where it covers skin driven by other bones (a\n"
             "forearm primitive reaching past the elbow, a thigh primitive above\n"
             "the hip) it pokes out in bent poses. 0 disables the penalty."),
            ("bone_motion_surface", "Shape drift vs. posed skin", "bool",
             0, 1, 1, 0, True,
             "On: measure drift as the rigidly posed primitive surface against\n"
             "the posed skin. Only poke-out and visible gaps count; a surface\n"
             "point buried d deep in the body may move d before it shows, and\n"
             "sliding along the skin is free. Primitives can then overlap at\n"
             "joints, which keeps the base fit smooth.\n"
             "Off: the earlier material drift |rigid point - skinned point|,\n"
             "which also penalises hidden overlaps."),
            ("bone_motion_tol_vox", "Motion drift tolerance (vox)", "float",
             0.0, 20.0, 0.25, 2, 1.0,
             "Drift (per test pose) that is free, in voxels. Near a joint's\n"
             "pivot the drift is small anyway, so rounded ends at a joint stay\n"
             "allowed."),
            ("bone_motion_split_vox", "Joint split threshold (vox)", "float",
             0.0, 50.0, 0.5, 1, 2.0,
             "Split a primitive at a mobile joint it straddles when the mean\n"
             "drift of its worst surface point exceeds this many voxels, and\n"
             "refuse merges that would rebuild such a primitive. 0 disables."),
            ("bone_motion_split_overlap", "Joint split overlap", "float",
             0.0, 2.0, 0.1, 2, 0.5,
             "The two halves of a joint split reach this many cross-section\n"
             "radii past the cut, so they overlap inside the joint instead of\n"
             "meeting tip to tip (a pinch in the surface). 0 = tile exactly."),
            ("bone_motion_end_factor", "Motion drift weight at the end", "float",
             0.0, 1.0, 0.05, 2, 0.0,
             "Share of the drift weight left for the final refinement. The full\n"
             "weight lays the primitives out per bone (joint splits, no merges\n"
             "across joints); a lower end weight then lets neighbouring ends\n"
             "overlap again near the skin, which smooths the joint seams of the\n"
             "base fit. Joint splits and merge vetoes stay on. 0 (default)\n"
             "measured best for the base pose and, after the joint functions,\n"
             "for posed clips too; 1 = constant weight (earlier behaviour)."),
            ("bone_motion_fade_start", "Motion drift fade start", "float",
             0.0, 1.0, 0.05, 2, 0.75,
             "Share of the fit steps after which the drift weight fades (over\n"
             "10 % of the steps) to its end value. 0.75 = end of the default\n"
             "densify window, when splits and merges stop."),
            ("bone_motion_poses", "Motion test poses", "int", 1, 256, 4, 0, 24,
             "Random multi-axis poses inside the joint limits used to measure\n"
             "drift. More poses = smoother estimate, slightly slower steps."),
        ]),
    ]),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _iter_fields():
    for _tab, groups in SETTINGS_SPEC:
        for _grp, fields in groups:
            for f in fields:
                yield f


def defaults() -> dict:
    """The default value for every setting key."""
    return {f[0]: f[7] for f in _iter_fields()}


def load() -> dict:
    """Current settings — defaults overlaid with any persisted values."""
    values = defaults()
    try:
        data = json.loads(_FILE.read_text(encoding="utf-8"))
    except Exception:
        return values
    if isinstance(data, dict):
        migrated = False
        # Older settings files predate selectable final-checkpoint restore.
        # Persist the historical behaviour explicitly so reopening the dialog
        # exposes the enabled checkbox without changing existing fits.
        if "use_best_validation_result" not in data:
            data["use_best_validation_result"] = values[
                "use_best_validation_result"]
            migrated = True
        # The short-lived ``thin_surface_fraction`` setting used a binary
        # thin/regular quota.  Its numeric value now migrates to the continuous
        # inverse-thickness power so an explicit 1.0 becomes exactly 1/t.  The
        # older bias mapped 1.0 to a 30 % quota, so retain that approximate
        # strength as power 0.3 for legacy configurations.
        if "thickness_sampling_power" not in data:
            try:
                if "thin_surface_fraction" in data:
                    legacy = float(data["thin_surface_fraction"])
                elif "thin_sample_bias" in data:
                    legacy = 0.3 * float(data["thin_sample_bias"])
                else:
                    legacy = values["thickness_sampling_power"]
                if not math.isfinite(legacy):
                    raise ValueError("non-finite thickness sampling setting")
                data["thickness_sampling_power"] = max(
                    0.0, min(2.0, legacy))
            except (TypeError, ValueError):
                data["thickness_sampling_power"] = values[
                    "thickness_sampling_power"]
            migrated = migrated or bool(
                "thin_surface_fraction" in data or "thin_sample_bias" in data)
        # The midpoint-counting bone penalty was replaced by the motion-drift
        # term (bone_motion_*); its knobs have no meaning any more.
        for legacy_key in ("thin_surface_fraction", "thin_sample_bias",
                           "bone_span_weight", "bone_span_tol", "bone_span_soft"):
            if legacy_key in data:
                del data[legacy_key]
                migrated = True
        try:
            sampling_power = float(data["thickness_sampling_power"])
            if not math.isfinite(sampling_power):
                raise ValueError("non-finite thickness_sampling_power")
            sampling_power = max(0.0, min(2.0, sampling_power))
        except (KeyError, TypeError, ValueError):
            sampling_power = values["thickness_sampling_power"]
        if data.get("thickness_sampling_power") != sampling_power:
            data["thickness_sampling_power"] = sampling_power
            migrated = True
        for key in values:
            if key in data:
                values[key] = data[key]
        if migrated:
            try:
                _FILE.write_text(json.dumps(data, indent=2, sort_keys=True),
                                 encoding="utf-8")
            except Exception:
                pass
    return values


def save(values: dict) -> None:
    """Persist the given settings dict to disk (best effort)."""
    try:
        _FILE.write_text(json.dumps(values, indent=2, sort_keys=True),
                         encoding="utf-8")
    except Exception:
        pass


# ── Right-hand options panel (the basic controls) ─────────────────────────────
# Persisted separately from the advanced dialog settings: a free-form
# {key: value} dict of the main window's option widgets (margin, ellipsoid
# counts, SuperFit toggles, learning rate, …) so they survive across sessions.
_PANEL_FILE = Path(__file__).with_name("panel_settings.json")
PANEL_SETTINGS_SCHEMA_VERSION = 3


def _migrate_panel(data: dict) -> tuple[dict, bool]:
    """Apply conservative one-time migrations to persisted panel values."""
    try:
        version = int(data.get("schema_version", 0))
    except (TypeError, ValueError):
        version = 0
    changed = False

    if version < 2:
        shapes = data.get("shapes")
        if isinstance(shapes, dict):
            for shape_id in ("superquadric", "bent_superquadric"):
                state = shapes.get(shape_id)
                if not isinstance(state, dict):
                    continue
                try:
                    legacy_defaults = (
                        float(state.get("eps1")) == 0.6
                        and float(state.get("eps2")) == 0.6
                        and int(state.get("eps_warmup")) == 20
                    )
                except (TypeError, ValueError):
                    legacy_defaults = False
                if legacy_defaults:
                    state["eps1"] = 1.0
                    state["eps2"] = 1.0
                    state["eps_warmup"] = 5
                    changed = True
        data["schema_version"] = 2
        changed = True

    if version < 3:
        shared = data.get("shared")
        if isinstance(shared, dict):
            if "blowup_fraction" not in shared and "blowup" in shared:
                try:
                    # Preserve the former slider's relative position:
                    # +/-10 vox (old full range) becomes +/-25% local diameter.
                    old = float(shared["blowup"])
                    shared["blowup_fraction"] = (
                        max(-1.0, min(1.0, old / 10.0)) * 0.25)
                except (TypeError, ValueError):
                    shared["blowup_fraction"] = 0.0
                changed = True
            if "blowup" in shared:
                del shared["blowup"]
                changed = True
        data["schema_version"] = 3
        changed = True

    return data, changed


def load_panel() -> dict:
    """The persisted options-panel values (empty dict if none saved yet)."""
    try:
        data = json.loads(_PANEL_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    data, changed = _migrate_panel(data)
    if changed:
        save_panel(data)
    return data


def save_panel(values: dict) -> None:
    """Persist the options-panel values to disk (best effort)."""
    try:
        payload = dict(values)
        payload["schema_version"] = PANEL_SETTINGS_SCHEMA_VERSION
        _PANEL_FILE.write_text(json.dumps(payload, indent=2, sort_keys=True),
                               encoding="utf-8")
    except Exception:
        pass
