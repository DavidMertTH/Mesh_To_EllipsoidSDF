# DPC paper (SIGGRAPH / ACM TOG draft)

"Dynamic Primitive Compositions: Posable Superquadric Distance Fields for Animated Characters"

Storyline (restructured 07.12.2026): the paper is about posable compositions, i.e. primitives that follow the skeleton and change with the pose, and the finding that joint functions fitted directly to the skinned mesh beat morph targets (training target > model). Collision detection is the use case (Sec. 7). The pre-restructure sources and PDF are in `backup/tex_2026-12-07_before_restructure/`.

Condensed 07.12.2026 to 10 pages of body text (11 pages with references). Everything that was cut moved verbatim into the supplement `tex/supplement.tex` (Supplement A–E, 9 pages). The 21-page version is in `backup/tex_2026-12-07_restructured_21p/`.

## Build

```bash
cd tex && ./build.sh        # latexmk + BibTeX (MiKTeX): tex/build/paper.pdf, then tex/build/supplement.pdf
```

Layout: `acmart` with `acmtog,nonacm`. **For submission**, switch to the venue options and anonymize: `\documentclass[acmtog,anonymous,review]{acmart}`. Also remove "concurrent work, anonymized" only if the cloth paper is published by then, and add CCS concepts and keywords.

## Structure

| File | Content |
|---|---|
| `tex/paper.tex` | Preamble, title, teaser, section includes |
| `tex/sec_abstract.tex` … `sec_limits.tex` | One file per section. Order: intro, related, `sec_background` (Sec. 3, representation incl. skeleton motion), `sec_basefit` (4), `sec_pose` (5, joint functions, direct fit, morph baseline), `sec_eval` (6; includes `sec_eval_smplx` 6.1, Mixamo pose models 6.2, `sec_eval_ablation` 6.3, `sec_eval_static` 6.4), `sec_collision` (7, use case: bound, cloth, cost in motion), `sec_limits` (8, limitations and conclusion). `sec_eval_second` and `sec_appendix` are not included |
| `tex/supplement.tex` | Supplementary material, built after the paper (reads `build/paper.aux`; references to the paper use the prefix `P-` via xr-hyper): A base fit in detail + parameter table, B pose models (morph details, cost, regions, box plots, poses figure), C SMPL-X setup, budget and fit time, D static benchmark, E collision bound, memory and query cost |
| `tex/sec_appendix.tex` | Old appendix, not included any more; its content is in Supplement A (gallery: D) |
| `tex/references.bib` | Thesis bibliography (`Quellen.bib`) + SuperFit, PrimitiveAnything, NASA, COAP, implicit skinning, Schneider, Gavrila & Davis, Sminchisescu & Triggs, SMPL-X |
| `tex/fig/` | Figures; `overview.drawio` is editable in draw.io |
| `scripts/` | Figure and number generators (see below) |
| `review/` | Page renders of the review rounds |

## Where the numbers come from

| Paper part | Source | Generator |
|---|---|---|
| Static comparison (Sec. 6.4 summary; Supplement D, Fig. S6, Tab. S5) | `AMA#/Mesh_To_EllipsoidSDF/out/approx_bench_ellipsdf_vs_mp` (DPC, MP; 28.11.2026) and `out/approx_static_benchmark` (MorphIt, Light-SQ, PrimitiveAnything; 26.11.2026) | `scripts/static_figures.py` → `scripts/static_table.txt` |
| Base-fit ablation (Sec. 6.3, Tab. 4) | `Mesh_To_EllipsoidSDF/pose_eval/out/base_ablation*.json` | `pose_eval/fit_base_and_keys.py` (DPC_BASE_ONLY, DPC_OVERRIDE), `base_ablation_eval.py`, `base_ablation_extra.py` |
| Pose models (Sec. 6.2, Tabs. 2–3, Fig. 5; Supplement B, Tabs. S2–S4, Figs. S3–S4) | `pose_eval/out/final/metrics_M40000.csv`, `temporal.json` | `pose_eval/run_all.sh`, `scripts/pose_numbers.py` (mm), `scripts/paper_figures.py` |
| Teaser (Fig. 1): 296-SQ fit, neural JF; close-ups `--view arm` / `--view hip --azim 35` of the bind pose; Fight Idle sample 24, `--azim -10 --face-camera` (full motion incl. root, camera turned to the heading) | `pose_eval/out/sq300/` (base-only fit, `model_njf_direct_s100.json`), `renders/colors_sq300.json` | `scripts/symmetric_colors.py sq300` (mirror-symmetric colors), `scripts/blender_teaser.py` (Blender 4.5, `--segments 72 --samples 256 --res 1600`), `scripts/teaser_compose.py 300 296 fight` |
| Alternative teasers with 120 SQs (not in the paper) | `tex/fig/teaser120.pdf`: `pose_eval/out/sq120g/` (n0 = max = 128, `detail_zone_min_primitives` 8 → zones 2×16 hand + 2×10 foot, body 68; 120 SQs). `tex/fig/teaser120_nozones.pdf`: `pose_eval/out/sq120/` (n0 100, max 120; zones dropped because each share < 20) | `bash scripts/render_teaser.sh sq120g 120g teaser120`, `bash scripts/render_teaser.sh sq120 120 teaser120_nozones` |
| Static gallery in Blender (Fig. S7, Supplement D, `fig/static_gallery_blender`) | ApproxBench runs N = 32, seed 0 (same as `static_gallery`), numbers = seed means from `static_figures.merged()` | `scripts/export_static_scenes.py 32` → `renders/static/*.npz`; `scripts/blender_static.py` (one session per row, shared camera; views bunny 35°, tpose 25°, lion −35°, mug 35°/22°); `scripts/static_blender_compose.py 32` |
| Cloth figure (Fig. 6, `fig/cloth_dress.jpg`): dress (8 138 triangles) on SMPL-X `smplx_female_49e732`, 187 SQs, body hidden | Unity scene recorder snapshots `ClothSimulation/Recordings/SimpleDress_20261207_154017/154022/154033_snapshot.ellipsdfrec` | `scripts/blender_cloth.py --takes … --out renders/cloth/dress_{k}.png` (Blender 4.5, teaser look, colors fixed by the first take, 256 samples, 1600 px; log `renders/cloth.log`), `scripts/cloth_compose.py`. The old cloth-sheet figure (`fig/cloth`) is Fig. S9 in Supplement E (`fig:cloth-sheet`) |
| Poses figure (Fig. S4, Supplement B, `fig/poses`) | 296-SQ fit, neural JF; Dancing samples 45/150/195, Fight Idle 45/95/170 | `scripts/blender_teaser.py --sample-list ... --face-camera`; errors `scripts/pose_frame_errors.py sq300 ...` (rigid 2.05–2.84 mm); `scripts/poses_compose.py ...` |
| Animated SMPL-X comparison, fit times, quality vs. time (Sec. 6.1, Figs. 3–4, Tab. 1; quality vs. time: Fig. S5) | `pose_eval/out/bench_smplx/` (03.12.2026): `static/results.jsonl` (ApproxBench runs, wall times), `dpc/<body>_N<N>/fit_timing.json` + `njf_timing_s100.json`, `animated_M20000.csv` (bind + 30 body poses per body) | `pose_eval/run_bench_smplx.sh` → `bench_smplx.py export/warmup/static/dpc/eval` (fits alone on the GPU, warm-up first); `scripts/bench_figures.py` → `scripts/bench_numbers.txt`; gallery: `scripts/export_anim_scenes.py 64`, `scripts/blender_static.py`, `scripts/anim_blender_compose.py 64` |
| Revision after the reviews (03.12.2026): Sec. 6.1 with N = 16–200, fair attachment, Tab. anim | `pose_eval/out/bench_smplx/animated_v2_M20000.csv` (other methods with blended four-bone attachment `<m>` and dominant bone `<m>@dom`; `dpc_mlp`, `dpc_mlp_body` = MLP trained on body joints only; protrusion tails `c2m_p999`, `c2m_max`) | `pose_eval/run_review_exps.sh` (`bench_smplx.py body_mlps`, `eval2`); N = 200 and SuperFit: `pose_eval/run_bench_superfit.sh`; figures/table: `scripts/bench_anim.py` → `scripts/anim_table.tex`, `scripts/bench_anim_numbers.txt` |
| Query cost per frame (Sec. 7 "Cost in motion", Supplement E) | `pose_eval/out/bench_smplx/query_cost_m_avg.json` | `pose_eval/bench_query.py m_avg 100000` (Warp; DPC kernel checked against the reference estimate) |
| Ablation, three runs each (Tab. ablation) | `pose_eval/out/base_ablation*.json` (`final`, `abl_full2/3`, `abl_<v>`, `_r2`, `_r3`) | `pose_eval/run_after_review.sh` |
| SuperFit | `out/approx_bench_superfit/` (12 meshes), `pose_eval/out/bench_smplx/superfit/` (bodies, two parsimony weights; primitives meshed closed) | `pose_eval/bench_superfit.py`, runner `pose_eval/superfit_prims_run.py` (wraps `approx_bench/bridge/superfit_run.py` unchanged); 14 floats per SuperFrustum assumed (the `params_per_primitive` TODO in `approx_bench/methods/superfit.py` is left open) |
| Memory vs. SDF error (Sec. 7 "Cost in motion", Fig. S8) | `pose_eval/out/bench_smplx/collision/collision.csv` (bind + 10 body poses per body) | `bench_collision.py decimate` (Blender, `scripts/blender_decimate.py`), `bench_collision.py eval`; `scripts/bench_figures.py` |
| 296 vs. 195 SQ per region (Sec. 6.2 "Cost and stability", Supplement B "Regions") | bind pose | `scripts/region_check.py final sq300` |
| Knee outlier (Sec. 8) | Fight Idle, every 18th frame | `scripts/pose_protrusion.py final model_njf_direct_s100.json "Fight Idle.fbx" 57 18` |
| JF ablation (Tab. 3) | `pose_eval/out/final/model_abl_*.json` + same CSV | `pose_eval/jf_ablation.py` |
| Second character (NOT in the paper) | `pose_eval/out/mannequin/` (finished 03.12.2026 03:37): implausible, rigid 15 mm in random poses and the direct fits worse than rigid; rig/mesh needs checking. Replaced by the SMPL-X bodies. | `pose_eval/run_mannequin.sh` (`DPC_GC_PER_KEY=1`) |
| **Field metric (03.12.2026), replaces Chamfer in all accuracy tables and figures** | Query points s + t·n (visible skin, t ~ U[−20, +50] mm; static meshes [−0.5 %, +1.5 %] of the diagonal), exact SDF of the body vs. exact SDF of the tessellated union (union inside test); MAE, RMS, NE (angle of ∇ψ by central differences vs. skin normal), e95, sign errors. Outputs: `pose_eval/out/final/field_metrics.csv` (Mixamo, all models and sets, per-region sums), `pose_eval/out/base_ablation_field.json`, `pose_eval/out/bench_smplx/animated_field.csv`, `out/static_field.csv` | `pose_eval/field_metric.py`, `pose_eval/field_eval.py mixamo/ablation/smplx/static`; tables `scripts/field_tables.py` → `tex/tables/*_field.tex`, `scripts/field_numbers.txt`; SMPL-X figures/table `scripts/bench_anim_field.py` → `fig/anim_bench`, `fig/quality_time`, `scripts/anim_table.tex`; boxes `scripts/paper_figures.py boxes_field`; static curves `scripts/static_figures.py --field`; figure labels `scripts/pose_frame_field.py` (poses, pose_errors), `scripts/gallery_field_labels.py static/anim 64` (galleries) |
| Cloth / collision (Sec. 7, Fig. 6; Tab. S6) | `FrankWolfe++/sim/SUPERQUADRIKEN.md`, `sim/_sq/results/*.jsonl` | FrankWolfe++ sim (commits f7b75fb … 000cf84) |

Character lengths are reported in mm for a character scaled to 1.80 m (1 normalized unit = 907.4 mm for the T-Pose rig).

## Known open points (honest list)

- The static benchmark mixes runs from 26.11. and 28.11.; the EllipSDF code has changed since. Re-run everything from one frozen commit before submission.
- Baselines are ports (Marching-Primitives, Light-SQ without CoACD stage, MorphIt re-implementation); SuperFit and EMS have no full benchmark rows.
- The certified collision results cover rigidly moving primitives only; joint functions changing shape within a step are not covered.
- The morph-target key fit with free centers is defective in the current code (unit mismatch of the center regularization, see `pose_eval/out/final/ERGEBNISSE.md`); the paper evaluates morph targets with locked centers.
