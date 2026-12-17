"""A/B of the multi-pose base fit (``multi_pose_base``) against the bind-pose base.

    .venv/Scripts/python.exe pose_eval/multi_pose_base_ab.py <run> [variant ...] [--seeds 100,101]
        [--split 0] [--tag name] [--poses 800]

For every variant the base of ``out/<run>`` is refitted (or kept), then the
app's direct joint-function fit runs on it (800 poses, MLP 32, auto-stop,
motion penalty 3e-4 on hidden primitives, mirror tie 1, exponent trust 1.25,
tip samples 1; motion split ``--split``, default 0 so the base change is
measured alone).  Errors are the mean visible-surface |SDF| in % of height on
fixed test samples, for the rigid base (no joint functions) and after the
joint functions:

* bind: the bind pose (4 sample sets);
* random: 60 fresh random multi-axis poses (seed 9001, as the paper);
* clips: every 4th frame of the Dancing and Fight Idle clips (T-Pose rig only).

Variants: ``orig`` (base as fitted), ``bind`` (same sample refit, bind pose
only), ``mp<share>`` (multi-pose, bind share in %, e.g. ``mp25``), suffix
``a`` = attachments free, ``m<k>x<r>`` = r maintenance rounds of k (e.g.
``mp25a_m10x3``), ``_b`` = a final bind-only refit of every shape, ``att<share>`` (only the attachments, on the same
multi-pose samples; the bind pose stays exact), ``joint<share>`` (no base
refit: the direct fit trains a static bias, i.e. the base, together with the
functions, with this bind share of the training poses), ``app_<method>``
(the app's own path: ``DirectFitSettings.base_method`` in the worker, with
the mirror mode on symmetric rigs).  Rows go to ``out/<run>/multi_pose_base_ab<tag>.jsonl``;
the refitted bases to ``out/<run>/mpb_<variant>.json``.
"""
from __future__ import annotations

import json
import re
import sys
import time

import numpy as np

from common import OUT_ROOT, Setup, animation_poses, random_test_poses

import direct_morph_fit as dmf  # noqa: E402
import multi_pose_base as mpb  # noqa: E402
from primitive_set_io import save_primitive_set  # noqa: E402


def parse_variant(name: str) -> mpb.MultiPoseSettings | None:
    if name == "orig" or name.startswith(("joint", "app_")):
        return None
    m = re.fullmatch(r"bind(?:_m(\d+)x(\d+))?", name)
    if m:
        return mpb.MultiPoseSettings(bind_share=1.0, maintain=int(m.group(1) or 0),
                                     maintain_rounds=int(m.group(2) or 0))
    m = re.fullmatch(r"att(\d+)", name)
    if m:
        return mpb.MultiPoseSettings(bind_share=int(m.group(1)) / 100.0, learn_attachments=True, fit_shape=False)
    m = re.fullmatch(r"mp(\d+)(a?)(?:_m(\d+)x(\d+))?(?:_p(\d+))?(?:_s(\d+))?(_b)?", name)
    if not m:
        raise ValueError(f"unknown variant {name}")
    share, attach, k, rounds, poses, steps, bind_refit = m.groups()
    return mpb.MultiPoseSettings(bind_share=int(share) / 100.0, learn_attachments=bool(attach),
                                 maintain=int(k or 0), maintain_rounds=int(rounds or 0),
                                 poses=int(poses or 300), steps=int(steps or 3000),
                                 final_bind_refit=1500 if bind_refit else 0)


def test_sets(torch, setup, rig, base, scale, clips=True):
    sk = rig.skeleton
    sets = {"bind": [setup.base_pose] * 4, "random": random_test_poses(sk, 60, seed=9001)}
    if clips:
        frames = []
        for clip in ("Dancing.fbx", "Fight Idle.fbx"):
            try:
                frames += animation_poses(sk, clip)[0][::4]
            except Exception as exc:  # noqa: BLE001 - other rigs have no clips
                print(f"no clip {clip}: {exc}")
                frames = []
                break
        if frames:
            sets["clips"] = frames
    out = {}
    for k, (name, poses) in enumerate(sets.items()):
        out[name] = dmf.build_pose_data(torch, rig, base, setup.base_pose, poses, device="cuda", surface=6000,
                                        near=6000, wide=6000, scale=scale, seed=70 + k, skip_buried=True,
                                        log=None)
    return out


def evaluate(torch, rig, fit, base, tests, scale, height):
    row = {}
    for name, data in tests.items():
        d = dmf.remap_pose_data(data, rig, base)
        fit.refresh_candidates(d)
        stats = fit.validation_stats(d, scale)
        row[name] = 100 * stats.mean / height
        row[name + "_p95"] = 100 * stats.p95 / height
        del d
    return row


def main(argv):
    seeds, split, tag, poses = [100], 0, "", 800
    for flag in ("--seeds", "--split", "--tag", "--poses"):
        if flag in argv:
            k = argv.index(flag)
            value = argv[k + 1]
            argv = argv[:k] + argv[k + 2:]
            if flag == "--seeds":
                seeds = [int(s) for s in value.split(",")]
            elif flag == "--split":
                split = int(value)
            elif flag == "--poses":
                poses = int(value)
            else:
                tag = "_" + value
    run, variants = argv[0], argv[1:] or ["orig", "bind", "mp25", "mp25a"]
    import torch
    setup = Setup(run)
    rig, base0, base_pose = setup.rig, setup.base, setup.base_pose
    scale, height = dmf.default_scale(rig.vertices), setup.height
    tests = test_sets(torch, setup, rig, base0, scale)
    out_path = OUT_ROOT / run / f"multi_pose_base_ab{tag}.jsonl"
    shared_data = {}
    for variant in variants:
        for seed in seeds:
            # Seed 100 = base-fit seed 31 (the default); other seeds change the base fit's poses too.
            settings = parse_variant(variant)
            started = time.perf_counter()
            info = {}
            if settings is None:
                base = base0
            else:
                settings.seed += seed - 100
                key = (settings.poses, settings.bind_share, settings.seed)
                if key not in shared_data:          # samples do not depend on the primitives
                    shared_data.clear()             # one sample set on the GPU at a time
                    torch.cuda.empty_cache()
                    shared_data[key] = mpb.build_data(torch, rig, base0, base_pose, settings)
                base, info = mpb.fit_multi_pose_base(torch, rig, base0, base_pose, settings,
                                                     data=shared_data[key])
                suffix = "" if seed == 100 else f"_s{seed}"
                save_primitive_set(OUT_ROOT / run / f"mpb_{variant}{suffix}.json", rig, base, base_pose=base_pose)
            base_seconds = time.perf_counter() - started
            rigid = dmf.DirectFunctionFit(torch, rig, base, base_pose, hidden=0, device="cuda")
            rigid_row = evaluate(torch, rig, rigid, base, tests, scale, height)
            del rigid
            fits = []
            original = dmf.DirectFunctionWorker._new_fit

            def capture(self, torch_, base_, device, _orig=original):
                fit = _orig(self, torch_, base_, device)
                fits.append(fit)
                return fit

            dmf.DirectFunctionWorker._new_fit = capture
            joint = re.fullmatch(r"joint(\d+)", variant)
            patched = {}
            if joint:
                # Base and joint functions together: the bias (a static delta shared by every pose,
                # the bind pose included) trains with the functions, on poses with this bind share.
                share = int(joint.group(1)) / 100.0
                patched = dict(training_pose_set=dmf.training_pose_set, _train=dmf.DirectFunctionWorker._train)

                def pose_set(skeleton, count, *, _orig=patched["training_pose_set"], **kw):
                    poses = _orig(skeleton, count, **kw)
                    return [poses[0]] * mpb._bind_copies(share, len(poses) - 1) + poses[1:]

                def train_bias(self, fit, data, validation, scale, **callbacks):
                    s = self.settings
                    return fit.train(data, validation=validation, scale=scale, steps=s.steps, batch=s.batch,
                                     lr=s.lr, ridge=s.ridge, eval_every=s.eval_every, log=None,
                                     should_stop=self._stopped, stop_window=s.stop_window if s.auto_stop else 0,
                                     stop_gain=s.stop_gain, stop_tail=s.stop_tail, motion=s.motion,
                                     motion_hidden=s.motion_hidden, tip_weight=s.tip_weight,
                                     tip_every=s.tip_every, tip_slots=s.tip_slots, tip_tolerance=s.tip_tolerance,
                                     fit_bias=True, **callbacks)

                dmf.training_pose_set = pose_set
                dmf.DirectFunctionWorker._train = train_bias
            app = variant[4:] if variant.startswith("app_") else "bind"
            fs = dmf.DirectFitSettings(poses=poses, steps=3000, hidden=32, auto_stop=True, split=split,
                                       motion=3e-4, motion_hidden=True, ignore_buried=True, fast=True,
                                       seed=seed, mirror_weight=1.0, exponent_trust=1.25, tip_weight=1.0,
                                       base_method=app)
            worker = dmf.DirectFunctionWorker(rigged_mesh=rig, base=base, base_pose=base_pose, settings=fs)
            t = time.perf_counter()
            try:
                worker._run()
            finally:
                dmf.DirectFunctionWorker._new_fit = original
                if patched:
                    dmf.training_pose_set = patched["training_pose_set"]
                    dmf.DirectFunctionWorker._train = patched["_train"]
            fit_seconds = time.perf_counter() - t
            fit, final = fits[-1], worker.base
            func_row = evaluate(torch, rig, fit, final, tests, scale, height)
            if worker.multi_pose_info is not None:   # the app's own multi-pose step ran in the worker
                info = worker.multi_pose_info
                base_seconds = info["seconds"]
                if not split:                       # the rigid layout itself (a split changes it again)
                    rigid = dmf.DirectFunctionFit(torch, rig, final, base_pose, hidden=0, device="cuda")
                    rigid_row = evaluate(torch, rig, rigid, final, tests, scale, height)
                    del rigid
            if joint:                            # the static part alone (functions off, bias kept)
                with torch.no_grad():
                    kept = fit.W.detach().clone()
                    fit.W.zero_()
                    rigid_row = evaluate(torch, rig, fit, final, tests, scale, height)
                    fit.W.copy_(kept)
            row = dict(run=run, variant=variant, seed=seed, split=split, primitives=base.num_ellipsoids,
                       final_primitives=final.num_ellipsoids, base_seconds=round(base_seconds, 1),
                       fit_seconds=round(fit_seconds, 1), steps=int(worker.steps_done),
                       rigid={k: round(v, 5) for k, v in rigid_row.items()},
                       function={k: round(v, 5) for k, v in func_row.items()},
                       base_info=info)
            print(json.dumps(row), flush=True)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            del fits, fit, worker
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
