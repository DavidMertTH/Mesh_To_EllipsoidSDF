"""fit_base_and_keys.py with Warp's CUDA kernel timing over the optimizer run (eager launches only).

Writes <run>/kernel_time.txt: GPU milliseconds per kernel, summed over the run.
"""
from __future__ import annotations

import os
import runpy
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
os.environ["DPC_GRAPH_STEPS"] = "0"

import warp as wp  # noqa: E402

import optimization  # noqa: E402

run_dir = HERE / "out" / sys.argv[1]
_orig_run = optimization.OptimizationWorker.run


def _timed_run(self):
    wp.timing_begin(cuda_filter=wp.TIMING_ALL)
    try:
        _orig_run(self)
    finally:
        results = wp.timing_end()
        total = defaultdict(float)
        count = defaultdict(int)
        for r in results:
            total[r.name] += r.elapsed
            count[r.name] += 1
        lines = [f"{v:10.1f} ms {count[k]:7d}  {k}" for k, v in sorted(total.items(), key=lambda x: -x[1])]
        (run_dir / "kernel_time.txt").write_text(f"total {sum(total.values()):.1f} ms\n" + "\n".join(lines),
                                                 encoding="utf-8")


optimization.OptimizationWorker.run = _timed_run
runpy.run_path(str(HERE / "fit_base_and_keys.py"), run_name="__main__")
