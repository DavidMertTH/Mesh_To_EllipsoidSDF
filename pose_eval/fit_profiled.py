"""fit_base_and_keys.py with cProfile on the optimizer thread (and the main thread).

Writes <run>/profile_worker.pstats (Python 3.12 allows only one cProfile at a time).
"""
from __future__ import annotations

import cProfile
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import optimization  # noqa: E402

run_dir = HERE / "out" / sys.argv[1]
_orig_run = optimization.OptimizationWorker.run


def _profiled_run(self):
    prof = cProfile.Profile()
    prof.enable()
    try:
        _orig_run(self)
    finally:
        prof.disable()
        prof.dump_stats(str(run_dir / "profile_worker.pstats"))


optimization.OptimizationWorker.run = _profiled_run
runpy.run_path(str(HERE / "fit_base_and_keys.py"), run_name="__main__")
