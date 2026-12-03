"""``kaolin.non_commercial.flexicubes.FlexiCubes`` backed by the standalone
FlexiCubes code (same algorithm and tables, Apache-2.0).

Differences to kaolin's class, bridged here:

* keyword names of ``__call__``: kaolin uses ``(voxelgrid_vertices,
  scalar_field, cube_idx, resolution, ...)``, the standalone code
  ``(x_nx3, s_n, cube_fx8, res, ...)``; SuperFit calls with ``cube_idx=`` and
  ``resolution=``;
* the standalone ``flexicubes.py`` does ``from tables import *``, which would
  pick up PyTables if it were installed, so ``tables.py`` is loaded from its
  file under a private name and registered as ``tables`` only while
  ``flexicubes.py`` is imported.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# .../approx_bench/bridge/superfit_shims/kaolin/non_commercial/flexicubes/__init__.py
_SRC = Path(__file__).resolve().parents[5] / "third_party" / "superfit_deps" / "FlexiCubes"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_flexicubes():
    if not (_SRC / "flexicubes.py").exists():
        raise ImportError(f"FlexiCubes source not found at {_SRC}")
    previous = sys.modules.get("tables")
    sys.modules["tables"] = _load("_flexicubes_tables", _SRC / "tables.py")
    try:
        return _load("_flexicubes_standalone", _SRC / "flexicubes.py").FlexiCubes
    finally:
        if previous is None:
            sys.modules.pop("tables", None)
        else:
            sys.modules["tables"] = previous


_Standalone = _load_flexicubes()


class FlexiCubes(_Standalone):
    def __call__(self, voxelgrid_vertices, scalar_field, cube_idx, resolution, *args, **kwargs):
        return super().__call__(voxelgrid_vertices, scalar_field, cube_idx, resolution, *args, **kwargs)


__all__ = ["FlexiCubes"]
