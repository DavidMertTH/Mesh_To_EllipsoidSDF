"""NumPy port of MorphIt's Cython ``triangle_hash.pyx``.

The original module is a C++/Cython extension that has to be compiled.  This
port returns exactly the same ``(point_indices, triangle_indices)`` pairs in
the same order, so the original ``inside_mesh.py`` works unchanged:

* every triangle is registered in all hash cells its 2-D bounding box touches
  (bounds truncated to int and clamped to ``[0, resolution - 1]``), in
  triangle order;
* a query point is looked up in the cell of its truncated coordinates; points
  outside the grid are skipped.
"""

from __future__ import annotations

import numpy as np


class TriangleHash:
    def __init__(self, triangles, resolution: int):
        tri = np.asarray(triangles, dtype=np.float64)
        assert tri.ndim == 3 and tri.shape[1] == 3 and tri.shape[2] == 2
        res = int(resolution)
        self.resolution = res
        lo = np.clip(np.trunc(tri.min(axis=1)).astype(np.int64), 0, res - 1)
        hi = np.clip(np.trunc(tri.max(axis=1)).astype(np.int64), 0, res - 1)
        width = hi[:, 1] - lo[:, 1] + 1
        counts = (hi[:, 0] - lo[:, 0] + 1) * width
        tri_ids = np.repeat(np.arange(len(tri), dtype=np.int64), counts)
        local = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        x = lo[tri_ids, 0] + local // width[tri_ids]
        y = lo[tri_ids, 1] + local % width[tri_ids]
        cells = res * x + y
        order = np.argsort(cells, kind="stable")      # keeps triangle order inside a cell
        self._tri = tri_ids[order]
        sorted_cells = cells[order]
        self._start = np.searchsorted(sorted_cells, np.arange(res * res), side="left")
        self._count = np.searchsorted(sorted_cells, np.arange(res * res), side="right") - self._start

    def query(self, points):
        pts = np.asarray(points, dtype=np.float64)
        assert pts.ndim == 2 and pts.shape[1] == 2
        res = self.resolution
        x = np.trunc(pts[:, 0])
        y = np.trunc(pts[:, 1])
        valid = (x >= 0) & (x < res) & (y >= 0) & (y < res)
        idx = np.nonzero(valid)[0]
        cells = (res * x[idx] + y[idx]).astype(np.int64)
        counts = self._count[cells]
        point_indices = np.repeat(idx, counts)
        local = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        tri_indices = self._tri[np.repeat(self._start[cells], counts) + local]
        return point_indices.astype(np.int32), tri_indices.astype(np.int32)
