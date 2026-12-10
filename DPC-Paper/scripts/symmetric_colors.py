"""Symmetric per-primitive colors for the teaser renders.

Mirror partners (x -> -x in the bind pose) get the same color, and touching primitives get
different colors where possible (greedy graph coloring over symmetric pairs, least-used color
first).  Writes renders/colors_<run>.json: {primitive id: "#rrggbb"}.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/symmetric_colors.py <run>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from common import Setup  # noqa: E402

# Twelve pastel hues 30 degrees apart in OKLCH (L = 0.80, C = 0.085 warm / 0.07 cool), so all have the
# same lightness and none clips under the key light; neighbors in the list are neighbors on the hue
# circle, and touching primitives avoid both equal and adjacent hues.
PALETTE = ["#F0A9A2", "#E9B089", "#D7BA7D", "#BCC585", "#A2CAA2", "#8DCDBB",
           "#86CBD3", "#92C6E5", "#A8BEEC", "#C0B5E7", "#D5AFD7", "#EAA7C0"]

run = sys.argv[1] if len(sys.argv) > 1 else "sq300"
setup = Setup(run)
c, r, _ = setup.transform.apply(setup.base, setup.transform.pose_map(setup.base_pose))
c, r = np.asarray(c, float), np.asarray(r, float)
n = len(c)
extent = float(np.ptp(c, axis=0).max())

# Mirror axis: the bounding-box axis with the best mirror match (x for these characters).
best = None
for axis in range(3):
    m = c.copy()
    m[:, axis] = 2 * np.median(c[:, axis]) - m[:, axis]
    d = np.linalg.norm(m[:, None] - c[None], axis=2)
    score = np.median(d.min(axis=1))
    if best is None or score < best[0]:
        best = (score, axis, d)
_, axis, dist = best
mid = float(np.median(c[:, axis]))
partner = np.arange(n)
for i in range(n):
    j = int(np.argmin(dist[i]))
    size_ok = np.allclose(np.sort(r[i]), np.sort(r[j]), rtol=0.25)
    if dist[i, j] < 0.01 * extent and size_ok and abs(c[i, axis] - mid) > 1e-4 * extent:
        partner[i] = j
# keep only mutual pairs
for i in range(n):
    if partner[partner[i]] != i:
        partner[i] = i
units = sorted({tuple(sorted((i, int(partner[i])))) for i in range(n)})
unit_of = {}
for u, members in enumerate(units):
    for i in members:
        unit_of[i] = u

# Touching primitives: surface points of one lie inside (or just outside) the other.
from approx_bench.core.primitives import tessellate  # noqa: E402
prims = setup.world_primitives(setup.base, setup.base_pose)
mesh, owner = tessellate(prims, 2)
pts = np.asarray(mesh.vertices, float)
R = prims.rotation_matrices().astype(float)
eps = prims.eps.astype(float)
touch = np.zeros((n, n), bool)
for k in range(n):
    q = np.abs((pts - c[k]) @ R[k]) / r[k] + 1e-12
    e1, e2 = eps[k]
    beta = ((q[:, 0] ** (2 / e2) + q[:, 1] ** (2 / e2)) ** (e2 / e1) + q[:, 2] ** (2 / e1)) ** (e1 / 2)
    hit = np.unique(owner[beta < 1.03])
    touch[k, hit] = True
    touch[hit, k] = True
np.fill_diagonal(touch, False)
adj = [set() for _ in units]
for i, k in zip(*np.nonzero(touch)):
    a, b = unit_of[int(i)], unit_of[int(k)]
    if a != b:
        adj[a].add(b)
# DSatur: color the unit with the most distinct neighbor colors next.
color = {}
used = np.zeros(len(PALETTE), int)
while len(color) < len(units):
    u = max((v for v in range(len(units)) if v not in color),
            key=lambda v: (len({color[w] for w in adj[v] if w in color}), len(adj[v])))
    clash = np.zeros(len(PALETTE))
    P = len(PALETTE)
    for w in adj[u]:
        if w in color:
            clash[color[w]] += 1.0                  # same color
            clash[(color[w] + 1) % P] += 0.25       # adjacent hue
            clash[(color[w] - 1) % P] += 0.25
    k = min(range(P), key=lambda k: (clash[k], used[k]))
    color[u] = k
    used[k] += len(units[u])
mapping = {int(i): PALETTE[color[unit_of[i]]] for i in range(n)}
paired = int(np.sum(partner != np.arange(n)))
conflicts = sum(1 for i, k in zip(*np.nonzero(touch)) if mapping[int(i)] == mapping[int(k)]) // 2
out = PAPER / "renders" / f"colors_{run}.json"
out.write_text(json.dumps(mapping, indent=0), encoding="utf-8")
print(f"{n} primitives, {paired} in mirror pairs (axis {'xyz'[axis]}), {len(units)} color units, "
      f"{conflicts} touching pairs share a color -> {out}")
deg = touch.sum(1)
print("touching pairs", int(touch.sum() // 2), "| degree median", int(np.median(deg)), "max", int(deg.max()),
      "| same-unit touching", sum(1 for i, k in zip(*np.nonzero(touch)) if unit_of[int(i)] == unit_of[int(k)]) // 2)
