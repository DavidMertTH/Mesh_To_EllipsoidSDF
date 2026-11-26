"""ApproxBench: compare shape approximation methods on one mesh.

A mesh is loaded once and approximated by several methods side by side
(EllipSDF, MorphIt, Marching-Primitives, ...).  Every method is a plugin in
:mod:`approx_bench.methods`; the metrics in :mod:`approx_bench.metrics`
measure each result against the input surface, and the evaluation view plots
them.

Start with ``python -m approx_bench`` from the repository root.
"""

__version__ = "0.1.0"
