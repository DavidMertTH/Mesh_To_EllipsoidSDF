"""Minimal stand-in for NVIDIA kaolin, used only by the SuperFit bridge.

SuperFit imports one thing from kaolin: ``kaolin.non_commercial.flexicubes.
FlexiCubes`` (mesh extraction from an SDF grid).  kaolin itself has no wheel
for torch 2.9 on Windows and is hard to build, while FlexiCubes is plain
PyTorch.  This package therefore only provides that import path, backed by the
standalone FlexiCubes release (github.com/nv-tlabs/FlexiCubes, Apache-2.0) in
``third_party/superfit_deps/FlexiCubes``.  See ``non_commercial/flexicubes``.
"""
