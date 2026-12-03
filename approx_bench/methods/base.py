"""Plugin interface for approximation methods.

A method is a subclass of :class:`ApproxMethod` decorated with
:func:`register`, in any module of this package.  It declares its settings as
a list of :class:`Param` (the UI builds the settings panel from it) and
implements :meth:`ApproxMethod.run`, which receives the normalized input mesh
and returns an :class:`ApproxResult`: either a :class:`PrimitiveSet` or a
triangle mesh.  Everything else (3-D view, metrics, charts, export) works on
that result, so a new method needs nothing but its own module.

Minimal example::

    @register
    class MyMethod(ApproxMethod):
        id = "my_method"
        name = "My method"
        description = "One sphere around the object."

        @classmethod
        def params(cls):
            return [Param("scale", "Scale", "float", 1.0, 0.1, 10.0)]

        def run(self, mesh, params, ctx):
            r = 0.5 * mesh.diagonal * params["scale"]
            return ApproxResult(primitives=PrimitiveSet.spheres([[0, 0, 0]], [r]))
"""

from __future__ import annotations

import importlib
import pkgutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.mesh import InputMesh, TriMesh
from ..core.primitives import PrimitiveSet, contains as primitives_contain, outer_surface, \
    primitive_colors, tessellate


# ── settings ─────────────────────────────────────────────────────────────────

@dataclass
class Param:
    """One setting of a method.

    ``kind`` is ``int``, ``float``, ``bool``, ``choice`` or ``str``.  ``choices``
    is a list of ``(value, label)`` pairs.  ``advanced`` settings are shown in a
    collapsible section of the panel.
    """

    key: str
    label: str
    kind: str
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int = 4
    choices: list[tuple[Any, str]] | None = None
    tooltip: str = ""
    advanced: bool = False

    def coerce(self, value):
        if self.kind == "int":
            return int(value)
        if self.kind == "float":
            return float(value)
        if self.kind == "bool":
            return bool(value)
        if self.kind == "choice":
            values = [c[0] for c in (self.choices or [])]
            return value if value in values else self.default
        return str(value)


class Cancelled(Exception):
    """Raised inside a method when the user pressed Stop."""


class RunContext:
    """Channel between a running method and the UI (thread-safe callbacks)."""

    def __init__(self, on_progress: Callable[[float, str], None] | None = None,
                 on_preview: Callable[["ApproxResult"], None] | None = None,
                 on_log: Callable[[str], None] | None = None,
                 preview_interval: float = 0.3):
        self._on_progress = on_progress
        self._on_preview = on_preview
        self._on_log = on_log
        self._cancel = threading.Event()
        self._preview_interval = float(preview_interval)
        self._last_preview = 0.0

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    def progress(self, fraction: float, message: str = "") -> None:
        if self._on_progress is not None:
            self._on_progress(float(np.clip(fraction, 0.0, 1.0)), str(message))

    def preview(self, result: "ApproxResult", force: bool = False) -> None:
        now = time.perf_counter()
        if self._on_preview is None:
            return
        if force or now - self._last_preview >= self._preview_interval:
            self._last_preview = now
            self._on_preview(result)

    def log(self, message: str) -> None:
        if self._on_log is not None:
            self._on_log(str(message))


# ── result ───────────────────────────────────────────────────────────────────

@dataclass
class ApproxResult:
    """Output of a method, in the normalized frame of the input mesh."""

    primitives: PrimitiveSet | None = None
    mesh: TriMesh | None = None
    fit_time: float = 0.0
    info: dict = field(default_factory=dict)
    # A mesh extracted from primitives this package cannot evaluate itself
    # (e.g. SuperFit's smooth union of SuperFrusta): the real primitive and
    # parameter counts, and the primitive that owns each mesh vertex.
    primitive_count: int | None = None
    param_count: int | None = None
    mesh_owner: np.ndarray | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.primitives is None and self.mesh is None:
            raise ValueError("ApproxResult needs primitives or a mesh")

    @property
    def kind(self) -> str:
        return self.primitives.kind if self.primitives is not None else "mesh"

    @property
    def num_primitives(self) -> int:
        if self.primitives is not None:
            return len(self.primitives)
        return self.primitive_count if self.primitive_count is not None else 1

    @property
    def num_params(self) -> int:
        if self.primitives is not None:
            return self.primitives.num_params()
        if self.param_count is not None:
            return self.param_count
        return 3 * self.mesh.n_vertices + 3 * self.mesh.n_faces

    def display(self, subdiv: int = 3) -> tuple[TriMesh, np.ndarray]:
        """Mesh for the 3-D view and its per-vertex colours."""
        if self.primitives is not None:
            mesh, owner = tessellate(self.primitives, subdiv)
            return mesh, primitive_colors(len(self.primitives))[owner]
        if self.mesh_owner is not None:
            return self.mesh, primitive_colors(self.num_primitives)[self.mesh_owner]
        colors = np.tile(np.array([0.75, 0.78, 0.85, 1.0], np.float32), (self.mesh.n_vertices, 1))
        return self.mesh, colors

    def surface_mesh(self, subdiv: int = 4) -> TriMesh:
        """Outer surface used by the distance metrics (cached)."""
        key = ("surface", subdiv)
        if key not in self._cache:
            self._cache[key] = (outer_surface(self.primitives, subdiv)
                                if self.primitives is not None else self.mesh)
        return self._cache[key]

    def contains(self, points: np.ndarray) -> np.ndarray:
        if self.primitives is not None:
            return primitives_contain(self.primitives, points)
        if "query" not in self._cache:
            from ..core.meshquery import MeshQuery
            self._cache["query"] = MeshQuery(self.mesh)
        return self._cache["query"].contains(points)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.primitives is not None:
            return self.primitives.bounds()
        return self.mesh.bounds()

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "fit_time": self.fit_time,
             "info": {k: v for k, v in self.info.items() if _jsonable(v)}}
        if self.primitives is not None:
            d["primitives"] = self.primitives.to_dict()
        else:
            d["mesh"] = {"vertices": self.mesh.vertices.tolist(), "faces": self.mesh.faces.tolist()}
            if self.primitive_count is not None:
                d["num_primitives"] = int(self.primitive_count)
            if self.param_count is not None:
                d["num_params"] = int(self.param_count)
            if self.mesh_owner is not None:
                d["mesh"]["owner"] = self.mesh_owner.tolist()
        return d


def _jsonable(v) -> bool:
    return isinstance(v, (int, float, str, bool, type(None), list, tuple, dict))


# ── method base class and registry ───────────────────────────────────────────

class ApproxMethod:
    id: str = ""
    name: str = ""
    description: str = ""
    reference: str = ""                 # paper / source, shown as tooltip
    color: tuple[int, int, int] = (150, 150, 150)

    @classmethod
    def params(cls) -> list[Param]:
        return []

    @classmethod
    def default_params(cls) -> dict:
        return {p.key: p.default for p in cls.params()}

    def param_updates(self, key: str, values: dict) -> dict:
        """Settings to change when ``key`` was edited (e.g. preset -> weights)."""
        return {}

    def run(self, mesh: InputMesh, params: dict, ctx: RunContext) -> ApproxResult:
        raise NotImplementedError


_REGISTRY: dict[str, type[ApproxMethod]] = {}
_DISCOVERY_ERRORS: dict[str, str] = {}
_discovered = False


def register(cls: type[ApproxMethod]) -> type[ApproxMethod]:
    if not cls.id:
        raise ValueError(f"{cls.__name__} has no id")
    _REGISTRY[cls.id] = cls
    return cls


def discover() -> None:
    """Import every module in this package once so their methods register."""
    global _discovered
    if _discovered:
        return
    _discovered = True
    from . import __path__ as pkg_path, __name__ as pkg_name
    for info in pkgutil.iter_modules(pkg_path):
        if info.name.startswith("_") or info.name == "base":
            continue
        try:
            importlib.import_module(f"{pkg_name}.{info.name}")
        except Exception:
            _DISCOVERY_ERRORS[info.name] = traceback.format_exc()


def available_methods() -> dict[str, type[ApproxMethod]]:
    discover()
    return dict(_REGISTRY)


def discovery_errors() -> dict[str, str]:
    discover()
    return dict(_DISCOVERY_ERRORS)
