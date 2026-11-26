"""Data handed from the approximation page to the evaluation page."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..methods.base import ApproxResult
from ..metrics.definitions import EvalResult


@dataclass
class EvalEntry:
    """One measured column."""

    column_id: str                     # unique per column, stable while the app runs
    label: str                         # user-visible column title, e.g. "MorphIt (2)"
    method_id: str                     # registry id, e.g. "morphit"
    color: tuple[int, int, int]        # column / chart colour (0-255)
    result: ApproxResult
    evaluation: EvalResult
    params: dict = field(default_factory=dict)
