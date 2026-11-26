"""Approximation methods.  Every module here is imported automatically; a
module registers its method(s) with :func:`base.register`."""

from .base import (  # noqa: F401
    ApproxMethod, ApproxResult, Cancelled, Param, RunContext,
    available_methods, discovery_errors, register,
)
