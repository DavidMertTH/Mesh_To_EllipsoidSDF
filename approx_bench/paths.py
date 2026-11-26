"""Filesystem locations shared by the package."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent           # the EllipSDF repository root
SETTINGS_FILE = PACKAGE_DIR / "bench_settings.json"


def ensure_repo_on_path() -> None:
    """Make the EllipSDF modules (``mesh_io``, ``theme``, ...) importable."""
    repo = str(REPO_DIR)
    if repo not in sys.path:
        sys.path.insert(0, repo)
