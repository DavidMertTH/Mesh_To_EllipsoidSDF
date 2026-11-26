"""Torch device selection."""

from __future__ import annotations

import torch


def torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
