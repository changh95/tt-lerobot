"""Modular persistent Blackhole megakernel for SmolVLA (SMOL_VISION -> SMOL_PREFIX -> SMOL_EXPERT).

All three stages run as persistent ``ttnn.generic_op`` device programs captured into ONE Metal trace
per prompt bucket on a single Tenstorrent Blackhole chip (``11x10`` scalable or ``12x10`` ETH grid).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "SmolVLACompiledPreset",
    "SmolVLARuntimeRequest",
    "SmolVLAMegakernel",
    "smolvla_kernel_digest",
]

_LAZY = {
    "SmolVLACompiledPreset": ("tt_lerobot.megakernel.smolvla.config", "SmolVLACompiledPreset"),
    "SmolVLARuntimeRequest": ("tt_lerobot.megakernel.smolvla.config", "SmolVLARuntimeRequest"),
    "SmolVLAMegakernel": ("tt_lerobot.megakernel.smolvla.model", "SmolVLAMegakernel"),
    "smolvla_kernel_digest": ("tt_lerobot.megakernel.smolvla.model", "smolvla_kernel_digest"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
