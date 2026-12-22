"""Modular persistent Blackhole megakernel for EVO-1 (EVO_VISION -> EVO_PREFIX -> EVO_EXPERT).

All three stages run as persistent ``ttnn.generic_op`` device programs captured into ONE Metal trace
per prompt bucket on a single Tenstorrent Blackhole chip (``11x10`` scalable or ``12x10`` ETH grid),
with runtime ``num_steps`` (``1..32``) & ``dt`` read inside the trace without recompilation or recapture.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "Evo1CompiledPreset",
    "Evo1RuntimeRequest",
    "Evo1Megakernel",
    "evo1_kernel_digest",
]

_LAZY = {
    "Evo1CompiledPreset": ("tt_lerobot.megakernel.evo1.config", "Evo1CompiledPreset"),
    "Evo1RuntimeRequest": ("tt_lerobot.megakernel.evo1.config", "Evo1RuntimeRequest"),
    "Evo1Megakernel": ("tt_lerobot.megakernel.evo1.model", "Evo1Megakernel"),
    "evo1_kernel_digest": ("tt_lerobot.megakernel.evo1.model", "evo1_kernel_digest"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
