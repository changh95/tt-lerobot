"""Modular persistent Blackhole megakernel for LeRobot v0.7.1 NAT-VLA (``ahad-j/nat-vla-450m``).

Three persistent ``ttnn.generic_op`` stages captured into ONE Metal trace per prompt bucket on a
single Tenstorrent Blackhole chip (``11x10`` scalable Tensix or ``12x10`` ETH dispatch grid):
  1. ``NAT_VISION``: 12L SigLIP2-768 + PostLN + 2x2 Pixel-Unshuffle + 2-layer MLP Projector
  2. ``NAT_PREFIX``: On-device Multimodal Embed + 16L LFM2 Hybrid Prefill (10 ShortConv + 6 FullAttn)
  3. ``NAT_DECODE``: 1-Column-Per-Bank Persistent Multi-Step Autoregressive 16L LFM2 Decode +
     25,600-Vocab ``bf16`` HiFi4 ``lm_head`` + Exact On-Device Greedy Argmax

Strict Zero-UMD at import time: importing ``tt_lerobot.megakernel.nat_vla`` never imports ``ttnn``.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "NATVLACompiledPreset",
    "NATVLARuntimeRequest",
    "NATVLAPrediction",
    "NATVLAMegakernel",
    "nat_vla_kernel_digest",
]

_LAZY = {
    "NATVLACompiledPreset": ("tt_lerobot.megakernel.nat_vla.config", "NATVLACompiledPreset"),
    "NATVLARuntimeRequest": ("tt_lerobot.megakernel.nat_vla.config", "NATVLARuntimeRequest"),
    "NATVLAPrediction": ("tt_lerobot.megakernel.nat_vla.model", "NATVLAPrediction"),
    "NATVLAMegakernel": ("tt_lerobot.megakernel.nat_vla.model", "NATVLAMegakernel"),
    "nat_vla_kernel_digest": ("tt_lerobot.megakernel.nat_vla.model", "nat_vla_kernel_digest"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
