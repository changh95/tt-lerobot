"""Multi-Chip Tensor-Parallel Cosmos3-Nano (``TP=2`` ``1x2`` & ``TP=4`` ``1x4``) on Blackhole.

Strictly zero-UMD at import time: importing this package never imports ``ttnn``.
"""

from __future__ import annotations

from .config import (
    Cosmos3NanoTPPreset,
    cosmos3_nano_tp_kernel_digest,
    make_tp_preset,
)
from .model import Cosmos3NanoTPMegakernel, Cosmos3NanoTPPrediction

__all__ = [
    "Cosmos3NanoTPMegakernel",
    "Cosmos3NanoTPPrediction",
    "Cosmos3NanoTPPreset",
    "cosmos3_nano_tp_kernel_digest",
    "make_tp_preset",
]
