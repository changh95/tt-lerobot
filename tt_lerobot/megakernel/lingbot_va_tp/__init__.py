"""Multi-Chip Tensor-Parallel LingBot-VA persistent megakernel (``TP=2`` ``1x2`` & ``TP=4`` ``1x4`` / ``2x2``-hybrid).

Strictly zero-UMD at import time: importing this package never imports ``ttnn``.
"""

from __future__ import annotations

from .config import (
    PARALLEL_MODES,
    SUPPORTED_TP_SIZES,
    LingBotVATPCompiledPreset,
    lingbot_va_tp_kernel_digest,
    make_tp_preset,
)
from .model import LingBotVATPChunkPrediction, LingBotVATPMegakernel

__all__ = [
    "LingBotVATPChunkPrediction",
    "LingBotVATPCompiledPreset",
    "LingBotVATPMegakernel",
    "PARALLEL_MODES",
    "SUPPORTED_TP_SIZES",
    "lingbot_va_tp_kernel_digest",
    "make_tp_preset",
]
