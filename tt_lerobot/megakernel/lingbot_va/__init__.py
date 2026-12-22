"""Modular persistent Blackhole megakernel for LingBot-VA (30-layer Wan2.2 Video-Action DiT)."""

from .config import (
    DEFAULT_BASE_WEIGHTS_REPO,
    DEFAULT_DEMO_WEIGHTS_REPO,
    LingBotVACompiledPreset,
    LingBotVARuntimeRequest,
    lingbot_va_kernel_digest,
    make_preset,
)
from .model import LingBotVAMegakernel, LingBotVAChunkPrediction

__all__ = [
    "DEFAULT_BASE_WEIGHTS_REPO",
    "DEFAULT_DEMO_WEIGHTS_REPO",
    "LingBotVACompiledPreset",
    "LingBotVARuntimeRequest",
    "LingBotVAMegakernel",
    "LingBotVAChunkPrediction",
    "lingbot_va_kernel_digest",
    "make_preset",
]
