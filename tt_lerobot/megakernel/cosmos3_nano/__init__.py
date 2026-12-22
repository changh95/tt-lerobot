"""Modular persistent Blackhole megakernel for NVIDIA Cosmos3-Nano (Qwen3-VL MoT)."""

from .config import (
    Cosmos3NanoCompiledPreset,
    cosmos3_nano_kernel_digest,
    make_preset,
)
from .model import Cosmos3NanoMegakernel, Cosmos3NanoPrediction
from .weights import Cosmos3NanoWeightsHandle, load_cosmos3_nano_weights

__all__ = [
    "Cosmos3NanoCompiledPreset",
    "Cosmos3NanoMegakernel",
    "Cosmos3NanoPrediction",
    "Cosmos3NanoWeightsHandle",
    "cosmos3_nano_kernel_digest",
    "load_cosmos3_nano_weights",
    "make_preset",
]
