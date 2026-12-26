"""Modular 3-stage 8-bank ``bfloat8_b`` persistent Blackhole megakernel for RDT2-FM (``changh95/rdt2-base-p150``).

STRICT ZERO-UMD AT IMPORT TIME: importing ``tt_lerobot.megakernel.rdt2`` never imports ``ttnn``.
"""

from .config import (
    RDT2CompiledPreset,
    RDT2Preprocessor,
    RDT2RuntimeRequest,
    make_preset,
)
from .model import RDT2Megakernel, rdt2_kernel_digest

__all__ = [
    "RDT2CompiledPreset",
    "RDT2Megakernel",
    "RDT2Preprocessor",
    "RDT2RuntimeRequest",
    "make_preset",
    "rdt2_kernel_digest",
]
