"""Modular 3-stage 8-bank ``bfloat8_b`` persistent Blackhole megakernel for Wall-OSS-0.5 (``lerobot/wall-oss-0.5``).

STRICT ZERO-UMD AT IMPORT TIME: importing ``tt_lerobot.megakernel.wall_oss_05`` never imports ``ttnn``.
"""

from .config import (
    WallOSS05CompiledPreset,
    WallOSS05Preprocessor,
    WallOSS05RuntimeRequest,
    make_preset,
)
from .model import WallOSS05Megakernel, wall_oss_05_kernel_digest

__all__ = [
    "WallOSS05CompiledPreset",
    "WallOSS05Megakernel",
    "WallOSS05Preprocessor",
    "WallOSS05RuntimeRequest",
    "make_preset",
    "wall_oss_05_kernel_digest",
]
