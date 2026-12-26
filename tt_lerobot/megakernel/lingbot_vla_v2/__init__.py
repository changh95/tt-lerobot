"""Self-contained 100% on-device persistent Blackhole megakernel for LeRobot v0.7.1 ``lingbot_vla_v2``.

Strict Zero-UMD at import time: importing this package NEVER imports ``ttnn``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import LingBotVLAv2CompiledPreset, LingBotVLAv2Preprocessor, LingBotVLAv2RuntimeRequest
    from .model import LingBotVLAv2Megakernel, LingBotVLAv2Output

__all__ = [
    "LingBotVLAv2CompiledPreset",
    "LingBotVLAv2Megakernel",
    "LingBotVLAv2Output",
    "LingBotVLAv2Preprocessor",
    "LingBotVLAv2RuntimeRequest",
    "make_preset",
]


def __getattr__(name: str) -> Any:
    if name in ("LingBotVLAv2CompiledPreset", "LingBotVLAv2Preprocessor", "LingBotVLAv2RuntimeRequest", "make_preset"):
        from . import config

        return getattr(config, name)
    if name in ("LingBotVLAv2Megakernel", "LingBotVLAv2Output"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
