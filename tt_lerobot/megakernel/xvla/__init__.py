"""X-VLA (``changh95/xvla-base-p150``) 100% on-device 3-stage persistent Blackhole megakernel.

Strict ZERO-UMD at import time: importing this package never imports ``ttnn``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "XVLAMegakernel",
    "XVLAPrediction",
    "XVLACompiledPreset",
    "XVLAFoldedWeights",
    "load_xvla_weights",
    "xvla_kernel_digest",
]


def __getattr__(name: str) -> Any:
    if name in ("XVLAMegakernel", "XVLAPrediction", "xvla_kernel_digest"):
        from . import model

        return getattr(model, name)
    if name == "XVLACompiledPreset":
        from . import config

        return config.XVLACompiledPreset
    if name in ("XVLAFoldedWeights", "load_xvla_weights"):
        from . import weights

        return getattr(weights, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
