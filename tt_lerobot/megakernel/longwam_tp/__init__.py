# SPDX-License-Identifier: Apache-2.0
"""Multi-Chip Tensor-Parallel Long-WAM Blackhole Megakernel (``TP=2`` ``1x2`` & ``TP=4`` ``1x4`` Ring).

Strict zero-UMD guarantee at import time: importing this package never imports ``ttnn``.
"""

from __future__ import annotations

from .config import (
    LongWAMTPCompiledPreset,
    longwam_tp_kernel_digest,
    longwam_tp_kernel_files,
    make_tp_preset,
    tp_preset_metadata_dict,
)


def __getattr__(name: str):
    if name in ("LongWAMTPMegakernel", "LongWAMTPPrediction"):
        from . import model as _model

        return getattr(_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LongWAMTPCompiledPreset",
    "LongWAMTPMegakernel",
    "LongWAMTPPrediction",
    "longwam_tp_kernel_digest",
    "longwam_tp_kernel_files",
    "make_tp_preset",
    "tp_preset_metadata_dict",
]
