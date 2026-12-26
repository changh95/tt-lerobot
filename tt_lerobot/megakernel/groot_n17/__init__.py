# SPDX-License-Identifier: Apache-2.0
"""100% persistent bfp8 Blackhole megakernel package for NVIDIA Isaac GR00T-N1.7-3B (DROID embodiment).

Strict zero-UMD invariant: importing this package never imports ``ttnn`` or claims any Tenstorrent device.
"""

from __future__ import annotations

from .config import (
    DEFAULT_EMBODIMENT,
    DEFAULT_NUM_STEPS,
    DEFAULT_WEIGHTS_REPO,
    DEFAULT_WEIGHTS_REVISION,
    GR00TN17CompiledPreset,
    GR00TN17Output,
    GR00TN17RuntimeRequest,
    groot_n17_kernel_digest,
    groot_n17_kernel_files,
)

__all__ = [
    "DEFAULT_EMBODIMENT",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_WEIGHTS_REPO",
    "DEFAULT_WEIGHTS_REVISION",
    "GR00TN17CompiledPreset",
    "GR00TN17Output",
    "GR00TN17RuntimeRequest",
    "GR00TN17Megakernel",
    "groot_n17_kernel_digest",
    "groot_n17_kernel_files",
]


def __getattr__(name: str):
    if name == "GR00TN17Megakernel":
        from .model import GR00TN17Megakernel

        return GR00TN17Megakernel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
