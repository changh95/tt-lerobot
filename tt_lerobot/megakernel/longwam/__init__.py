# SPDX-License-Identifier: Apache-2.0
"""Modular 4-stage persistent Blackhole megakernel for Long-WAM (World Action Model)."""

from .config import (
    LongWAMCompiledPreset,
    LongWAMRuntimeRequest,
    longwam_kernel_digest,
    longwam_kernel_files,
)
from .model import LongWAMMegakernel, LongWAMPrediction

__all__ = [
    "LongWAMCompiledPreset",
    "LongWAMMegakernel",
    "LongWAMPrediction",
    "LongWAMRuntimeRequest",
    "longwam_kernel_digest",
    "longwam_kernel_files",
]
