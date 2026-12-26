# SPDX-License-Identifier: Apache-2.0
"""VLA-JEPA modular persistent Blackhole megakernel package (strict zero-UMD at import time)."""

from __future__ import annotations

from .config import (
    ACTION_DIM,
    CHUNK_SIZE,
    DEFAULT_BUCKETS,
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_INSTRUCTION,
    DEFAULT_NUM_CAMERAS,
    DEFAULT_NUM_STEPS,
    DEFAULT_WEIGHTS_REPO,
    STEP_RANGE,
    VLAJEPACompiledPreset,
    VLAJEPAOutput,
    VLAJEPARuntimeRequest,
    vla_jepa_kernel_digest,
)

__all__ = [
    "ACTION_DIM",
    "CHUNK_SIZE",
    "DEFAULT_BUCKETS",
    "DEFAULT_DEMO_WEIGHTS_REPO",
    "DEFAULT_INSTRUCTION",
    "DEFAULT_NUM_CAMERAS",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_WEIGHTS_REPO",
    "STEP_RANGE",
    "VLAJEPACompiledPreset",
    "VLAJEPAMegakernel",
    "VLAJEPAOutput",
    "VLAJEPARuntimeRequest",
    "vla_jepa_kernel_digest",
]


def __getattr__(name: str):
    if name == "VLAJEPAMegakernel":
        from .model import VLAJEPAMegakernel

        return VLAJEPAMegakernel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
