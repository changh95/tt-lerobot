"""100% on-device 3-stage persistent Blackhole megakernel for LeRobot ``eo1`` (``lerobot/eo1-base``).

Strict Zero-UMD at import time: importing this package never imports ``ttnn`` or opens any hardware device.
"""

from __future__ import annotations

from .config import (
    CHUNK_SIZE,
    DEFAULT_ENV_ACTION_DIM,
    DEFAULT_NUM_STEPS,
    DEFAULT_REPO,
    EO1CompiledPreset,
    EO1Preprocessor,
    EO1RuntimeRequest,
    MAX_ACTION_DIM,
    MAX_NUM_STEPS,
    MAX_STATE_DIM,
    NUM_CAMERAS,
    SUPPORTED_ACTION_BUCKETS,
    SUPPORTED_PROMPT_BUCKETS,
    choose_bucket,
    make_preset,
)
from .model import EO1Megakernel, eo1_kernel_digest
from .server import create_app
from .weights import EO1FoldedWeights, load_eo1_weights

__all__ = [
    "CHUNK_SIZE",
    "DEFAULT_ENV_ACTION_DIM",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_REPO",
    "EO1CompiledPreset",
    "EO1FoldedWeights",
    "EO1Megakernel",
    "EO1Preprocessor",
    "EO1RuntimeRequest",
    "MAX_ACTION_DIM",
    "MAX_NUM_STEPS",
    "MAX_STATE_DIM",
    "NUM_CAMERAS",
    "SUPPORTED_ACTION_BUCKETS",
    "SUPPORTED_PROMPT_BUCKETS",
    "choose_bucket",
    "create_app",
    "eo1_kernel_digest",
    "load_eo1_weights",
    "make_preset",
]
