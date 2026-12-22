# SPDX-License-Identifier: Apache-2.0
"""FastWAM modular persistent Blackhole megakernel package (``changh95/fastwam-base-p150``)."""

from .config import (
    ACTION_DIM,
    ACTION_HORIZON,
    DEFAULT_BASE_WEIGHTS_REPO,
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_INFERENCE_SEED,
    DEFAULT_INSTRUCTION,
    DEFAULT_NUM_STEPS,
    DEFAULT_SIGMA_SHIFT,
    FastWAMCompiledPreset,
    FastWAMRuntimeRequest,
    N_ACTION_STEPS,
    PROPRIO_DIM,
    WAN22_DIFFUSERS_REPO,
    fastwam_kernel_digest,
    preset_metadata_dict,
)
from .model import FastWAMMegakernelModel
from .weights import FastWAMFoldedWeights, load_fastwam_weights

__all__ = [
    "ACTION_DIM",
    "ACTION_HORIZON",
    "DEFAULT_BASE_WEIGHTS_REPO",
    "DEFAULT_DEMO_WEIGHTS_REPO",
    "DEFAULT_INFERENCE_SEED",
    "DEFAULT_INSTRUCTION",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_SIGMA_SHIFT",
    "FastWAMCompiledPreset",
    "FastWAMFoldedWeights",
    "FastWAMMegakernelModel",
    "FastWAMRuntimeRequest",
    "N_ACTION_STEPS",
    "PROPRIO_DIM",
    "WAN22_DIFFUSERS_REPO",
    "fastwam_kernel_digest",
    "load_fastwam_weights",
    "preset_metadata_dict",
]
