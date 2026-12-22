"""Modular persistent Blackhole megakernel package for DM0.5 (``lerobot/dm05_libero`` / ``lerobot/dm05_base``).

Three persistent ``ttnn.generic_op`` device programs captured in ONE Metal trace per prompt bucket:
  1. ``DM05_VISION``  (27L SigLIP-1152 @ 448x448 + PostLN + 2x2 AvgPool + mm_soft_emb_norm + Projection -> 256 tok/cam)
  2. ``DM05_PREFIX``  (Interleaved Text/Image Embedding + 34L Gemma3-4B Prefill w/ QK-Norm, 4x RMSNorm, Full/Sliding RoPE)
  3. ``DM05_EXPERT``  (34L Gemma3-1B AdaRMSNorm Action Expert w/ QK-Norm & Precomputed Time Modulators x N Euler Steps)
"""

from .config import DM05CompiledPreset, DM05Preprocessor, DM05RuntimeRequest, make_preset
from .model import DM05Megakernel, DM05Prediction, dm05_kernel_digest
from .weights import DM05FoldedWeights, load_dm05_weights

__all__ = [
    "DM05CompiledPreset",
    "DM05RuntimeRequest",
    "DM05Preprocessor",
    "DM05FoldedWeights",
    "DM05Megakernel",
    "DM05Prediction",
    "dm05_kernel_digest",
    "make_preset",
    "load_dm05_weights",
]
