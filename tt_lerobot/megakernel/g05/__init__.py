"""Modular persistent Blackhole megakernel for OpenGalaxea G0.5 (``lerobot/g05_libero``).

Stages captured into ONE Metal trace per prompt bucket:
  - Stage 1 (``G05_VISION``): 24L Qwen3.5 Vision Tower (batched across cameras, 2D axial RoPE,
    1-pass FlashAttn, GELU-tanh) + 2x2 PatchMerger (4096 -> 4096 -> 2048, exact GELU).
  - Stage 2 (``G05_PREFIX``): Proprio MLP + Multimodal Token Embed + 24L Hybrid Qwen3.5 VLM
    (18 GatedDeltaNet linear-attention layers with causal conv1d + L2-norm + chunked delta rule
    via Blackhole SFPU ``triangle_solve_tile`` + gated RMSNorm; 6 Full-Attention layers with
    Q-gate + QK-norm + partial M-RoPE + 1-pass FlashAttn) -> 6 persistent KV caches.
  - Stage 3 (``G05_EXPERT``): 24L Flow Action Expert (permanent-L1 residual, AdaRMS scale/shift/gate,
    Q-gate, QK-norm, partial RoPE, 18 self-only + 6 cross+self attention layers, SwiGLU) x runtime
    ``num_steps`` (1..16) Euler integration with ``action_dim_is_pad`` masking.
"""

from .config import (
    G05CompiledPreset,
    G05Preprocessor,
    G05RuntimeRequest,
    SUPPORTED_ACTION_BUCKETS,
    SUPPORTED_PROMPT_BUCKETS,
    make_preset,
)
from .model import G05Megakernel, G05Prediction, g05_kernel_digest
from .weights import G05FoldedWeights, load_g05_weights

__all__ = [
    "G05CompiledPreset",
    "G05FoldedWeights",
    "G05Megakernel",
    "G05Prediction",
    "G05Preprocessor",
    "G05RuntimeRequest",
    "SUPPORTED_ACTION_BUCKETS",
    "SUPPORTED_PROMPT_BUCKETS",
    "g05_kernel_digest",
    "load_g05_weights",
]
