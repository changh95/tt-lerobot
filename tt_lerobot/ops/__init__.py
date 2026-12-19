"""Robotics training ops built on ttml (tt-train) for Blackhole."""

from .attention import vla_sdpa
from .losses import masked_l1_loss, masked_mse_loss
from .mlp import GeGLUMLP, SwiGLUMLP
from .norms import AdaRMSNorm, GemmaRMSNorm, gated_residual
from .padding import pad_dim_to_multiple, unpad_dim
from .rope import (
    apply_hf_rope,
    build_hf_rope_cos_sin,
    make_rope_positions,
    repermute_ttml_qk_cols,
    repermute_ttml_qk_rows,
    unpermute_hf_qk_cols,
    unpermute_hf_qk_rows,
)
from .safetensors_io import load_safetensors_anon_ram

__all__ = [
    "AdaRMSNorm",
    "GemmaRMSNorm",
    "GeGLUMLP",
    "SwiGLUMLP",
    "apply_hf_rope",
    "build_hf_rope_cos_sin",
    "gated_residual",
    "load_safetensors_anon_ram",
    "make_rope_positions",
    "masked_l1_loss",
    "masked_mse_loss",
    "pad_dim_to_multiple",
    "repermute_ttml_qk_cols",
    "repermute_ttml_qk_rows",
    "unpad_dim",
    "unpermute_hf_qk_cols",
    "unpermute_hf_qk_rows",
    "vla_sdpa",
]
