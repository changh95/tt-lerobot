"""VLA attention wrapper over ttml scaled_dot_product_attention_composite."""

from __future__ import annotations

import numpy as np
import ttml
import ttnn


def vla_sdpa(
    query: ttml.autograd.Tensor,
    key: ttml.autograd.Tensor,
    value: ttml.autograd.Tensor,
    mask: ttml.autograd.Tensor,
) -> ttml.autograd.Tensor:
    """Scaled dot-product attention for VLA joint self-attention and cross-attention.

    Supports:
      - Arbitrary 4D masks ``[B, 1, S_q, S_k]`` (1.0 = attend, 0.0 = mask out)
      - Grouped-Query Attention (``H_q % H_kv == 0``)
      - Unequal ``S_q`` and ``S_k`` (SmolVLA cross-attention)
      - Selective gradient skip when ``key`` / ``value`` have ``requires_grad=False``
        (SmolVLA ``train_expert_only`` and π0.5 ``knowledge_insulation``)
    """
    return ttml.ops.attention.scaled_dot_product_attention_composite(query, key, value, mask)


def make_attention_mask_tensor(
    att_2d_bool: np.ndarray,
    mapper=None,
) -> ttml.autograd.Tensor:
    """Convert a boolean ``[B, S_q, S_k]`` attention mask to ``[B, 1, S_q, S_k]`` BF16 TILE tensor.

    ``True`` -> ``1.0`` (allowed), ``False`` -> ``0.0`` (masked).
    """
    if att_2d_bool.ndim != 3:
        raise ValueError(f"Expected 3D [B, S_q, S_k] boolean mask, got shape {att_2d_bool.shape}")
    mask_f32 = att_2d_bool.astype(np.float32)[:, None, :, :]
    t = ttml.autograd.Tensor.from_numpy(mask_f32, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
    t.set_requires_grad(False)
    return t
