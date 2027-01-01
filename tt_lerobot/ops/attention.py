"""VLA attention wrapper over ttml scaled_dot_product_attention_composite."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import ttml
import ttnn
from ttml.autograd import Function, FunctionContext


class _SplitHeadsPadFn(Function):
    """Split ``[B, 1, S, H*hd] -> [B, H, S, hd_pad]`` for non-32-multiple ``head_dim`` (e.g. hd=48)."""

    @staticmethod
    def forward(
        ctx: FunctionContext, x: ttml.autograd.Tensor, num_heads: int, head_dim: int, hd_pad: int
    ) -> ttnn.Tensor:
        sh = list(x.shape())
        B, S = int(sh[0]), int(sh[2])
        ctx.meta = (B, S, int(num_heads), int(head_dim), int(hd_pad))
        t = ttnn.to_layout(x.get_value(), ttnn.ROW_MAJOR_LAYOUT)
        t = ttnn.reshape(t, (B, S, int(num_heads), int(head_dim)))
        t = ttnn.permute(t, (0, 2, 1, 3))
        if hd_pad > head_dim:
            t = ttnn.pad(t, [(0, 0), (0, 0), (0, 0), (0, int(hd_pad - head_dim))], 0.0)
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor) -> ttnn.Tensor:
        B, S, H, hd, hd_pad = ctx.meta
        g = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        if hd_pad > hd:
            g = ttnn.slice(g, [0, 0, 0, 0], [B, H, S, hd])
        g = ttnn.permute(g, (0, 2, 1, 3))
        g = ttnn.reshape(g, (B, 1, S, H * hd))
        return ttnn.to_layout(g, ttnn.TILE_LAYOUT)


class _FuseHeadsUnpadFn(Function):
    """Inverse of ``_SplitHeadsPadFn``: ``[B, H, S, hd_pad] -> [B, 1, S, H*hd]``."""

    @staticmethod
    def forward(
        ctx: FunctionContext, x: ttml.autograd.Tensor, num_heads: int, head_dim: int, hd_pad: int
    ) -> ttnn.Tensor:
        sh = list(x.shape())
        B, S = int(sh[0]), int(sh[2])
        ctx.meta = (B, S, int(num_heads), int(head_dim), int(hd_pad))
        t = ttnn.to_layout(x.get_value(), ttnn.ROW_MAJOR_LAYOUT)
        if hd_pad > head_dim:
            t = ttnn.slice(t, [0, 0, 0, 0], [B, int(num_heads), S, int(head_dim)])
        t = ttnn.permute(t, (0, 2, 1, 3))
        t = ttnn.reshape(t, (B, 1, S, int(num_heads) * int(head_dim)))
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor) -> ttnn.Tensor:
        B, S, H, hd, hd_pad = ctx.meta
        g = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        g = ttnn.reshape(g, (B, S, H, hd))
        g = ttnn.permute(g, (0, 2, 1, 3))
        if hd_pad > hd:
            g = ttnn.pad(g, [(0, 0), (0, 0), (0, 0), (0, int(hd_pad - hd))], 0.0)
        return ttnn.to_layout(g, ttnn.TILE_LAYOUT)


def split_heads_any(x: ttml.autograd.Tensor, num_heads: int, head_dim: int) -> Tuple[ttml.autograd.Tensor, int]:
    """Split heads for any ``head_dim`` (tile-padding to 32-multiple when needed, e.g. hd=48)."""
    if head_dim % 32 == 0:
        return ttml.ops.multi_head_utils.split_heads(x, num_heads), head_dim
    hd_pad = ((head_dim + 31) // 32) * 32
    return _SplitHeadsPadFn.apply(x, num_heads, head_dim, hd_pad), hd_pad


def fuse_heads_any(x: ttml.autograd.Tensor, num_heads: int, head_dim: int, hd_pad: int) -> ttml.autograd.Tensor:
    """Inverse of ``split_heads_any``."""
    if hd_pad == head_dim:
        return ttml.ops.multi_head_utils.heads_fusion(x)
    return _FuseHeadsUnpadFn.apply(x, num_heads, head_dim, hd_pad)


def vla_sdpa_any(
    q_proj_out: ttml.autograd.Tensor,
    k_proj_out: ttml.autograd.Tensor,
    v_proj_out: ttml.autograd.Tensor,
    mask: ttml.autograd.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> ttml.autograd.Tensor:
    """Multi-head SDPA supporting both 32-aligned and non-32-aligned ``head_dim`` (e.g. 48)."""
    q, hd_pad = split_heads_any(q_proj_out, num_heads, head_dim)
    k, _ = split_heads_any(k_proj_out, num_heads, head_dim)
    v, _ = split_heads_any(v_proj_out, num_heads, head_dim)
    if hd_pad != head_dim:
        q = ttml.ops.binary.mul(q, math.sqrt(float(hd_pad) / float(head_dim)))
    return fuse_heads_any(vla_sdpa(q, k, v, mask), num_heads, head_dim, hd_pad)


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
