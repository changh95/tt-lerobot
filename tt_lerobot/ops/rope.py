"""RoPE utilities for VLA models (SmolVLA head_dim=64 & π0.5 head_dim=256).

Provides two paths:
  1. Native HF half-split RoPE (``apply_hf_rope``): works for any even tile-aligned
     ``head_dim`` (including π0.5 ``head_dim=256``, where ``ttml.ops.rope``'s fused
     Llama kernel rejects ``fp32_dest_acc_en=True`` for ``head_dim > 128``), requires
     zero Q/K weight permutation at load/export time, and has automatic ``ttml`` autograd.
  2. Weight-permutation helpers (``unpermute_hf_qk_rows`` / ``repermute_ttml_qk_rows``)
     for calling ``ttml.ops.rope.rope`` directly when ``head_dim <= 128``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import ttml
import ttnn


def unpermute_hf_qk_rows(w: np.ndarray, num_heads: int) -> np.ndarray:
    """HF half-split ``[re_0..re_{d/2-1}, im_0..im_{d/2-1}]`` -> TTML interleaved ``[re_0, im_0, ...]``."""
    if w.ndim == 1:
        total = w.shape[0]
        head_dim = total // num_heads
        half = head_dim // 2
        return w.reshape(num_heads, 2, half).transpose(0, 2, 1).reshape(total)
    if w.ndim == 2:
        rows, cols = w.shape
        head_dim = rows // num_heads
        half = head_dim // 2
        return w.reshape(num_heads, 2, half, cols).transpose(0, 2, 1, 3).reshape(rows, cols)
    raise ValueError(f"Expected 1D or 2D weight, got shape {w.shape}")


def repermute_ttml_qk_rows(w: np.ndarray, num_heads: int) -> np.ndarray:
    """TTML interleaved ``[re_0, im_0, ...]`` -> HF half-split ``[re_0.., im_0..]``."""
    if w.ndim == 1:
        total = w.shape[0]
        head_dim = total // num_heads
        wv = w.reshape(num_heads, head_dim)
        return np.concatenate([wv[:, 0::2], wv[:, 1::2]], axis=1).reshape(total)
    if w.ndim == 2:
        rows, cols = w.shape
        head_dim = rows // num_heads
        wv = w.reshape(num_heads, head_dim, cols)
        return np.concatenate([wv[:, 0::2, :], wv[:, 1::2, :]], axis=1).reshape(rows, cols)
    raise ValueError(f"Expected 1D or 2D weight, got shape {w.shape}")


def unpermute_hf_qk_cols(w: np.ndarray, num_heads: int) -> np.ndarray:
    """Permute input columns of a linear weight consuming RoPE-rotated activations."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w.shape}")
    rows, cols = w.shape
    head_dim = cols // num_heads
    half = head_dim // 2
    return w.reshape(rows, num_heads, 2, half).transpose(0, 1, 3, 2).reshape(rows, cols)


def repermute_ttml_qk_cols(w: np.ndarray, num_heads: int) -> np.ndarray:
    """Inverse of ``unpermute_hf_qk_cols`` for HF checkpoint export."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w.shape}")
    rows, cols = w.shape
    head_dim = cols // num_heads
    wv = w.reshape(rows, num_heads, head_dim)
    return np.concatenate([wv[:, :, 0::2], wv[:, :, 1::2]], axis=2).reshape(rows, cols)


def make_rope_positions(
    position_ids: np.ndarray,
    mapper=None,
) -> ttml.ops.rope.RotaryEmbeddingPositions:
    """Build ``RotaryEmbeddingPositions`` from a 2D ``[B, S]`` integer numpy array."""
    if position_ids.ndim != 2:
        raise ValueError(f"position_ids must be 2D [B, S], got shape {position_ids.shape}")
    ids_u32 = np.ascontiguousarray(position_ids, dtype=np.uint32)
    t_ids = ttml.autograd.Tensor.from_numpy(
        ids_u32,
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
        mapper,
    )
    t_ids.set_requires_grad(False)
    return ttml.ops.rope.RotaryEmbeddingPositions(t_ids)


def build_hf_rope_cos_sin(
    position_ids: np.ndarray,
    head_dim: int,
    max_wavelength: float = 10_000.0,
    mapper=None,
) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
    """Compute half-dim ``(cos, sin)`` device tensors of shape ``[B, 1, S, head_dim // 2]``.

    Matches LeRobot's ``apply_rope`` / HuggingFace Gemma & Llama rotary embeddings exactly.
    Computed in float64 on host and uploaded once per batch (shared across all layers).
    """
    if position_ids.ndim != 2:
        raise ValueError(f"position_ids must be 2D [B, S], got shape {position_ids.shape}")
    d_half = head_dim // 2
    freq_exponents = (2.0 / head_dim) * np.arange(d_half, dtype=np.float64)
    timescale = max_wavelength**freq_exponents
    radians = position_ids.astype(np.float64)[:, None, :, None] / timescale[None, None, None, :]
    cos_np = np.ascontiguousarray(np.cos(radians), dtype=np.float32)
    sin_np = np.ascontiguousarray(np.sin(radians), dtype=np.float32)
    cos_t = ttml.autograd.Tensor.from_numpy(cos_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
    sin_t = ttml.autograd.Tensor.from_numpy(sin_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
    cos_t.set_requires_grad(False)
    sin_t.set_requires_grad(False)
    return cos_t, sin_t


def apply_hf_rope(
    x: ttml.autograd.Tensor,
    cos: ttml.autograd.Tensor,
    sin: ttml.autograd.Tensor,
) -> ttml.autograd.Tensor:
    """Apply HF half-split RoPE to ``x`` of shape ``[B, H, S, head_dim]`` with autograd.

    ``cos`` and ``sin`` have shape ``[B, 1, S, head_dim // 2]`` (broadcast over ``H``).
    Works for any ``head_dim`` (including ``head_dim=256`` in π0.5).
    """
    head_dim = int(x.shape()[-1])
    d_half = head_dim // 2
    x1 = ttml.ops.reshape.slice(x, -1, 0, d_half)
    x2 = ttml.ops.reshape.slice(x, -1, d_half, head_dim)
    out1 = ttml.ops.binary.sub(ttml.ops.binary.mul(x1, cos), ttml.ops.binary.mul(x2, sin))
    out2 = ttml.ops.binary.add(ttml.ops.binary.mul(x2, cos), ttml.ops.binary.mul(x1, sin))
    return ttml.ops.reshape.concat([out1, out2], -1)


def build_interleaved_j_matrix(head_dim: int) -> ttml.autograd.Tensor:
    """Build exact ``[1, 1, D, D]`` weight ``W = J^T`` for ``ttml.ops.linear.linear(x, W, None)``.

    Computes ``x @ W^T = x @ J`` mapping every adjacent pair ``(x_{2k}, x_{2k+1}) -> (-x_{2k+1}, x_{2k})``
    exactly in BF16 with zero rounding error and native ``ttml`` autograd backward.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for interleaved RoPE, got {head_dim}")
    w = np.zeros((head_dim, head_dim), dtype=np.float32)
    for k in range(0, head_dim, 2):
        # output row 2k   = -x_{2k+1}
        # output row 2k+1 = +x_{2k}
        w[k, k + 1] = -1.0
        w[k + 1, k] = 1.0
    t = ttml.autograd.Tensor.from_numpy(w[None, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    t.set_requires_grad(False)
    return t


def complex_freqs_to_interleaved_cos_sin(
    freqs_cos: np.ndarray,
    freqs_sin: np.ndarray,
    *,
    repeat_pairs: bool = True,
    mapper=None,
) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
    """Convert ``[B, S, D//2]`` (or ``[B, S, D]`` when ``repeat_pairs=False``) into ``[B, 1, S, D]`` tensors."""
    c = np.asarray(freqs_cos, dtype=np.float32)
    s = np.asarray(freqs_sin, dtype=np.float32)
    if c.ndim == 2:
        c = c[None, :, :]
        s = s[None, :, :]
    if repeat_pairs:
        c = np.repeat(c, 2, axis=-1)
        s = np.repeat(s, 2, axis=-1)
    cos_t = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(c[:, None, :, :]), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper
    )
    sin_t = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(s[:, None, :, :]), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper
    )
    cos_t.set_requires_grad(False)
    sin_t.set_requires_grad(False)
    return cos_t, sin_t


def apply_interleaved_rope(
    x: ttml.autograd.Tensor,
    cos_full: ttml.autograd.Tensor,
    sin_full: ttml.autograd.Tensor,
    j_mat: ttml.autograd.Tensor,
) -> ttml.autograd.Tensor:
    """Apply Wan2.2 / diffusers adjacent-pair complex RoPE to ``x`` of shape ``[B, H, S, D]``.

    Computes ``x * cos_full + (x @ J) * sin_full`` where ``cos_full, sin_full`` have shape
    ``[B, 1, S, D]`` with repeated pairs ``[c0, c0, c1, c1, ...]``.
    """
    x_rot = ttml.ops.linear.linear(x, j_mat, None)
    return ttml.ops.binary.add(ttml.ops.binary.mul(x, cos_full), ttml.ops.binary.mul(x_rot, sin_full))
