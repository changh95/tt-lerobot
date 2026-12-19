"""Robotics loss functions on ttml (Flow-Matching masked MSE, masked L1)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import ttml
import ttnn
from ttml.autograd.function import Function, FunctionContext


def _tensor_volume(shape) -> int:
    vol = 1
    for d in shape:
        vol *= int(d)
    return vol


def masked_mse_loss(
    prediction: ttml.autograd.Tensor,
    target: ttml.autograd.Tensor,
    mask: Optional[ttml.autograd.Tensor] = None,
    valid_count: Optional[float] = None,
) -> ttml.autograd.Tensor:
    """Mean squared error over valid (unmasked) elements.

    Args:
        prediction: [B, 1, T, D] autograd tensor.
        target: [B, 1, T, D] target tensor (no grad required).
        mask: Optional [B, 1, T, D] float/bf16 tensor with 1.0 on valid positions and 0.0 on
            padded / clean-RTC-prefix positions.
        valid_count: Precomputed scalar count of valid elements (sum of mask). When provided,
            avoids an extra device-to-host sync to compute the denominator; otherwise computed
            as ``sum(mask)`` (clamped to >= 1.0).
    """
    if mask is None:
        return ttml.ops.loss.mse_loss(prediction, target, ttml.ops.ReduceType.MEAN)

    diff = ttml.ops.binary.sub(prediction, target)
    sq = ttml.ops.binary.mul(diff, diff)
    masked_sq = ttml.ops.binary.mul(sq, mask)
    total_vol = float(_tensor_volume(prediction.shape()))
    if valid_count is None:
        mask_mean = float(ttml.ops.unary.mean(mask).to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
        denom = max(mask_mean * total_vol, 1.0)
    else:
        denom = max(float(valid_count), 1.0)

    # mean(masked_sq) = sum(masked_sq) / total_vol -> multiply by (total_vol / denom)
    scale = total_vol / denom
    return ttml.ops.binary.mul(ttml.ops.unary.mean(masked_sq), scale)


class _AbsFunction(Function):
    """Differentiable elementwise |x| using ttnn primitives (for L1 loss)."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        ctx.save_for_backward(x.get_value())
        return ttnn.abs(x.get_value())

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        (x_val,) = ctx.saved_tensors
        sign = ttnn.sign(x_val)
        return ttnn.multiply(grad_output, sign)


def masked_l1_loss(
    prediction: ttml.autograd.Tensor,
    target: ttml.autograd.Tensor,
    mask: Optional[ttml.autograd.Tensor] = None,
    valid_count: Optional[float] = None,
) -> ttml.autograd.Tensor:
    """Mean L1 loss over valid elements (used by ACT and L1 action regression)."""
    diff = ttml.ops.binary.sub(prediction, target)
    abs_diff = _AbsFunction.apply(diff)
    if mask is None:
        return ttml.ops.unary.mean(abs_diff)

    masked_abs = ttml.ops.binary.mul(abs_diff, mask)
    total_vol = float(_tensor_volume(prediction.shape()))
    if valid_count is None:
        mask_mean = float(ttml.ops.unary.mean(mask).to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
        denom = max(mask_mean * total_vol, 1.0)
    else:
        denom = max(float(valid_count), 1.0)
    scale = total_vol / denom
    return ttml.ops.binary.mul(ttml.ops.unary.mean(masked_abs), scale)
