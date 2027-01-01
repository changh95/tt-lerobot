"""Normalization layers for VLA models (GemmaRMSNorm, PiGemma AdaRMSNorm, gated residual)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, Parameter


def gated_residual(
    x: ttml.autograd.Tensor,
    y: ttml.autograd.Tensor,
    gate: Optional[ttml.autograd.Tensor],
) -> ttml.autograd.Tensor:
    """Gated residual: x + y when gate is None, else x + y * gate."""
    if gate is None:
        return ttml.ops.binary.add(x, y)
    return ttml.ops.binary.add(x, ttml.ops.binary.mul(y, gate))


class GemmaRMSNorm(AbstractModuleBase):
    """Gemma-style RMSNorm: ``rms_norm(x) * (1.0 + weight)`` with zero-initialized weight.

    Matches HuggingFace ``GemmaRMSNorm`` and ``PiGemmaRMSNorm(cond_dim=None)`` exactly.
    """

    def __init__(self, dim: int, eps: float = 1e-6, use_composite: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.use_composite = use_composite
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, dim), dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
        )
        self._ones = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, dim), dtype=np.float32),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
        )
        self._ones.set_requires_grad(False)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        effective_gamma = ttml.ops.binary.add(self._ones, self.weight.tensor)
        if self.use_composite:
            return ttml.ops.rmsnorm.rmsnorm_composite(x, effective_gamma, self.eps)
        return ttml.ops.rmsnorm.rmsnorm(x, effective_gamma, self.eps)


class AdaRMSNorm(AbstractModuleBase):
    """Adaptive RMSNorm matching LeRobot's ``PiGemmaRMSNorm(cond_dim=...)`` for π0.5.

    Computes:
      normed = rms_norm(x, gamma=1, eps=eps)
      scale, shift, gate = chunk(dense(cond), 3, dim=-1)
      out = normed * (1 + scale) + shift
      return out, gate

    Supports both shared-per-sample ``cond`` of shape ``[B, 1, 1, cond_dim]`` and
    per-token ``cond`` of shape ``[B, 1, S, cond_dim]`` (for training-time RTC).
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        eps: float = 1e-6,
        use_composite: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.eps = eps
        self.use_composite = use_composite

        self.dense = LinearLayer(
            cond_dim,
            dim * 3,
            has_bias=True,
            weight_init=ttml.init.zeros(),
            bias_init=ttml.init.zeros(),
        )
        self._ones_dim = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, dim), dtype=np.float32),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
        )
        self._ones_dim.set_requires_grad(False)

    def forward(
        self,
        x: ttml.autograd.Tensor,
        cond: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        if self.use_composite:
            normed = ttml.ops.rmsnorm.rmsnorm_composite(x, self._ones_dim, self.eps)
        else:
            normed = ttml.ops.rmsnorm.rmsnorm(x, self._ones_dim, self.eps)

        mod = self.dense(cond)  # [B, 1, 1 or S, 3 * dim]
        scale = ttml.ops.reshape.slice(mod, -1, 0, self.dim)
        shift = ttml.ops.reshape.slice(mod, -1, self.dim, 2 * self.dim)
        gate = ttml.ops.reshape.slice(mod, -1, 2 * self.dim, 3 * self.dim)

        one_plus_scale = ttml.ops.binary.add(scale, self._ones_dim)
        out = ttml.ops.binary.add(ttml.ops.binary.mul(normed, one_plus_scale), shift)
        return out, gate


class StandardRMSNorm(AbstractModuleBase):
    """Standard Llama / Qwen / LFM2 / Wan RMSNorm: ``rms_norm(x, eps) * weight`` (ones-initialized).

    When ``elementwise_affine=False``, multiplies by fixed non-trainable ``1.0``.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = Parameter(
                ttml.autograd.Tensor.from_numpy(
                    np.ones((1, 1, 1, self.dim), dtype=np.float32),
                    ttnn.Layout.TILE,
                    ttnn.DataType.BFLOAT16,
                )
            )
            self._ones = None
        else:
            self.weight = None
            self._ones = ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, self.dim), dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
            self._ones.set_requires_grad(False)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        gamma = self.weight.tensor if self.weight is not None else self._ones
        return ttml.ops.rmsnorm.rmsnorm(x, gamma, self.eps)


class NonAffineLayerNorm(AbstractModuleBase):
    """Non-affine LayerNorm (``elementwise_affine=False``) for Wan2.2 / DiT blocks."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self._ones = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, self.dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._zeros = ttml.autograd.Tensor.from_numpy(
            np.zeros((1, 1, 1, self.dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones.set_requires_grad(False)
        self._zeros.set_requires_grad(False)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.layernorm.layernorm(x, self._ones, self._zeros)


class AffineLayerNorm(AbstractModuleBase):
    """Trainable affine LayerNorm (``elementwise_affine=True``) for Wan2.2 / DiT blocks."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, self.dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, self.dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.layernorm.layernorm(x, self.weight.tensor, self.bias.tensor)
