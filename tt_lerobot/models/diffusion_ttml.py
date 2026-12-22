"""Native Tenstorrent Blackhole ``ttml`` implementation of LeRobot's ``DiffusionPolicy`` (1D Conditional U-Net).

Mirrors unmodified upstream ``lerobot.policies.diffusion.modeling_diffusion.DiffusionConditionalUnet1d`` 1:1:
  - ``DiffusionSinusoidalPosEmb`` + 2-layer Mish timestep MLP
  - Encoder ``down_modules`` (2× ``DiffusionConditionalResidualBlock1d`` + stride-2 ``Conv1d`` downsample)
  - Bottleneck ``mid_modules`` (2× ``DiffusionConditionalResidualBlock1d``)
  - Decoder ``up_modules`` (skip-concat + 2× ``DiffusionConditionalResidualBlock1d`` + stride-2 ``ConvTranspose1d``)
  - ``final_conv`` (``Conv1d -> GroupNorm -> Mish -> Conv1d(1)``)
  - Exact FiLM conditioning (scale + bias OR bias-only modulation), ``GroupNorm`` via flattened
    ``ttml.ops.layernorm.layernorm``, exact analytical ``Mish`` autograd, and im2col/col2im 1D
    convolutions backed by native Blackhole ``LinearLayer`` TILE matmuls.
  - Supports both frozen and hybrid trainable ``DiffusionRgbEncoder`` (ResNet18 + SpatialSoftmax),
    DDPM/DDIM denoising inference, and 1:1 bidirectional weight load/export to unmodified ``DiffusionPolicy``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.autograd.function import Function, FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.ops.losses import masked_mse_loss


@dataclass
class DiffusionTTMLConfig:
    action_dim: int = 2
    horizon: int = 16
    global_cond_dim: int = 132
    down_dims: Tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True

    @classmethod
    def from_diffusion_policy(cls, pt_policy) -> "DiffusionTTMLConfig":
        cfg = pt_policy.config
        unet = pt_policy.diffusion.unet
        cond_dim = int(unet.down_modules[0][0].cond_encoder[1].in_features)
        global_cond_dim = cond_dim - int(cfg.diffusion_step_embed_dim)
        return cls(
            action_dim=int(cfg.action_feature.shape[0]),
            horizon=int(cfg.horizon),
            global_cond_dim=global_cond_dim,
            down_dims=tuple(int(d) for d in cfg.down_dims),
            kernel_size=int(cfg.kernel_size),
            n_groups=int(cfg.n_groups),
            diffusion_step_embed_dim=int(cfg.diffusion_step_embed_dim),
            use_film_scale_modulation=bool(cfg.use_film_scale_modulation),
        )


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    tensor.set_value(uploaded.get_value())


def _read_param(tensor: ttml.autograd.Tensor) -> np.ndarray:
    mesh = ttml.maybe_mesh()
    if mesh is not None and mesh.num_devices() > 1:
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
        full = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        n_dev = mesh.num_devices()
        return np.array(full[: full.shape[0] // n_dev], dtype=np.float32, copy=True)
    return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32, copy=True)


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray] = None) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], weight[None, None, :, :])
    if bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], bias[None, None, None, :])


def _get_linear(layer: LinearLayer) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    w = _read_param(params[w_key])[0, 0]
    b_keys = [k for k in params if k.endswith("bias")]
    b = _read_param(params[b_keys[0]])[0, 0, 0] if b_keys else None
    return w, b


# ---------------------------------------------------------------------------
# Custom Differentiable Primitives: Mish, GroupNorm1d, Im2Col1d, Col2Im1d
# ---------------------------------------------------------------------------


class _MishFunction(Function):
    """Exact differentiable Mish(x) = x * tanh(softplus(x)) on Blackhole ttnn."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        xv = x.get_value()
        sp = ttnn.softplus(xv)
        t = ttnn.tanh(sp)
        out = ttnn.multiply(xv, t)
        ctx.save_for_backward(xv, t)
        return out

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        xv, t = ctx.saved_tensors
        sig = ttnn.sigmoid(xv)
        # mish'(x) = t + x * sigmoid(x) * (1 - t^2)
        one_minus_t2 = ttnn.subtract(1.0, ttnn.multiply(t, t))
        deriv = ttnn.add(t, ttnn.multiply(xv, ttnn.multiply(sig, one_minus_t2)))
        return ttnn.multiply(grad_output, deriv)


def mish(x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    return _MishFunction.apply(x)


class _ToGroups1dFunction(Function):
    """Reshape [B, 1, T, C] -> [B, 1, G, T * (C // G)] so LayerNorm computes exact GroupNorm."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor, n_groups: int):
        xv = x.get_value()
        b, _, t, c = [int(d) for d in xv.shape]
        cg = c // n_groups
        ctx.meta = (b, t, c, n_groups, cg)
        rm = ttnn.to_layout(xv, ttnn.ROW_MAJOR_LAYOUT)
        r = ttnn.reshape(rm, (b, t, n_groups, cg))
        p = ttnn.permute(r, (0, 2, 1, 3))
        flat = ttnn.reshape(p, (b, 1, n_groups, t * cg))
        return ttnn.to_layout(flat, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        b, t, c, n_groups, cg = ctx.meta
        rm = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        r = ttnn.reshape(rm, (b, n_groups, t, cg))
        p = ttnn.permute(r, (0, 2, 1, 3))
        back = ttnn.reshape(p, (b, 1, t, c))
        return ttnn.to_layout(back, ttnn.TILE_LAYOUT)


class _FromGroups1dFunction(Function):
    """Inverse of _ToGroups1dFunction: [B, 1, G, T * (C // G)] -> [B, 1, T, C]."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor, t_len: int, n_groups: int):
        xv = x.get_value()
        b, _, g, tcg = [int(d) for d in xv.shape]
        cg = tcg // t_len
        c = g * cg
        ctx.meta = (b, t_len, c, g, cg)
        rm = ttnn.to_layout(xv, ttnn.ROW_MAJOR_LAYOUT)
        r = ttnn.reshape(rm, (b, g, t_len, cg))
        p = ttnn.permute(r, (0, 2, 1, 3))
        out = ttnn.reshape(p, (b, 1, t_len, c))
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        b, t_len, c, g, cg = ctx.meta
        rm = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        r = ttnn.reshape(rm, (b, t_len, g, cg))
        p = ttnn.permute(r, (0, 2, 1, 3))
        back = ttnn.reshape(p, (b, 1, g, t_len * cg))
        return ttnn.to_layout(back, ttnn.TILE_LAYOUT)


class _GroupNorm1d(AbstractModuleBase):
    """Exact PyTorch ``nn.GroupNorm(n_groups, num_channels)`` on ``[B, 1, T, C]``."""

    def __init__(self, n_groups: int, num_channels: int) -> None:
        super().__init__()
        self.n_groups = n_groups
        self.num_channels = num_channels
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, num_channels), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, num_channels), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self._unit_cache: Dict[int, Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = {}

    def _unit_ln_params(self, width: int) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        if width not in self._unit_cache:
            g = ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, width), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
            g.set_requires_grad(False)
            b = ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, width), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
            b.set_requires_grad(False)
            self._unit_cache[width] = (g, b)
        return self._unit_cache[width]

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        t_len = int(x.shape()[2])
        grouped = _ToGroups1dFunction.apply(x, self.n_groups)
        width = int(grouped.shape()[3])
        ug, ub = self._unit_ln_params(width)
        normed = ttml.ops.layernorm.layernorm(grouped, ug, ub)
        y = _FromGroups1dFunction.apply(normed, t_len, self.n_groups)
        return ttml.ops.binary.add(ttml.ops.binary.mul(y, self.weight.tensor), self.bias.tensor)

    def load_from_torch(self, gn: torch.nn.GroupNorm) -> None:
        _upload_param(self.weight.tensor, gn.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.bias.tensor, gn.bias.detach().float().cpu().numpy()[None, None, None, :])

    def export_to_torch(self, gn: torch.nn.GroupNorm) -> None:
        w = _read_param(self.weight.tensor)[0, 0, 0]
        b = _read_param(self.bias.tensor)[0, 0, 0]
        with torch.no_grad():
            gn.weight.copy_(torch.from_numpy(w).to(dtype=gn.weight.dtype))
            gn.bias.copy_(torch.from_numpy(b).to(dtype=gn.bias.dtype))


class _Im2Col1dFunction(Function):
    """Differentiable 1D im2col: ``[B, 1, T, C] -> [B, 1, T_out, K * C]``."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor, kernel_size: int, stride: int, padding: int):
        xv = x.get_value()
        b, _, t_in, c = [int(d) for d in xv.shape]
        t_out = (t_in + 2 * padding - kernel_size) // stride + 1
        ctx.meta = (b, t_in, c, t_out, kernel_size, stride, padding)

        rm = ttnn.to_layout(xv, ttnn.ROW_MAJOR_LAYOUT)
        if padding > 0:
            rm = ttnn.pad(rm, ((0, 0), (0, 0), (padding, padding), (0, 0)), 0.0)
        slices = []
        for k in range(kernel_size):
            end = k + (t_out - 1) * stride + 1
            sl = ttnn.slice(rm, [0, 0, k, 0], [b, 1, end, c], [1, 1, stride, 1])
            slices.append(sl)
        out = ttnn.concat(slices, dim=3)
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        b, t_in, c, t_out, kernel_size, stride, padding = ctx.meta
        rm = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        t_pad = t_in + 2 * padding
        # Accumulate shifted slices in ROW_MAJOR (T is small: 4..64)
        acc = None
        for k in range(kernel_size):
            gk = ttnn.slice(rm, [0, 0, 0, k * c], [b, 1, t_out, (k + 1) * c], [1, 1, 1, 1])
            if stride == 1:
                padded_gk = ttnn.pad(gk, ((0, 0), (0, 0), (k, t_pad - k - t_out), (0, 0)), 0.0)
            else:
                # Upsample stride-s grad by inserting (stride-1) zeros between positions via reshape+pad
                g_exp = ttnn.reshape(gk, (b, t_out, 1, c))
                g_exp = ttnn.pad(g_exp, ((0, 0), (0, 0), (0, stride - 1), (0, 0)), 0.0)
                g_up = ttnn.reshape(g_exp, (b, 1, t_out * stride, c))
                valid_len = (t_out - 1) * stride + 1
                g_up = ttnn.slice(g_up, [0, 0, 0, 0], [b, 1, valid_len, c], [1, 1, 1, 1])
                padded_gk = ttnn.pad(g_up, ((0, 0), (0, 0), (k, t_pad - k - valid_len), (0, 0)), 0.0)
            acc = padded_gk if acc is None else ttnn.add(acc, padded_gk)
        if padding > 0:
            acc = ttnn.slice(acc, [0, 0, padding, 0], [b, 1, padding + t_in, c], [1, 1, 1, 1])
        return ttnn.to_layout(acc, ttnn.TILE_LAYOUT)


class _Col2Im1dFunction(Function):
    """Differentiable 1D col2im (for ConvTranspose1d): ``[B, 1, T_in, K * C] -> [B, 1, T_out, C]``."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor, kernel_size: int, stride: int, padding: int):
        xv = x.get_value()
        b, _, t_in, kc = [int(d) for d in xv.shape]
        c = kc // kernel_size
        t_out = (t_in - 1) * stride - 2 * padding + kernel_size
        t_pad = t_out + 2 * padding
        ctx.meta = (b, t_in, c, t_out, kernel_size, stride, padding)

        rm = ttnn.to_layout(xv, ttnn.ROW_MAJOR_LAYOUT)
        acc = None
        for k in range(kernel_size):
            xk = ttnn.slice(rm, [0, 0, 0, k * c], [b, 1, t_in, (k + 1) * c], [1, 1, 1, 1])
            if stride == 1:
                padded_xk = ttnn.pad(xk, ((0, 0), (0, 0), (k, t_pad - k - t_in), (0, 0)), 0.0)
            else:
                x_exp = ttnn.reshape(xk, (b, t_in, 1, c))
                x_exp = ttnn.pad(x_exp, ((0, 0), (0, 0), (0, stride - 1), (0, 0)), 0.0)
                x_up = ttnn.reshape(x_exp, (b, 1, t_in * stride, c))
                valid_len = (t_in - 1) * stride + 1
                x_up = ttnn.slice(x_up, [0, 0, 0, 0], [b, 1, valid_len, c], [1, 1, 1, 1])
                padded_xk = ttnn.pad(x_up, ((0, 0), (0, 0), (k, t_pad - k - valid_len), (0, 0)), 0.0)
            acc = padded_xk if acc is None else ttnn.add(acc, padded_xk)
        if padding > 0:
            acc = ttnn.slice(acc, [0, 0, padding, 0], [b, 1, padding + t_out, c], [1, 1, 1, 1])
        return ttnn.to_layout(acc, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        b, t_in, c, t_out, kernel_size, stride, padding = ctx.meta
        rm = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        if padding > 0:
            rm = ttnn.pad(rm, ((0, 0), (0, 0), (padding, padding), (0, 0)), 0.0)
        slices = []
        for k in range(kernel_size):
            end = k + (t_in - 1) * stride + 1
            sl = ttnn.slice(rm, [0, 0, k, 0], [b, 1, end, c], [1, 1, stride, 1])
            slices.append(sl)
        out = ttnn.concat(slices, dim=3)
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT)


class _Conv1d(AbstractModuleBase):
    """Exact ``nn.Conv1d`` on ``[B, 1, T, C]`` via im2col + Blackhole ``LinearLayer``."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.linear = LinearLayer(in_channels * kernel_size, out_channels, True)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        if self.kernel_size == 1 and self.stride == 1 and self.padding == 0:
            return self.linear(x)
        cols = _Im2Col1dFunction.apply(x, self.kernel_size, self.stride, self.padding)
        return self.linear(cols)

    def load_from_torch(self, conv: torch.nn.Conv1d) -> None:
        # PyTorch Conv1d weight: [C_out, C_in, K] -> [C_out, K, C_in] -> [C_out, K * C_in]
        w = conv.weight.detach().float().cpu().numpy().transpose(0, 2, 1).reshape(self.out_channels, -1)
        b = conv.bias.detach().float().cpu().numpy() if conv.bias is not None else np.zeros(self.out_channels, dtype=np.float32)
        _set_linear(self.linear, w, b)

    def export_to_torch(self, conv: torch.nn.Conv1d) -> None:
        w, b = _get_linear(self.linear)
        w_pt = w.reshape(self.out_channels, self.kernel_size, self.in_channels).transpose(0, 2, 1)
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w_pt).to(dtype=conv.weight.dtype))
            if conv.bias is not None and b is not None:
                conv.bias.copy_(torch.from_numpy(b).to(dtype=conv.bias.dtype))


class _ConvTranspose1d(AbstractModuleBase):
    """Exact ``nn.ConvTranspose1d`` on ``[B, 1, T, C]`` via Blackhole ``LinearLayer`` + col2im."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 2, padding: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.linear = LinearLayer(in_channels, out_channels * kernel_size, False)
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, out_channels), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        cols = self.linear(x)
        y = _Col2Im1dFunction.apply(cols, self.kernel_size, self.stride, self.padding)
        return ttml.ops.binary.add(y, self.bias.tensor)

    def load_from_torch(self, conv: torch.nn.ConvTranspose1d) -> None:
        # PyTorch ConvTranspose1d weight: [C_in, C_out, K] -> [K, C_out, C_in] -> [K * C_out, C_in]
        w = conv.weight.detach().float().cpu().numpy().transpose(2, 1, 0).reshape(-1, self.in_channels)
        _set_linear(self.linear, w, None)
        b = conv.bias.detach().float().cpu().numpy() if conv.bias is not None else np.zeros(self.out_channels, dtype=np.float32)
        _upload_param(self.bias.tensor, b[None, None, None, :])

    def export_to_torch(self, conv: torch.nn.ConvTranspose1d) -> None:
        w, _ = _get_linear(self.linear)
        w_pt = w.reshape(self.kernel_size, self.out_channels, self.in_channels).transpose(2, 1, 0)
        b = _read_param(self.bias.tensor)[0, 0, 0]
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w_pt).to(dtype=conv.weight.dtype))
            if conv.bias is not None:
                conv.bias.copy_(torch.from_numpy(b).to(dtype=conv.bias.dtype))


# ---------------------------------------------------------------------------
# Diffusion U-Net 1D Blocks
# ---------------------------------------------------------------------------


class _Conv1dBlock(AbstractModuleBase):
    """Conv1d -> GroupNorm -> Mish."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int, n_groups: int = 8) -> None:
        super().__init__()
        self.conv = _Conv1d(in_c, out_c, kernel_size, stride=1, padding=kernel_size // 2)
        self.gn = _GroupNorm1d(n_groups, out_c)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return mish(self.gn(self.conv(x)))

    def load_from_torch(self, blk) -> None:
        self.conv.load_from_torch(blk.block[0])
        self.gn.load_from_torch(blk.block[1])

    def export_to_torch(self, blk) -> None:
        self.conv.export_to_torch(blk.block[0])
        self.gn.export_to_torch(blk.block[1])


class _ConditionalResidualBlock1d(AbstractModuleBase):
    """Exact mirror of ``DiffusionConditionalResidualBlock1d``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int,
        n_groups: int,
        use_film_scale_modulation: bool,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_film_scale_modulation = use_film_scale_modulation
        self.conv1 = _Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups)
        cond_out = out_channels * 2 if use_film_scale_modulation else out_channels
        self.cond_linear = LinearLayer(cond_dim, cond_out, True)
        self.conv2 = _Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups)
        self.residual_conv = _Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x: ttml.autograd.Tensor, cond: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        out = self.conv1(x)
        cond_emb = self.cond_linear(mish(cond))  # [B, 1, 1, cond_out]
        if self.use_film_scale_modulation:
            scale = ttml.ops.reshape.slice(cond_emb, 3, 0, self.out_channels)
            bias = ttml.ops.reshape.slice(cond_emb, 3, self.out_channels, self.out_channels * 2)
            out = ttml.ops.binary.add(ttml.ops.binary.mul(out, scale), bias)
        else:
            out = ttml.ops.binary.add(out, cond_emb)
        out = self.conv2(out)
        res = self.residual_conv(x) if self.residual_conv is not None else x
        return ttml.ops.binary.add(out, res)

    def load_from_torch(self, blk) -> None:
        self.conv1.load_from_torch(blk.conv1)
        _set_linear(
            self.cond_linear,
            blk.cond_encoder[1].weight.detach().float().cpu().numpy(),
            blk.cond_encoder[1].bias.detach().float().cpu().numpy(),
        )
        self.conv2.load_from_torch(blk.conv2)
        if self.residual_conv is not None:
            self.residual_conv.load_from_torch(blk.residual_conv)

    def export_to_torch(self, blk) -> None:
        self.conv1.export_to_torch(blk.conv1)
        w, b = _get_linear(self.cond_linear)
        with torch.no_grad():
            blk.cond_encoder[1].weight.copy_(torch.from_numpy(w).to(dtype=blk.cond_encoder[1].weight.dtype))
            blk.cond_encoder[1].bias.copy_(torch.from_numpy(b).to(dtype=blk.cond_encoder[1].bias.dtype))
        self.conv2.export_to_torch(blk.conv2)
        if self.residual_conv is not None:
            self.residual_conv.export_to_torch(blk.residual_conv)


class DiffusionUnet1dTTML(AbstractModuleBase):
    """Full ``DiffusionConditionalUnet1d`` on Blackhole ``ttml``."""

    def __init__(self, cfg: DiffusionTTMLConfig) -> None:
        super().__init__()
        self.config = cfg
        d_step = cfg.diffusion_step_embed_dim
        cond_dim = d_step + cfg.global_cond_dim

        self.step_fc1 = LinearLayer(d_step, d_step * 4, True)
        self.step_fc2 = LinearLayer(d_step * 4, d_step, True)

        in_out = [(cfg.action_dim, cfg.down_dims[0])] + list(zip(cfg.down_dims[:-1], cfg.down_dims[1:], strict=True))
        self.down_res1 = ModuleList([])
        self.down_res2 = ModuleList([])
        self.down_sample = ModuleList([])
        self._has_downsample: List[bool] = []
        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx >= (len(in_out) - 1)
            self.down_res1.append(
                _ConditionalResidualBlock1d(dim_in, dim_out, cond_dim, cfg.kernel_size, cfg.n_groups, cfg.use_film_scale_modulation)
            )
            self.down_res2.append(
                _ConditionalResidualBlock1d(dim_out, dim_out, cond_dim, cfg.kernel_size, cfg.n_groups, cfg.use_film_scale_modulation)
            )
            self._has_downsample.append(not is_last)
            if not is_last:
                self.down_sample.append(_Conv1d(dim_out, dim_out, 3, stride=2, padding=1))

        mid_dim = cfg.down_dims[-1]
        self.mid_blocks = ModuleList(
            [
                _ConditionalResidualBlock1d(mid_dim, mid_dim, cond_dim, cfg.kernel_size, cfg.n_groups, cfg.use_film_scale_modulation),
                _ConditionalResidualBlock1d(mid_dim, mid_dim, cond_dim, cfg.kernel_size, cfg.n_groups, cfg.use_film_scale_modulation),
            ]
        )

        self.up_res1 = ModuleList([])
        self.up_res2 = ModuleList([])
        self.up_sample = ModuleList([])
        self._has_upsample: List[bool] = []
        for idx, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            is_last = idx >= (len(in_out) - 1)
            self.up_res1.append(
                _ConditionalResidualBlock1d(dim_in * 2, dim_out, cond_dim, cfg.kernel_size, cfg.n_groups, cfg.use_film_scale_modulation)
            )
            self.up_res2.append(
                _ConditionalResidualBlock1d(dim_out, dim_out, cond_dim, cfg.kernel_size, cfg.n_groups, cfg.use_film_scale_modulation)
            )
            self._has_upsample.append(not is_last)
            if not is_last:
                self.up_sample.append(_ConvTranspose1d(dim_out, dim_out, 4, stride=2, padding=1))

        self.final_block = _Conv1dBlock(cfg.down_dims[0], cfg.down_dims[0], cfg.kernel_size, n_groups=cfg.n_groups)
        self.final_proj = _Conv1d(cfg.down_dims[0], cfg.action_dim, 1)

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        timestep_sin_emb: ttml.autograd.Tensor,
        global_cond: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """Predict noise or sample ``[B, 1, horizon, action_dim]``."""
        t_emb = self.step_fc2(mish(self.step_fc1(timestep_sin_emb)))  # [B, 1, 1, d_step]
        cond = ttml.ops.reshape.concat([t_emb, global_cond], 3) if global_cond is not None else t_emb

        x = noisy_actions
        skips: List[ttml.autograd.Tensor] = []
        ds_idx = 0
        for i in range(len(self.down_res1)):
            x = self.down_res1[i](x, cond)
            x = self.down_res2[i](x, cond)
            skips.append(x)
            if self._has_downsample[i]:
                x = self.down_sample[ds_idx](x)
                ds_idx += 1

        for mb in self.mid_blocks:
            x = mb(x, cond)

        us_idx = 0
        for i in range(len(self.up_res1)):
            skip = skips.pop()
            x = ttml.ops.reshape.concat([x, skip], 3)
            x = self.up_res1[i](x, cond)
            x = self.up_res2[i](x, cond)
            if self._has_upsample[i]:
                x = self.up_sample[us_idx](x)
                us_idx += 1

        return self.final_proj(self.final_block(x))

    def load_from_diffusion_policy(self, pt_policy) -> None:
        unet = pt_policy.diffusion.unet
        _set_linear(
            self.step_fc1,
            unet.diffusion_step_encoder[1].weight.detach().float().cpu().numpy(),
            unet.diffusion_step_encoder[1].bias.detach().float().cpu().numpy(),
        )
        _set_linear(
            self.step_fc2,
            unet.diffusion_step_encoder[3].weight.detach().float().cpu().numpy(),
            unet.diffusion_step_encoder[3].bias.detach().float().cpu().numpy(),
        )
        ds_idx = 0
        for i, (r1, r2, ds) in enumerate(unet.down_modules):
            self.down_res1[i].load_from_torch(r1)
            self.down_res2[i].load_from_torch(r2)
            if self._has_downsample[i]:
                self.down_sample[ds_idx].load_from_torch(ds)
                ds_idx += 1
        for tt_m, pt_m in zip(self.mid_blocks, unet.mid_modules, strict=True):
            tt_m.load_from_torch(pt_m)
        us_idx = 0
        for i, (r1, r2, us) in enumerate(unet.up_modules):
            self.up_res1[i].load_from_torch(r1)
            self.up_res2[i].load_from_torch(r2)
            if self._has_upsample[i]:
                self.up_sample[us_idx].load_from_torch(us)
                us_idx += 1
        self.final_block.load_from_torch(unet.final_conv[0])
        self.final_proj.load_from_torch(unet.final_conv[1])

    def export_to_diffusion_policy(self, pt_policy) -> None:
        unet = pt_policy.diffusion.unet
        for tt_l, pt_l in ((self.step_fc1, unet.diffusion_step_encoder[1]), (self.step_fc2, unet.diffusion_step_encoder[3])):
            w, b = _get_linear(tt_l)
            with torch.no_grad():
                pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
                pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))
        ds_idx = 0
        for i, (r1, r2, ds) in enumerate(unet.down_modules):
            self.down_res1[i].export_to_torch(r1)
            self.down_res2[i].export_to_torch(r2)
            if self._has_downsample[i]:
                self.down_sample[ds_idx].export_to_torch(ds)
                ds_idx += 1
        for tt_m, pt_m in zip(self.mid_blocks, unet.mid_modules, strict=True):
            tt_m.export_to_torch(pt_m)
        us_idx = 0
        for i, (r1, r2, us) in enumerate(unet.up_modules):
            self.up_res1[i].export_to_torch(r1)
            self.up_res2[i].export_to_torch(r2)
            if self._has_upsample[i]:
                self.up_sample[us_idx].export_to_torch(us)
                us_idx += 1
        self.final_block.export_to_torch(unet.final_conv[0])
        self.final_proj.export_to_torch(unet.final_conv[1])

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}


def diffusion_sinusoidal_pos_emb(timesteps: np.ndarray, dim: int) -> np.ndarray:
    """Exact match to ``DiffusionSinusoidalPosEmb(dim)(timesteps)`` returning ``[B, 1, 1, dim]`` float32."""
    half_dim = dim // 2
    scale = math.log(10000.0) / float(half_dim - 1)
    freqs = np.exp(np.arange(half_dim, dtype=np.float32) * -scale)
    args = timesteps.astype(np.float32)[:, None] * freqs[None, :]
    emb = np.concatenate([np.sin(args), np.cos(args)], axis=-1)
    return emb[:, None, None, :]


def extract_diffusion_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    eps: Optional[torch.Tensor] = None,
    timesteps: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
    train_encoder: bool = False,
) -> Dict[str, Any]:
    """Prepare Blackhole ``ttml`` tensors for one ``DiffusionPolicy`` training step."""
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    cfg = pt_policy.config
    dm = pt_policy.diffusion
    batch_local = dict(batch)
    if cfg.image_features and OBS_IMAGES not in batch_local:
        batch_local[OBS_IMAGES] = torch.stack([batch_local[k] for k in cfg.image_features], dim=-4)

    def _upload(arr: np.ndarray, requires_grad: bool = False) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.array(arr, dtype=np.float32, copy=True, order="C"),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            dp_mapper,
        )
        t.set_requires_grad(requires_grad)
        return t

    grad_ctx = torch.enable_grad() if train_encoder else torch.no_grad()
    with grad_ctx:
        global_cond_pt = dm._prepare_global_conditioning(batch_local)  # [B, global_cond_dim]

    with torch.no_grad():
        trajectory = batch_local[ACTION].float()
        bsize = int(trajectory.shape[0])
        if eps is None:
            eps = torch.randn_like(trajectory)
        if timesteps is None:
            timesteps = torch.randint(0, dm.noise_scheduler.config.num_train_timesteps, (bsize,)).long()
        noisy = dm.noise_scheduler.add_noise(trajectory, eps, timesteps)
        target = eps if cfg.prediction_type == "epsilon" else trajectory

        t_sin = diffusion_sinusoidal_pos_emb(timesteps.cpu().numpy(), int(cfg.diffusion_step_embed_dim))
        loss_mask_np = np.ones((bsize, 1, int(cfg.horizon), int(cfg.action_feature.shape[0])), dtype=np.float32)
        if cfg.do_mask_loss_for_padding and "action_is_pad" in batch_local:
            valid = (~batch_local["action_is_pad"].bool()).cpu().numpy().astype(np.float32)
            loss_mask_np *= valid[:, None, :, None]

        dp_size = ttml.mesh().axis_size("dp") if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
        if sample_weights is not None:
            from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

            loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
        else:
            valid_per_shard = float(loss_mask_np.sum()) / float(dp_size)

    return {
        "noisy_actions": _upload(noisy.float().cpu().numpy()[:, None, :, :]),
        "target": _upload(target.float().cpu().numpy()[:, None, :, :]),
        "timestep_sin_emb": _upload(t_sin),
        "global_cond": _upload(global_cond_pt.detach().float().cpu().numpy()[:, None, None, :], requires_grad=train_encoder),
        "global_cond_pt": global_cond_pt if train_encoder else None,
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_per_shard,
        "eps": eps,
        "timesteps": timesteps,
    }


def backward_diffusion_encoder(
    global_cond_tt: ttml.autograd.Tensor,
    global_cond_pt: Optional[torch.Tensor],
    *,
    chips: int = 1,
    grad_composer: Any = None,
) -> None:
    """Propagate Blackhole ``d_global_cond`` back into host PyTorch ``DiffusionRgbEncoder``."""
    if global_cond_pt is None:
        return
    grad_ttnn = global_cond_tt.get_grad()
    if chips > 1 and grad_composer is not None:
        d_cond = ttnn.to_torch(grad_ttnn, mesh_composer=grad_composer).float()[:, 0, 0, :] / float(chips)
    else:
        d_cond = ttnn.to_torch(grad_ttnn).float()[:, 0, 0, :]
    global_cond_pt.backward(d_cond.to(device=global_cond_pt.device, dtype=global_cond_pt.dtype))
