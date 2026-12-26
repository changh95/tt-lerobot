"""Native Blackhole ``ttml`` backend for LeRobot's ``TDMPCPolicy`` (Track 5B).

Ports the full Task-Oriented Latent Dynamics (TOLD) world model (``TDMPCTOLD``) and
Model Predictive Path Integral / Cross-Entropy Method (MPPI/CEM) planner from LeRobot v0.7.1
``TDMPCPolicy`` natively onto Tenstorrent Blackhole ``ttml``:
  - **``TDMPCTOLDTTMLConfig.from_tdmpc_policy(pt_policy)``**: Supports both keypoint/state
    (``lerobot/pusht_keypoints``) and image+state (``lerobot/pusht``) ``TDMPCPolicy`` configs.
  - **``TDMPCTOLDTTML``**: Native Blackhole ``ttml`` TOLD architecture:
      * Observation encoders (``state_enc``, ``env_state_enc``, and ``image_proj`` with exact
        hybrid autograd bridge into host ``Conv2d`` stem when images are present)
      * Latent dynamics ``dynamics`` (``[z, a] -> z_next`` with LayerNorm + Mish + Sigmoid)
      * Reward predictor ``reward`` (``[z, a] -> r``)
      * Policy head ``pi`` (``z -> tanh(a)``)
      * State-action Q-ensemble ``Qs`` (``q_ensemble_size`` LayerNorm + Tanh + ELU MLPs)
      * State value head ``V`` (FOWM expectile-regressed value head)
      * Target TOLD EMA network (``target_model``) with drift-free FP32-shadow EMA sync
      * Bidirectional lossless checkpoint load/export (``load_from_tdmpc_policy`` /
        ``export_to_tdmpc_policy``)
  - **``compute_tdmpc_loss``**: Exact horizon-5 TOLD training loss on Blackhole (consistency MSE,
    reward MSE, Q-ensemble TD MSE, V expectile regression, and advantage-weighted policy loss
    with stop-grad targets and padding masks).
  - **``TTTDMPCInferenceEngine`` & ``attach_tt_tdmpc(policy)``**: Vectorized on-device Blackhole
    CEM/MPPI planner keeping latent rollouts and Q-ensemble evaluations resident on Blackhole.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

import einops
import numpy as np
import torch
import ttml
import ttnn
from ttml.autograd import Function, FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, read_param_any_topology


# ---------------------------------------------------------------------------
# Differentiable Blackhole Tensix SFPU unary & expectile activations
# ---------------------------------------------------------------------------


class _SigmoidFn(Function):
    """Exact differentiable Sigmoid on Blackhole Tensix SFPU (FP32 backward avoids BF16 cancellation)."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        xv = x.get_value()
        ctx.save_for_backward(xv)
        return ttnn.sigmoid(xv)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        (xv,) = ctx.saved_tensors
        x_f32 = ttnn.typecast(xv, ttnn.float32)
        g_f32 = ttnn.typecast(grad_output, ttnn.float32)
        y_f32 = ttnn.sigmoid(x_f32)
        d_f32 = ttnn.multiply(g_f32, ttnn.multiply(y_f32, ttnn.rsub(y_f32, 1.0)))
        return ttnn.typecast(d_f32, grad_output.dtype)


class _TanhFn(Function):
    """Exact differentiable Tanh on Blackhole Tensix SFPU (FP32 backward avoids BF16 1-y^2=0 cancellation)."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        xv = x.get_value()
        ctx.save_for_backward(xv)
        return ttnn.tanh(xv)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        (xv,) = ctx.saved_tensors
        x_f32 = ttnn.typecast(xv, ttnn.float32)
        g_f32 = ttnn.typecast(grad_output, ttnn.float32)
        y_f32 = ttnn.tanh(x_f32)
        d_f32 = ttnn.multiply(g_f32, ttnn.rsub(ttnn.square(y_f32), 1.0))
        return ttnn.typecast(d_f32, grad_output.dtype)


class _ELUFn(Function):
    """Exact differentiable ELU (alpha=1.0) on Blackhole Tensix SFPU."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        xv = x.get_value()
        ctx.save_for_backward(xv)
        return ttnn.elu(xv, alpha=1.0)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        (xv,) = ctx.saved_tensors
        pos = ttnn.gtz(xv)
        # Clamp x <= 0 before exp to prevent inf/NaN on positive entries before where()
        neg_deriv = ttnn.exp(ttnn.minimum(xv, 0.0))
        deriv = ttnn.where(pos, 1.0, neg_deriv)
        return ttnn.multiply(grad_output, deriv)


class _MishFn(Function):
    """Exact differentiable Mish: x * tanh(softplus(x)) on Blackhole Tensix SFPU (FP32 backward)."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        xv = x.get_value()
        ctx.save_for_backward(xv)
        return ttnn.mish(xv)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        (xv,) = ctx.saved_tensors
        x_f32 = ttnn.typecast(xv, ttnn.float32)
        g_f32 = ttnn.typecast(grad_output, ttnn.float32)
        sp = ttnn.softplus(x_f32)
        tsp = ttnn.tanh(sp)
        sig = ttnn.sigmoid(x_f32)
        sech2 = ttnn.rsub(ttnn.square(tsp), 1.0)
        deriv = ttnn.add(tsp, ttnn.multiply(x_f32, ttnn.multiply(sig, sech2)))
        return ttnn.typecast(ttnn.multiply(g_f32, deriv), grad_output.dtype)


class _ExpectileSqFn(Function):
    """Exact differentiable expectile squared loss: where(diff > 0, tau, 1 - tau) * diff^2."""

    @staticmethod
    def forward(ctx: FunctionContext, diff: ttml.autograd.Tensor, tau: float):
        dv = diff.get_value()
        w = ttnn.where(ttnn.gtz(dv), float(tau), float(1.0 - tau))
        ctx.save_for_backward(dv, w)
        return ttnn.multiply(w, ttnn.square(dv))

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        dv, w = ctx.saved_tensors
        return ttnn.multiply(grad_output, ttnn.multiply(2.0, ttnn.multiply(w, dv)))


def tt_sigmoid(x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    return _SigmoidFn.apply(x)


def tt_tanh(x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    return _TanhFn.apply(x)


def tt_elu(x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    return _ELUFn.apply(x)


def tt_mish(x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    return _MishFn.apply(x)


def tt_expectile_sq(diff: ttml.autograd.Tensor, tau: float) -> ttml.autograd.Tensor:
    return _ExpectileSqFn.apply(diff, float(tau))


# ---------------------------------------------------------------------------
# Tensor upload / parameter sync helpers
# ---------------------------------------------------------------------------


def _upload_bf16(arr: np.ndarray, *, dp_mapper: Any = None, requires_grad: bool = False) -> ttml.autograd.Tensor:
    t = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
        dp_mapper,
    )
    t.set_requires_grad(requires_grad)
    return t


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    tensor.set_value(uploaded.get_value())


def _set_linear(layer: LinearLayer, pt_lin: torch.nn.Linear) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], pt_lin.weight.detach().float().cpu().numpy()[None, None, :, :])
    if pt_lin.bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], pt_lin.bias.detach().float().cpu().numpy()[None, None, None, :])


def _export_linear(layer: Any, pt_lin: torch.nn.Linear) -> None:
    w, b = get_linear_merged(layer)
    with torch.no_grad():
        pt_lin.weight.copy_(torch.from_numpy(w).to(device=pt_lin.weight.device, dtype=pt_lin.weight.dtype))
        if b is not None and pt_lin.bias is not None:
            pt_lin.bias.copy_(torch.from_numpy(b).to(device=pt_lin.bias.device, dtype=pt_lin.bias.dtype))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TDMPCTOLDTTMLConfig:
    """Architecture and loss configuration for Blackhole ``TDMPCTOLDTTML``."""

    latent_dim: int = 50
    action_dim: int = 2
    mlp_dim: int = 512
    q_ensemble_size: int = 5
    state_encoder_hidden_dim: int = 256
    image_encoder_hidden_dim: int = 32
    state_dim: Optional[int] = None
    env_state_dim: Optional[int] = None
    image_flat_dim: Optional[int] = None
    image_key: Optional[str] = None
    horizon: int = 5
    discount: float = 0.9
    reward_coeff: float = 0.5
    expectile_weight: float = 0.9
    value_coeff: float = 0.1
    consistency_coeff: float = 20.0
    advantage_scaling: float = 3.0
    pi_coeff: float = 0.5
    temporal_decay_coeff: float = 0.5
    target_model_momentum: float = 0.995
    max_random_shift_ratio: float = 0.0476

    @classmethod
    def from_tdmpc_policy(cls, pt_policy: Any) -> "TDMPCTOLDTTMLConfig":
        cfg = pt_policy.config
        action_ft = cfg.action_feature
        if action_ft is None:
            raise ValueError("TDMPCPolicy requires an action output feature.")
        state_dim = int(cfg.robot_state_feature.shape[0]) if cfg.robot_state_feature is not None else None
        env_state_dim = int(cfg.env_state_feature.shape[0]) if cfg.env_state_feature is not None else None
        image_flat_dim = None
        image_key = None
        if cfg.image_features:
            image_key = next(iter(cfg.image_features))
            image_flat_dim = int(pt_policy.model._encoder.image_enc_layers[9].in_features)
        return cls(
            latent_dim=int(cfg.latent_dim),
            action_dim=int(action_ft.shape[0]),
            mlp_dim=int(cfg.mlp_dim),
            q_ensemble_size=int(cfg.q_ensemble_size),
            state_encoder_hidden_dim=int(cfg.state_encoder_hidden_dim),
            image_encoder_hidden_dim=int(cfg.image_encoder_hidden_dim),
            state_dim=state_dim,
            env_state_dim=env_state_dim,
            image_flat_dim=image_flat_dim,
            image_key=image_key,
            horizon=int(cfg.horizon),
            discount=float(cfg.discount),
            reward_coeff=float(cfg.reward_coeff),
            expectile_weight=float(cfg.expectile_weight),
            value_coeff=float(cfg.value_coeff),
            consistency_coeff=float(cfg.consistency_coeff),
            advantage_scaling=float(cfg.advantage_scaling),
            pi_coeff=float(cfg.pi_coeff),
            temporal_decay_coeff=float(cfg.temporal_decay_coeff),
            target_model_momentum=float(cfg.target_model_momentum),
            max_random_shift_ratio=float(cfg.max_random_shift_ratio),
        )


# ---------------------------------------------------------------------------
# TOLD submodules on Blackhole ttml
# ---------------------------------------------------------------------------


class _LayerNorm(AbstractModuleBase):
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

    def load_from_torch(self, ln: torch.nn.LayerNorm) -> None:
        _upload_param(self.weight.tensor, ln.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.bias.tensor, ln.bias.detach().float().cpu().numpy()[None, None, None, :])

    def export_to_torch(self, ln: torch.nn.LayerNorm) -> None:
        w = read_param_any_topology(self.weight.tensor).reshape(self.dim)
        b = read_param_any_topology(self.bias.tensor).reshape(self.dim)
        with torch.no_grad():
            ln.weight.copy_(torch.from_numpy(w).to(device=ln.weight.device, dtype=ln.weight.dtype))
            ln.bias.copy_(torch.from_numpy(b).to(device=ln.bias.device, dtype=ln.bias.dtype))


class _TDMPCVectorEncoder(AbstractModuleBase):
    """Exact mirror of ``state_enc_layers`` / ``env_state_enc_layers``."""

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.fc1 = LinearLayer(in_dim, hidden_dim, True)
        self.fc2 = LinearLayer(hidden_dim, latent_dim, True)
        self.ln = _LayerNorm(latent_dim)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = tt_elu(self.fc1(x))
        return tt_sigmoid(self.ln(self.fc2(h)))

    def load_from_torch(self, seq: torch.nn.Sequential) -> None:
        _set_linear(self.fc1, seq[0])
        _set_linear(self.fc2, seq[2])
        self.ln.load_from_torch(seq[3])

    def export_to_torch(self, seq: torch.nn.Sequential) -> None:
        _export_linear(self.fc1, seq[0])
        _export_linear(self.fc2, seq[2])
        self.ln.export_to_torch(seq[3])


class _TDMPCImageHead(AbstractModuleBase):
    """Exact mirror of ``image_enc_layers[9:12]`` (Linear -> LayerNorm -> Sigmoid)."""

    def __init__(self, flat_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.fc = LinearLayer(flat_dim, latent_dim, True)
        self.ln = _LayerNorm(latent_dim)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return tt_sigmoid(self.ln(self.fc(x)))

    def load_from_torch(self, seq: torch.nn.Sequential) -> None:
        _set_linear(self.fc, seq[9])
        self.ln.load_from_torch(seq[10])

    def export_to_torch(self, seq: torch.nn.Sequential) -> None:
        _export_linear(self.fc, seq[9])
        self.ln.export_to_torch(seq[10])


class _TDMPCDynamicsMLP(AbstractModuleBase):
    """Exact mirror of ``TDMPCTOLD._dynamics``."""

    def __init__(self, in_dim: int, mlp_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.fc1 = LinearLayer(in_dim, mlp_dim, True)
        self.ln1 = _LayerNorm(mlp_dim)
        self.fc2 = LinearLayer(mlp_dim, mlp_dim, True)
        self.ln2 = _LayerNorm(mlp_dim)
        self.fc3 = LinearLayer(mlp_dim, latent_dim, True)
        self.ln3 = _LayerNorm(latent_dim)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = tt_mish(self.ln1(self.fc1(x)))
        h = tt_mish(self.ln2(self.fc2(h)))
        return tt_sigmoid(self.ln3(self.fc3(h)))

    def load_from_torch(self, seq: torch.nn.Sequential) -> None:
        _set_linear(self.fc1, seq[0])
        self.ln1.load_from_torch(seq[1])
        _set_linear(self.fc2, seq[3])
        self.ln2.load_from_torch(seq[4])
        _set_linear(self.fc3, seq[6])
        self.ln3.load_from_torch(seq[7])

    def export_to_torch(self, seq: torch.nn.Sequential) -> None:
        _export_linear(self.fc1, seq[0])
        self.ln1.export_to_torch(seq[1])
        _export_linear(self.fc2, seq[3])
        self.ln2.export_to_torch(seq[4])
        _export_linear(self.fc3, seq[6])
        self.ln3.export_to_torch(seq[7])


class _TDMPCMishMLP(AbstractModuleBase):
    """Exact mirror of ``TDMPCTOLD._reward`` (out_dim=1) and ``TDMPCTOLD._pi`` (out_dim=action_dim)."""

    def __init__(self, in_dim: int, mlp_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = LinearLayer(in_dim, mlp_dim, True)
        self.ln1 = _LayerNorm(mlp_dim)
        self.fc2 = LinearLayer(mlp_dim, mlp_dim, True)
        self.ln2 = _LayerNorm(mlp_dim)
        self.fc3 = LinearLayer(mlp_dim, out_dim, True)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = tt_mish(self.ln1(self.fc1(x)))
        h = tt_mish(self.ln2(self.fc2(h)))
        return self.fc3(h)

    def load_from_torch(self, seq: torch.nn.Sequential) -> None:
        _set_linear(self.fc1, seq[0])
        self.ln1.load_from_torch(seq[1])
        _set_linear(self.fc2, seq[3])
        self.ln2.load_from_torch(seq[4])
        _set_linear(self.fc3, seq[6])

    def export_to_torch(self, seq: torch.nn.Sequential) -> None:
        _export_linear(self.fc1, seq[0])
        self.ln1.export_to_torch(seq[1])
        _export_linear(self.fc2, seq[3])
        self.ln2.export_to_torch(seq[4])
        _export_linear(self.fc3, seq[6])


class _TDMPCValueMLP(AbstractModuleBase):
    """Exact mirror of ``TDMPCTOLD._Qs[k]`` and ``TDMPCTOLD._V``."""

    def __init__(self, in_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.fc1 = LinearLayer(in_dim, mlp_dim, True)
        self.ln1 = _LayerNorm(mlp_dim)
        self.fc2 = LinearLayer(mlp_dim, mlp_dim, True)
        self.fc3 = LinearLayer(mlp_dim, 1, True)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = tt_tanh(self.ln1(self.fc1(x)))
        h = tt_elu(self.fc2(h))
        return self.fc3(h)

    def load_from_torch(self, seq: torch.nn.Sequential) -> None:
        _set_linear(self.fc1, seq[0])
        self.ln1.load_from_torch(seq[1])
        _set_linear(self.fc2, seq[3])
        _set_linear(self.fc3, seq[5])

    def export_to_torch(self, seq: torch.nn.Sequential) -> None:
        _export_linear(self.fc1, seq[0])
        self.ln1.export_to_torch(seq[1])
        _export_linear(self.fc2, seq[3])
        _export_linear(self.fc3, seq[5])


# ---------------------------------------------------------------------------
# Full TDMPCTOLDTTML World Model (+ EMA Target TOLD)
# ---------------------------------------------------------------------------


class TDMPCTOLDTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` implementation of LeRobot's ``TDMPCTOLD`` (+ target EMA model)."""

    def __init__(self, config: TDMPCTOLDTTMLConfig, *, include_target: bool = True) -> None:
        super().__init__()
        self.config = config
        za_dim = config.latent_dim + config.action_dim

        self.state_enc = (
            _TDMPCVectorEncoder(config.state_dim, config.state_encoder_hidden_dim, config.latent_dim)
            if config.state_dim is not None
            else None
        )
        self.env_state_enc = (
            _TDMPCVectorEncoder(config.env_state_dim, config.state_encoder_hidden_dim, config.latent_dim)
            if config.env_state_dim is not None
            else None
        )
        self.image_proj = (
            _TDMPCImageHead(config.image_flat_dim, config.latent_dim)
            if config.image_flat_dim is not None
            else None
        )

        self.dynamics = _TDMPCDynamicsMLP(za_dim, config.mlp_dim, config.latent_dim)
        self.reward = _TDMPCMishMLP(za_dim, config.mlp_dim, 1)
        self.pi = _TDMPCMishMLP(config.latent_dim, config.mlp_dim, config.action_dim)
        self.Qs = ModuleList([_TDMPCValueMLP(za_dim, config.mlp_dim) for _ in range(config.q_ensemble_size)])
        self.V = _TDMPCValueMLP(config.latent_dim, config.mlp_dim)

        # Keep target_model in a plain list so AbstractModuleBase does NOT register it in self.parameters().
        self._target_box: List["TDMPCTOLDTTML"] = []
        self._target_shadow_fp32: Dict[str, np.ndarray] = {}
        if include_target:
            targ = TDMPCTOLDTTML(config, include_target=False)
            targ.eval()
            for p in targ.parameters().values():
                p.set_requires_grad(False)
            self._target_box.append(targ)

    @property
    def target_model(self) -> Optional["TDMPCTOLDTTML"]:
        return self._target_box[0] if self._target_box else None

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    # --- Weight loading / exporting (1:1 LeRobot checkpoint parity) ---

    def load_from_torch_told(self, pt_told: Any) -> None:
        if self.state_enc is not None:
            self.state_enc.load_from_torch(pt_told._encoder.state_enc_layers)
        if self.env_state_enc is not None:
            self.env_state_enc.load_from_torch(pt_told._encoder.env_state_enc_layers)
        if self.image_proj is not None:
            self.image_proj.load_from_torch(pt_told._encoder.image_enc_layers)
        self.dynamics.load_from_torch(pt_told._dynamics)
        self.reward.load_from_torch(pt_told._reward)
        self.pi.load_from_torch(pt_told._pi)
        for tt_q, pt_q in zip(self.Qs, pt_told._Qs, strict=True):
            tt_q.load_from_torch(pt_q)
        self.V.load_from_torch(pt_told._V)

    def export_to_torch_told(self, pt_told: Any) -> None:
        if self.state_enc is not None:
            self.state_enc.export_to_torch(pt_told._encoder.state_enc_layers)
        if self.env_state_enc is not None:
            self.env_state_enc.export_to_torch(pt_told._encoder.env_state_enc_layers)
        if self.image_proj is not None:
            self.image_proj.export_to_torch(pt_told._encoder.image_enc_layers)
        self.dynamics.export_to_torch(pt_told._dynamics)
        self.reward.export_to_torch(pt_told._reward)
        self.pi.export_to_torch(pt_told._pi)
        for tt_q, pt_q in zip(self.Qs, pt_told._Qs, strict=True):
            tt_q.export_to_torch(pt_q)
        self.V.export_to_torch(pt_told._V)

    def _init_target_shadow_from_device(self) -> None:
        targ = self.target_model
        if targ is None:
            return
        self._target_shadow_fp32 = {k: read_param_any_topology(p) for k, p in targ.parameters().items()}

    def load_from_tdmpc_policy(self, pt_policy: Any) -> None:
        self.load_from_torch_told(pt_policy.model)
        targ = self.target_model
        if targ is not None:
            targ.load_from_torch_told(pt_policy.model_target)
            self._init_target_shadow_from_device()

    def export_to_tdmpc_policy(self, pt_policy: Any) -> None:
        self.export_to_torch_told(pt_policy.model)
        targ = self.target_model
        if targ is not None:
            targ.export_to_torch_told(pt_policy.model_target)

    def update_target_ema(self, alpha: Optional[float] = None, pt_policy: Any = None) -> None:
        """Update target TOLD weights via exact FP32-shadow EMA: ``target <- alpha * target + (1 - alpha) * live``."""
        targ = self.target_model
        if targ is None:
            return
        a = float(self.config.target_model_momentum if alpha is None else alpha)
        one_minus_a = 1.0 - a
        live_params = self.parameters()
        targ_params = targ.parameters()
        if not self._target_shadow_fp32:
            self._init_target_shadow_fp32()
        for k, p_live in live_params.items():
            w_live = read_param_any_topology(p_live)
            w_prev = self._target_shadow_fp32.get(k)
            w_new = w_live.copy() if w_prev is None else (a * w_prev + one_minus_a * w_live).astype(np.float32)
            self._target_shadow_fp32[k] = w_new
            _upload_param(targ_params[k], w_new)

        # Also sync host image conv stem EMA when image encoder is present
        if pt_policy is not None and self.image_proj is not None:
            live_conv = pt_policy.model._encoder.image_enc_layers[:9]
            targ_conv = pt_policy.model_target._encoder.image_enc_layers[:9]
            with torch.no_grad():
                for p_ema, p_live in zip(targ_conv.parameters(), live_conv.parameters(), strict=True):
                    p_ema.mul_(a).add_(p_live.data.to(dtype=p_ema.dtype), alpha=one_minus_a)

    # --- Forward primitives (shape-agnostic across [1,1,N,D] and [B,1,T,D]) ---

    def encode(
        self,
        *,
        image_flat: Optional[ttml.autograd.Tensor] = None,
        env_state: Optional[ttml.autograd.Tensor] = None,
        state: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """Encode available observation modalities and return their uniform mean ``[..., latent_dim]``."""
        feats: List[ttml.autograd.Tensor] = []
        if self.image_proj is not None and image_flat is not None:
            feats.append(self.image_proj(image_flat))
        if self.env_state_enc is not None and env_state is not None:
            feats.append(self.env_state_enc(env_state))
        if self.state_enc is not None and state is not None:
            feats.append(self.state_enc(state))
        if not feats:
            raise ValueError("TDMPCTOLDTTML.encode received no active observation modalities.")
        out = feats[0]
        for f in feats[1:]:
            out = ttml.ops.binary.add(out, f)
        if len(feats) > 1:
            out = ttml.ops.binary.mul(out, 1.0 / float(len(feats)))
        return out

    def latent_dynamics(self, z: ttml.autograd.Tensor, a: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        x = ttml.ops.reshape.concat([z, a], 3)
        return self.dynamics(x)

    def latent_dynamics_and_reward(
        self, z: ttml.autograd.Tensor, a: ttml.autograd.Tensor
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        x = ttml.ops.reshape.concat([z, a], 3)
        return self.dynamics(x), self.reward(x)

    def pi_action(self, z: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        """Deterministic policy action ``tanh(_pi(z))``."""
        return tt_tanh(self.pi(z))

    def V_value(self, z: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return self.V(z)

    def Qs_all(self, z: ttml.autograd.Tensor, a: ttml.autograd.Tensor) -> List[ttml.autograd.Tensor]:
        x = ttml.ops.reshape.concat([z, a], 3)
        return [q(x) for q in self.Qs]

    def Qs_min_pair(
        self,
        z: ttml.autograd.Tensor,
        a: ttml.autograd.Tensor,
        q_indices: Optional[Tuple[int, int]] = None,
    ) -> ttml.autograd.Tensor:
        """Evaluate 2 sampled Q networks (or all if E <= 2) and return their elementwise minimum."""
        x = ttml.ops.reshape.concat([z, a], 3)
        e_size = len(self.Qs)
        if e_size > 2:
            if q_indices is None:
                idxs = tuple(int(i) for i in np.random.choice(e_size, size=2))
            else:
                idxs = (int(q_indices[0]), int(q_indices[1]))
            q0 = self.Qs[idxs[0]](x)
            q1 = self.Qs[idxs[1]](x)
            return ttml.ops.binary.min(q0, q1)
        q_list = [q(x) for q in self.Qs]
        out = q_list[0]
        for q_k in q_list[1:]:
            out = ttml.ops.binary.min(out, q_k)
        return out


# ---------------------------------------------------------------------------
# Training Loss on Blackhole (exact mirror of TDMPCPolicy.forward)
# ---------------------------------------------------------------------------


def _run_host_conv_stem(conv_stem: torch.nn.Sequential, img: torch.Tensor) -> torch.Tensor:
    """Run ``image_enc_layers[:9]`` (4x Conv2d+ReLU + Flatten) over arbitrary leading dims ``(*, C, H, W)``."""
    if img.ndim == 4:
        return conv_stem(img)
    lead = img.shape[:-3]
    flat = conv_stem(img.reshape(-1, *img.shape[-3:]))
    return flat.reshape(*lead, flat.shape[-1])


def compute_tdmpc_loss(
    tt_model: TDMPCTOLDTTML,
    pt_policy: Any,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper: Any = None,
    chips: int = 1,
    grad_composer: Any = None,
    sample_weights: Optional[np.ndarray] = None,
    is_train: bool = True,
    apply_random_shift: Optional[bool] = None,
    v_q_indices: Optional[Tuple[int, int]] = None,
    pi_q_indices: Optional[Tuple[int, int]] = None,
) -> Tuple[ttml.autograd.Tensor, Dict[str, float], Optional[Callable[[], None]]]:
    """Compute exact LeRobot v0.7.1 TD-MPC / FOWM loss natively on Blackhole ``ttml``.

    Supports:
      - 1-chip packed ``[1, 1, H*B, D]`` layout (maximal Blackhole 32x32 tile utilization)
      - Multi-chip DDP/FSDP ``[B, 1, H, D]`` layout (sharded along dim 0 via ``dp_mapper``)
      - Both keypoint/state-only (100% Blackhole) and image+state (hybrid host Conv2d stem bridge)
      - Padding masks (``observation.state_is_pad``, ``action_is_pad``, ``next.reward_is_pad``)
      - Optional RABC per-sample weights
    """
    from lerobot.policies.tdmpc.modeling_tdmpc import flatten_forward_unflatten, random_shifts_aug
    from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGE, OBS_STATE, OBS_STR, REWARD

    cfg = tt_model.config
    target_model = tt_model.target_model
    if target_model is None:
        raise ValueError("compute_tdmpc_loss requires TDMPCTOLDTTML(include_target=True).")

    # Build time-first (T, B, ...) views without mutating caller's batch dict
    action_tb = batch[ACTION].float().transpose(1, 0)  # (H, B, A)
    reward_tb = batch[REWARD].float().transpose(1, 0)  # (H, B)
    horizon, batch_size, action_dim = int(action_tb.shape[0]), int(action_tb.shape[1]), int(action_tb.shape[2])

    state_tb = batch[OBS_STATE].float().transpose(1, 0) if (cfg.state_dim is not None and OBS_STATE in batch) else None
    env_tb = (
        batch[OBS_ENV_STATE].float().transpose(1, 0)
        if (cfg.env_state_dim is not None and OBS_ENV_STATE in batch)
        else None
    )

    img_tb: Optional[torch.Tensor] = None
    if cfg.image_flat_dim is not None:
        img_k = OBS_IMAGE if OBS_IMAGE in batch else cfg.image_key
        assert img_k is not None and img_k in batch, f"Missing image key {img_k!r} in batch"
        img_tb = batch[img_k].float().transpose(1, 0)  # (H+1, B, C, H_im, W_im)
        do_shift = (is_train and cfg.max_random_shift_ratio > 0) if apply_random_shift is None else bool(apply_random_shift)
        if do_shift and cfg.max_random_shift_ratio > 0:
            img_tb = flatten_forward_unflatten(
                partial(random_shifts_aug, max_random_shift_ratio=cfg.max_random_shift_ratio),
                img_tb,
            )

    # Padding masks in (H, B) float32
    state_pad_key = f"{OBS_STR}.state_is_pad"
    if state_pad_key in batch:
        s_pad = batch[state_pad_key].bool().transpose(1, 0).cpu().numpy()  # (H+1, B)
        valid_s0 = (~s_pad[0])[None, :].astype(np.float32)  # (1, B)
        valid_s_next = (~s_pad[1:]).astype(np.float32)  # (H, B)
    else:
        valid_s0 = np.ones((1, batch_size), dtype=np.float32)
        valid_s_next = np.ones((horizon, batch_size), dtype=np.float32)

    valid_a = (
        (~batch["action_is_pad"].bool().transpose(1, 0).cpu().numpy()).astype(np.float32)
        if "action_is_pad" in batch
        else np.ones((horizon, batch_size), dtype=np.float32)
    )
    valid_r = (
        (~batch["next.reward_is_pad"].bool().transpose(1, 0).cpu().numpy()).astype(np.float32)
        if "next.reward_is_pad" in batch
        else np.ones((horizon, batch_size), dtype=np.float32)
    )

    rho = (float(cfg.temporal_decay_coeff) ** np.arange(horizon, dtype=np.float32))[:, None]  # (H, 1)
    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float32).reshape(1, batch_size)
    else:
        sw = np.ones((1, batch_size), dtype=np.float32)

    # Pre-scaled per-(t, b) loss weights matching exact upstream reductions:
    # consistency/reward/Q/V use .sum(0).mean() -> scale by H so ttml mean() divides by B (not H*B)
    # pi uses .sum(-1).mean() -> scale by action_dim so ttml mean() sums over action_dim and averages over H*B
    w_cons_hb = (float(horizon) * rho * valid_s0 * valid_a * valid_s_next * sw).astype(np.float32)
    w_rew_hb = (float(horizon) * rho * valid_r * valid_s0 * valid_a * sw).astype(np.float32)
    w_q_hb = (float(horizon) * rho * valid_s0 * valid_a * valid_r * valid_s_next * sw).astype(np.float32)
    w_v_hb = (float(horizon) * rho * valid_s0 * valid_a * sw).astype(np.float32)
    w_pi_base_hb = (float(action_dim) * rho * valid_s0 * valid_a * sw).astype(np.float32)

    packed = chips == 1 and dp_mapper is None

    def _pack_single(arr_bf: np.ndarray, *, requires_grad: bool = False) -> ttml.autograd.Tensor:
        if packed:
            return _upload_bf16(arr_bf[None, None, :, :], requires_grad=requires_grad)
        return _upload_bf16(arr_bf[:, None, None, :], dp_mapper=dp_mapper, requires_grad=requires_grad)

    def _pack_horizon(arr_hbf: np.ndarray) -> ttml.autograd.Tensor:
        # arr_hbf: (H, B, F)
        if packed:
            return _upload_bf16(arr_hbf.reshape(1, 1, horizon * batch_size, arr_hbf.shape[-1]))
        # (H, B, F) -> (B, 1, H, F) sharded along dim 0
        return _upload_bf16(np.transpose(arr_hbf, (1, 0, 2))[:, None, :, :], dp_mapper=dp_mapper)

    # Host image conv stem (only when image modality is enabled)
    curr_img_flat_pt: Optional[torch.Tensor] = None
    curr_img_flat_tt: Optional[ttml.autograd.Tensor] = None
    next_img_flat_target_tt: Optional[ttml.autograd.Tensor] = None
    next_img_flat_live_tt: Optional[ttml.autograd.Tensor] = None

    if img_tb is not None:
        live_conv = pt_policy.model._encoder.image_enc_layers[:9]
        targ_conv = pt_policy.model_target._encoder.image_enc_layers[:9]
        with torch.enable_grad() if is_train else torch.no_grad():
            curr_img_flat_pt = _run_host_conv_stem(live_conv, img_tb[0])  # (B, flat_dim)
        curr_img_flat_tt = _pack_single(
            curr_img_flat_pt.detach().float().cpu().numpy(), requires_grad=is_train
        )
        with torch.no_grad():
            next_img_targ_np = _run_host_conv_stem(targ_conv, img_tb[1:]).float().cpu().numpy()
            next_img_live_np = _run_host_conv_stem(live_conv, img_tb[1:]).float().cpu().numpy()
        next_img_flat_target_tt = _pack_horizon(next_img_targ_np)
        next_img_flat_live_tt = _pack_horizon(next_img_live_np)

    curr_state_tt = _pack_single(state_tb[0].cpu().numpy()) if state_tb is not None else None
    curr_env_tt = _pack_single(env_tb[0].cpu().numpy()) if env_tb is not None else None
    next_state_tt = _pack_horizon(state_tb[1:].cpu().numpy()) if state_tb is not None else None
    next_env_tt = _pack_horizon(env_tb[1:].cpu().numpy()) if env_tb is not None else None

    action_np = action_tb.cpu().numpy()  # (H, B, A)
    act_steps_tt = [_pack_single(action_np[t]) for t in range(horizon)]
    act_all_tt = _pack_horizon(action_np)
    reward_all_tt = _pack_horizon(reward_tb.cpu().numpy()[:, :, None])

    # 1. Latent rollout on Blackhole: z_0 = encode(obs_0), (z_{t+1}, r_t) = dynamics_and_reward(z_t, a_t)
    z_curr = tt_model.encode(image_flat=curr_img_flat_tt, env_state=curr_env_tt, state=curr_state_tt)
    z_in_list: List[ttml.autograd.Tensor] = []
    z_next_list: List[ttml.autograd.Tensor] = []
    r_pred_list: List[ttml.autograd.Tensor] = []
    for t in range(horizon):
        z_in_list.append(z_curr)
        z_next, r_t = tt_model.latent_dynamics_and_reward(z_curr, act_steps_tt[t])
        z_next_list.append(z_next)
        r_pred_list.append(r_t)
        z_curr = z_next

    z_in_all = ttml.ops.reshape.concat(z_in_list, 2)       # [1,1,H*B,L] or [B_loc,1,H,L]
    z_next_all = ttml.ops.reshape.concat(z_next_list, 2)   # [1,1,H*B,L] or [B_loc,1,H,L]
    r_pred_all = ttml.ops.reshape.concat(r_pred_list, 2)   # [1,1,H*B,1] or [B_loc,1,H,1]

    # 2. Q-ensemble and V predictions (differentiable through encoder + dynamics)
    q_preds_list = tt_model.Qs_all(z_in_all, act_all_tt)
    v_preds = tt_model.V_value(z_in_all)

    # 3. Stop-grad targets & advantage weights natively on Blackhole
    z_in_det = ttml.autograd.create_tensor(z_in_all.get_value(), requires_grad=False)
    with ttml.common.utils.no_grad():
        z_targets = target_model.encode(
            image_flat=next_img_flat_target_tt, env_state=next_env_tt, state=next_state_tt
        )
        z_next_live = tt_model.encode(
            image_flat=next_img_flat_live_tt, env_state=next_env_tt, state=next_state_tt
        )
        v_next_live = tt_model.V_value(z_next_live)
        q_targets_val = ttnn.add(
            reward_all_tt.get_value(), ttnn.multiply(v_next_live.get_value(), float(cfg.discount))
        )
        q_targets = ttml.autograd.create_tensor(q_targets_val, requires_grad=False)

        v_targets = target_model.Qs_min_pair(z_in_det, act_all_tt, q_indices=v_q_indices)

        q_min_pi = target_model.Qs_min_pair(z_in_det, act_all_tt, q_indices=pi_q_indices)
        v_det = tt_model.V_value(z_in_det)
        adv_val = ttnn.subtract(q_min_pi.get_value(), v_det.get_value())
        # Clamp exponent before exp() so exp(adv * scale) never overflows BF16 (> 100.0)
        scaled_adv = ttnn.minimum(ttnn.multiply(adv_val, float(cfg.advantage_scaling)), math.log(100.0))
        exp_adv_val = ttnn.exp(scaled_adv)

    # 4. Compute all 5 weighted losses natively on Blackhole
    w_cons_tt = _pack_horizon(w_cons_hb[:, :, None])
    w_rew_tt = _pack_horizon(w_rew_hb[:, :, None])
    w_q_tt = _pack_horizon(w_q_hb[:, :, None])
    w_v_tt = _pack_horizon(w_v_hb[:, :, None])
    w_pi_base_tt = _pack_horizon(w_pi_base_hb[:, :, None])
    w_pi_tt = ttml.autograd.create_tensor(
        ttnn.multiply(w_pi_base_tt.get_value(), exp_adv_val), requires_grad=False
    )

    # (a) Consistency loss
    diff_z = ttml.ops.binary.sub(z_next_all, z_targets)
    consistency_loss = ttml.ops.unary.mean(ttml.ops.binary.mul(ttml.ops.binary.mul(diff_z, diff_z), w_cons_tt))

    # (b) Reward loss
    diff_r = ttml.ops.binary.sub(r_pred_all, reward_all_tt)
    reward_loss = ttml.ops.unary.mean(ttml.ops.binary.mul(ttml.ops.binary.mul(diff_r, diff_r), w_rew_tt))

    # (c) Q-ensemble TD loss (sum over ensemble)
    q_value_loss = None
    for q_pred in q_preds_list:
        diff_q = ttml.ops.binary.sub(q_pred, q_targets)
        ql_k = ttml.ops.unary.mean(ttml.ops.binary.mul(ttml.ops.binary.mul(diff_q, diff_q), w_q_tt))
        q_value_loss = ql_k if q_value_loss is None else ttml.ops.binary.add(q_value_loss, ql_k)
    assert q_value_loss is not None

    # (d) V expectile regression loss
    diff_v = ttml.ops.binary.sub(v_targets, v_preds)
    raw_v_loss = tt_expectile_sq(diff_v, float(cfg.expectile_weight))
    v_value_loss = ttml.ops.unary.mean(ttml.ops.binary.mul(raw_v_loss, w_v_tt))

    # (e) Advantage-weighted policy loss (detached z_in_det -> only updates _pi)
    action_preds = tt_model.pi_action(z_in_det)
    diff_a = ttml.ops.binary.sub(action_preds, act_all_tt)
    pi_loss = ttml.ops.unary.mean(ttml.ops.binary.mul(ttml.ops.binary.mul(diff_a, diff_a), w_pi_tt))

    total_loss = ttml.ops.binary.add(
        ttml.ops.binary.add(
            ttml.ops.binary.mul(consistency_loss, float(cfg.consistency_coeff)),
            ttml.ops.binary.mul(reward_loss, float(cfg.reward_coeff)),
        ),
        ttml.ops.binary.add(
            ttml.ops.binary.add(
                ttml.ops.binary.mul(q_value_loss, float(cfg.value_coeff)),
                ttml.ops.binary.mul(v_value_loss, float(cfg.value_coeff)),
            ),
            ttml.ops.binary.mul(pi_loss, float(cfg.pi_coeff)),
        ),
    )

    def _scalar(t: ttml.autograd.Tensor) -> float:
        if chips > 1 and grad_composer is not None:
            return float(ttnn.to_torch(t.get_value(), mesh_composer=grad_composer).float().mean().item())
        return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

    metrics = {
        "consistency_loss": _scalar(consistency_loss),
        "reward_loss": _scalar(reward_loss),
        "Q_value_loss": _scalar(q_value_loss),
        "V_value_loss": _scalar(v_value_loss),
        "pi_loss": _scalar(pi_loss),
        "Q": float(np.mean([_scalar(ttml.ops.unary.mean(qp)) for qp in q_preds_list])),
        "V": _scalar(ttml.ops.unary.mean(v_preds)),
    }

    bwd_hook: Optional[Callable[[], None]] = None
    if is_train and curr_img_flat_pt is not None and curr_img_flat_tt is not None:

        def _bwd_conv_stem() -> None:
            g_ttnn = curr_img_flat_tt.get_grad()
            if chips > 1 and grad_composer is not None:
                d_flat = ttnn.to_torch(g_ttnn, mesh_composer=grad_composer).float()[:, 0, 0, :] / float(chips)
            elif packed:
                d_flat = ttnn.to_torch(g_ttnn).float()[0, 0, :, :]
            else:
                d_flat = ttnn.to_torch(g_ttnn).float()[:, 0, 0, :]
            curr_img_flat_pt.backward(d_flat.to(device=curr_img_flat_pt.device, dtype=curr_img_flat_pt.dtype))

        bwd_hook = _bwd_conv_stem

    return total_loss, metrics, bwd_hook


# ---------------------------------------------------------------------------
# Blackhole Inference & Vectorized On-Device CEM / MPPI Planning Engine
# ---------------------------------------------------------------------------


class TTTDMPCInferenceEngine:
    """Blackhole ``ttml``/``ttnn`` inference + vectorized CEM/MPPI planning engine for unmodified ``TDMPCPolicy``.

    Executes ``encode``, ``dynamics``, ``reward``, ``pi``, ``V``, and parallel batched
    ``Q``-ensemble (``[E, 1, N, D]``) natively on Blackhole with ``HiFi4`` + FP32
    accumulation, keeping latent rollouts and return accumulation resident on device across
    the entire CEM/MPPI planning loop.
    """

    def __init__(self, pt_policy: Any, *, precision: str = "float32") -> None:
        self.pt_policy = pt_policy
        self.precision = str(precision).lower()
        self._pt_dtype = torch.float32 if self.precision == "float32" else torch.bfloat16
        self.tt_cfg = TDMPCTOLDTTMLConfig.from_tdmpc_policy(pt_policy)
        self.tt_model = TDMPCTOLDTTML(self.tt_cfg, include_target=False)
        self.tt_model.load_from_torch_told(pt_policy.model)
        self.tt_model.eval()
        for p in self.tt_model.parameters().values():
            p.set_requires_grad(False)
        self._build_fast_inference_weights()
        self.last_timing_ms: Dict[str, float] = {}

    def _build_fast_inference_weights(self) -> None:
        """Pack TOLD weights into HiFi4/FP32-acc ``ttnn`` tensors (with 1-launch batched ``[E,1,in,out]`` Qs)."""
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        self._dev = dev
        self._ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        told = self.pt_policy.model

        def _up(arr: np.ndarray) -> ttnn.Tensor:
            t_pt = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self._pt_dtype)
            return ttnn.from_torch(t_pt, layout=ttnn.TILE_LAYOUT, device=dev)

        def _pack_pt_lin(lin: torch.nn.Linear) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
            w = lin.weight.detach().float().cpu().numpy()
            b = lin.bias.detach().float().cpu().numpy()
            return _up(w.T[None, None, :, :]), _up(b[None, None, None, :])

        def _pack_pt_ln(ln: torch.nn.LayerNorm) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
            g = ln.weight.detach().float().cpu().numpy().reshape(1, 1, 1, -1)
            bt = ln.bias.detach().float().cpu().numpy().reshape(1, 1, 1, -1)
            return _up(g), _up(bt)

        # Encoders
        self._state_enc_w = (
            (*_pack_pt_lin(told._encoder.state_enc_layers[0]), *_pack_pt_lin(told._encoder.state_enc_layers[2]), *_pack_pt_ln(told._encoder.state_enc_layers[3]))
            if self.tt_cfg.state_dim is not None
            else None
        )
        self._env_enc_w = (
            (*_pack_pt_lin(told._encoder.env_state_enc_layers[0]), *_pack_pt_lin(told._encoder.env_state_enc_layers[2]), *_pack_pt_ln(told._encoder.env_state_enc_layers[3]))
            if self.tt_cfg.env_state_dim is not None
            else None
        )
        self._img_head_w = (
            (*_pack_pt_lin(told._encoder.image_enc_layers[9]), *_pack_pt_ln(told._encoder.image_enc_layers[10]))
            if self.tt_cfg.image_flat_dim is not None
            else None
        )

        # Dynamics (3x Linear + 3x LN)
        self._dyn = (
            *_pack_pt_lin(told._dynamics[0]), *_pack_pt_ln(told._dynamics[1]),
            *_pack_pt_lin(told._dynamics[3]), *_pack_pt_ln(told._dynamics[4]),
            *_pack_pt_lin(told._dynamics[6]), *_pack_pt_ln(told._dynamics[7]),
        )
        # Reward (3x Linear + 2x LN)
        self._rew = (
            *_pack_pt_lin(told._reward[0]), *_pack_pt_ln(told._reward[1]),
            *_pack_pt_lin(told._reward[3]), *_pack_pt_ln(told._reward[4]),
            *_pack_pt_lin(told._reward[6]),
        )
        # Policy pi (3x Linear + 2x LN)
        self._pi_w = (
            *_pack_pt_lin(told._pi[0]), *_pack_pt_ln(told._pi[1]),
            *_pack_pt_lin(told._pi[3]), *_pack_pt_ln(told._pi[4]),
            *_pack_pt_lin(told._pi[6]),
        )
        # Value V (3x Linear + 1x LN)
        self._v_w = (
            *_pack_pt_lin(told._V[0]), *_pack_pt_ln(told._V[1]),
            *_pack_pt_lin(told._V[3]), *_pack_pt_lin(told._V[5]),
        )

        # Batched Q-ensemble [E, 1, in, out]
        w1s, b1s, g1s, bt1s, w2s, b2s, w3s, b3s = [], [], [], [], [], [], [], []
        for q_seq in told._Qs:
            w1s.append(q_seq[0].weight.detach().float().cpu().numpy().T)
            b1s.append(q_seq[0].bias.detach().float().cpu().numpy())
            g1s.append(q_seq[1].weight.detach().float().cpu().numpy())
            bt1s.append(q_seq[1].bias.detach().float().cpu().numpy())
            w2s.append(q_seq[3].weight.detach().float().cpu().numpy().T)
            b2s.append(q_seq[3].bias.detach().float().cpu().numpy())
            w3s.append(q_seq[5].weight.detach().float().cpu().numpy().T)
            b3s.append(q_seq[5].bias.detach().float().cpu().numpy())

        self._q_e = len(told._Qs)
        self._q_w1 = _up(np.stack(w1s, axis=0)[:, None, :, :])          # [E, 1, za, mlp]
        self._q_b1 = _up(np.stack(b1s, axis=0)[:, None, None, :])       # [E, 1, 1, mlp]
        self._q_g1 = _up(np.stack(g1s, axis=0)[:, None, None, :])       # [E, 1, 1, mlp]
        self._q_bt1 = _up(np.stack(bt1s, axis=0)[:, None, None, :])     # [E, 1, 1, mlp]
        self._q_w2 = _up(np.stack(w2s, axis=0)[:, None, :, :])          # [E, 1, mlp, mlp]
        self._q_b2 = _up(np.stack(b2s, axis=0)[:, None, None, :])       # [E, 1, 1, mlp]
        self._q_w3 = _up(np.stack(w3s, axis=0)[:, None, :, :])          # [E, 1, mlp, 1]
        self._q_b3 = _up(np.stack(b3s, axis=0)[:, None, None, :])       # [E, 1, 1, 1]

    def _run_vec_enc_ttnn(self, x_val: ttnn.Tensor, weights: Tuple[ttnn.Tensor, ...]) -> ttnn.Tensor:
        w1, b1, w2, b2, g, bt = weights
        h = ttnn.elu(ttnn.add(ttnn.matmul(x_val, w1, compute_kernel_config=self._ckc), b1), alpha=1.0)
        h = ttnn.add(ttnn.matmul(h, w2, compute_kernel_config=self._ckc), b2)
        return ttnn.sigmoid(ttnn.layer_norm(h, weight=g, bias=bt, epsilon=1e-5, compute_kernel_config=self._ckc))

    def _run_img_head_ttnn(self, x_val: ttnn.Tensor) -> ttnn.Tensor:
        assert self._img_head_w is not None
        w, b, g, bt = self._img_head_w
        h = ttnn.add(ttnn.matmul(x_val, w, compute_kernel_config=self._ckc), b)
        return ttnn.sigmoid(ttnn.layer_norm(h, weight=g, bias=bt, epsilon=1e-5, compute_kernel_config=self._ckc))

    def _run_dynamics_ttnn(self, x_val: ttnn.Tensor) -> ttnn.Tensor:
        w1, b1, g1, bt1, w2, b2, g2, bt2, w3, b3, g3, bt3 = self._dyn
        h = ttnn.add(ttnn.matmul(x_val, w1, compute_kernel_config=self._ckc), b1)
        h = ttnn.mish(ttnn.layer_norm(h, weight=g1, bias=bt1, epsilon=1e-5, compute_kernel_config=self._ckc))
        h = ttnn.add(ttnn.matmul(h, w2, compute_kernel_config=self._ckc), b2)
        h = ttnn.mish(ttnn.layer_norm(h, weight=g2, bias=bt2, epsilon=1e-5, compute_kernel_config=self._ckc))
        h = ttnn.add(ttnn.matmul(h, w3, compute_kernel_config=self._ckc), b3)
        return ttnn.sigmoid(ttnn.layer_norm(h, weight=g3, bias=bt3, epsilon=1e-5, compute_kernel_config=self._ckc))

    def _run_reward_ttnn(self, x_val: ttnn.Tensor) -> ttnn.Tensor:
        w1, b1, g1, bt1, w2, b2, g2, bt2, w3, b3 = self._rew
        h = ttnn.add(ttnn.matmul(x_val, w1, compute_kernel_config=self._ckc), b1)
        h = ttnn.mish(ttnn.layer_norm(h, weight=g1, bias=bt1, epsilon=1e-5, compute_kernel_config=self._ckc))
        h = ttnn.add(ttnn.matmul(h, w2, compute_kernel_config=self._ckc), b2)
        h = ttnn.mish(ttnn.layer_norm(h, weight=g2, bias=bt2, epsilon=1e-5, compute_kernel_config=self._ckc))
        return ttnn.add(ttnn.matmul(h, w3, compute_kernel_config=self._ckc), b3)

    def _run_pi_ttnn(self, z_val: ttnn.Tensor) -> ttnn.Tensor:
        w1, b1, g1, bt1, w2, b2, g2, bt2, w3, b3 = self._pi_w
        h = ttnn.add(ttnn.matmul(z_val, w1, compute_kernel_config=self._ckc), b1)
        h = ttnn.mish(ttnn.layer_norm(h, weight=g1, bias=bt1, epsilon=1e-5, compute_kernel_config=self._ckc))
        h = ttnn.add(ttnn.matmul(h, w2, compute_kernel_config=self._ckc), b2)
        h = ttnn.mish(ttnn.layer_norm(h, weight=g2, bias=bt2, epsilon=1e-5, compute_kernel_config=self._ckc))
        return ttnn.tanh(ttnn.add(ttnn.matmul(h, w3, compute_kernel_config=self._ckc), b3))

    def _run_v_ttnn(self, z_val: ttnn.Tensor) -> ttnn.Tensor:
        w1, b1, g1, bt1, w2, b2, w3, b3 = self._v_w
        h = ttnn.add(ttnn.matmul(z_val, w1, compute_kernel_config=self._ckc), b1)
        h = ttnn.tanh(ttnn.layer_norm(h, weight=g1, bias=bt1, epsilon=1e-5, compute_kernel_config=self._ckc))
        h = ttnn.elu(ttnn.add(ttnn.matmul(h, w2, compute_kernel_config=self._ckc), b2), alpha=1.0)
        return ttnn.add(ttnn.matmul(h, w3, compute_kernel_config=self._ckc), b3)

    def _run_batched_qs(self, x_val: ttnn.Tensor) -> ttnn.Tensor:
        """Evaluate all ``E`` Q-networks in parallel: ``[1, 1, N, za] -> [E, 1, N, 1]``."""
        x_e = ttnn.repeat(x_val, ttnn.Shape([self._q_e, 1, 1, 1]))
        h = ttnn.add(ttnn.matmul(x_e, self._q_w1, compute_kernel_config=self._ckc), self._q_b1)
        h = ttnn.layer_norm(h, weight=self._q_g1, bias=self._q_bt1, epsilon=1e-5, compute_kernel_config=self._ckc)
        h = ttnn.tanh(h)
        h = ttnn.elu(ttnn.add(ttnn.matmul(h, self._q_w2, compute_kernel_config=self._ckc), self._q_b2), alpha=1.0)
        return ttnn.add(ttnn.matmul(h, self._q_w3, compute_kernel_config=self._ckc), self._q_b3)

    def _to_ttnn_packed(self, t: torch.Tensor) -> Tuple[ttnn.Tensor, Tuple[int, ...]]:
        lead = tuple(int(d) for d in t.shape[:-1])
        feat = int(t.shape[-1])
        t_cast = t.detach().float().cpu().contiguous().reshape(1, 1, -1, feat).to(self._pt_dtype)
        return ttnn.from_torch(t_cast, layout=ttnn.TILE_LAYOUT, device=self._dev), lead

    @staticmethod
    def _from_ttnn_packed(
        t: ttnn.Tensor, lead: Tuple[int, ...], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        arr = ttnn.to_torch(t).float()[0, 0].contiguous()
        out_dim = int(arr.shape[-1])
        return arr.reshape(*lead, out_dim).to(device=device, dtype=dtype)

    @torch.no_grad()
    def encode(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        from lerobot.utils.constants import OBS_ENV_STATE, OBS_IMAGE, OBS_STATE

        t0 = time.perf_counter()
        ref_t = next(v for v in obs.values() if torch.is_tensor(v))
        device, dtype = ref_t.device, ref_t.dtype

        feats: List[ttnn.Tensor] = []
        lead: Optional[Tuple[int, ...]] = None

        if self._img_head_w is not None:
            img_k = OBS_IMAGE if OBS_IMAGE in obs else self.tt_cfg.image_key
            assert img_k is not None and img_k in obs
            conv_stem = self.pt_policy.model._encoder.image_enc_layers[:9]
            flat = _run_host_conv_stem(conv_stem, obs[img_k].float())
            img_t, lead = self._to_ttnn_packed(flat)
            feats.append(self._run_img_head_ttnn(img_t))

        if self._env_enc_w is not None and OBS_ENV_STATE in obs:
            env_t, lead = self._to_ttnn_packed(obs[OBS_ENV_STATE])
            feats.append(self._run_vec_enc_ttnn(env_t, self._env_enc_w))

        if self._state_enc_w is not None and OBS_STATE in obs:
            st_t, lead = self._to_ttnn_packed(obs[OBS_STATE])
            feats.append(self._run_vec_enc_ttnn(st_t, self._state_enc_w))

        assert lead is not None and feats
        z_t = feats[0]
        for f in feats[1:]:
            z_t = ttnn.add(z_t, f)
        if len(feats) > 1:
            z_t = ttnn.multiply(z_t, 1.0 / float(len(feats)))
        out = self._from_ttnn_packed(z_t, lead, device, dtype)
        self.last_timing_ms["encode_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    @torch.no_grad()
    def latent_dynamics(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z_t, lead = self._to_ttnn_packed(z)
        a_t, _ = self._to_ttnn_packed(a)
        x_t = ttnn.concat([z_t, a_t], dim=3)
        z_next = self._run_dynamics_ttnn(x_t)
        return self._from_ttnn_packed(z_next, lead, z.device, z.dtype)

    @torch.no_grad()
    def latent_dynamics_and_reward(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_t, lead = self._to_ttnn_packed(z)
        a_t, _ = self._to_ttnn_packed(a)
        x_t = ttnn.concat([z_t, a_t], dim=3)
        z_next = self._run_dynamics_ttnn(x_t)
        r_t = self._run_reward_ttnn(x_t)
        z_out = self._from_ttnn_packed(z_next, lead, z.device, z.dtype)
        r_out = self._from_ttnn_packed(r_t, lead, z.device, z.dtype).squeeze(-1)
        return z_out, r_out

    @torch.no_grad()
    def pi(self, z: torch.Tensor, std: float = 0.0) -> torch.Tensor:
        z_t, lead = self._to_ttnn_packed(z)
        a_t = self._run_pi_ttnn(z_t)
        action = self._from_ttnn_packed(a_t, lead, z.device, z.dtype)
        if std > 0:
            action = action + torch.randn_like(action) * float(std)
        return action

    @torch.no_grad()
    def V(self, z: torch.Tensor) -> torch.Tensor:
        z_t, lead = self._to_ttnn_packed(z)
        v_t = self._run_v_ttnn(z_t)
        return self._from_ttnn_packed(v_t, lead, z.device, z.dtype).squeeze(-1)

    @torch.no_grad()
    def Qs(self, z: torch.Tensor, a: torch.Tensor, return_min: bool = False) -> torch.Tensor:
        z_t, lead = self._to_ttnn_packed(z)
        a_t, _ = self._to_ttnn_packed(a)
        x_t = ttnn.concat([z_t, a_t], dim=3)
        q_all = self._run_batched_qs(x_t)  # [E, 1, N, 1]
        q_np = np.array(ttnn.to_torch(q_all).float().numpy()[:, 0, :, 0], dtype=np.float32, copy=True)
        q_pt = torch.from_numpy(q_np.reshape(self._q_e, *lead)).to(device=z.device, dtype=z.dtype)
        if not return_min:
            return q_pt
        if self._q_e > 2:
            idxs = np.random.choice(self._q_e, size=2)
            return torch.minimum(q_pt[int(idxs[0])], q_pt[int(idxs[1])])
        return q_pt.min(dim=0)[0]

    @staticmethod
    def _ttnn_batched_std_f32(q_f32: ttnn.Tensor, e_size: int) -> ttnn.Tensor:
        """Sample standard deviation (ddof=1) along dim 0 of ``[E, 1, N, 1]`` in FP32 on Blackhole."""
        if e_size <= 1:
            return ttnn.slice(ttnn.zeros_like(q_f32), [0, 0, 0, 0], [1, 1, int(q_f32.shape[2]), 1])
        mean_q = ttnn.mean(q_f32, dim=0, keepdim=True)
        diff = ttnn.subtract(q_f32, mean_q)
        var_sum = ttnn.sum(ttnn.square(diff), dim=0, keepdim=True)
        var = ttnn.multiply(var_sum, 1.0 / float(e_size - 1))
        return ttnn.sqrt(ttnn.maximum(var, 0.0))

    @torch.no_grad()
    def _estimate_value_from_ttnn(
        self,
        z_init_val: ttnn.Tensor,
        actions: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Evaluate ``N`` trajectories of length ``horizon`` fully resident on Blackhole (HiFi4 + batched 5-Q + FP32 G)."""
        cfg = self.pt_policy.config
        horizon = int(actions.shape[0])
        lead = tuple(int(d) for d in actions.shape[1:-1])
        n_traj = int(np.prod(lead))
        act_dim = int(actions.shape[-1])
        unc_coeff = float(cfg.uncertainty_regularizer_coeff)
        discount = float(cfg.discount)
        e_size = int(cfg.q_ensemble_size)

        z_cur = z_init_val
        g_val: Optional[ttnn.Tensor] = None
        running_discount = 1.0

        need_cast = self._pt_dtype != torch.float32
        for t in range(horizon):
            a_cast = actions[t].detach().float().cpu().contiguous().reshape(1, 1, n_traj, act_dim).to(self._pt_dtype)
            a_t = ttnn.from_torch(a_cast, layout=ttnn.TILE_LAYOUT, device=self._dev)
            x_t = ttnn.concat([z_cur, a_t], dim=3)

            reg_val = None
            if unc_coeff > 0:
                q_raw = self._run_batched_qs(x_t)
                q_f32 = ttnn.typecast(q_raw, ttnn.float32) if need_cast else q_raw
                reg_val = ttnn.multiply(self._ttnn_batched_std_f32(q_f32, e_size), -unc_coeff)

            z_cur = self._run_dynamics_ttnn(x_t)
            rew_raw = self._run_reward_ttnn(x_t)
            rew_f32 = ttnn.typecast(rew_raw, ttnn.float32) if need_cast else rew_raw
            step_val = rew_f32 if reg_val is None else ttnn.add(rew_f32, reg_val)
            if running_discount != 1.0:
                step_val = ttnn.multiply(step_val, running_discount)
            g_val = step_val if g_val is None else ttnn.add(g_val, step_val)
            running_discount *= discount

        # Terminal state value: pi(z_H, min_std) -> min of 2 sampled Qs - uncertainty_regularizer
        pi_term = self._run_pi_ttnn(z_cur)
        if cfg.min_std > 0:
            pi_term_pt = self._from_ttnn_packed(pi_term, lead, device, dtype)
            pi_term_pt = pi_term_pt + torch.randn_like(pi_term_pt) * float(cfg.min_std)
            a_term, _ = self._to_ttnn_packed(pi_term_pt)
        else:
            a_term = pi_term

        x_term = ttnn.concat([z_cur, a_term], dim=3)
        tq_raw = self._run_batched_qs(x_term)
        tq_f32 = ttnn.typecast(tq_raw, ttnn.float32) if need_cast else tq_raw

        if e_size > 2:
            q_idxs = torch.randint(0, e_size, size=(2,))
            i0, i1 = int(q_idxs[0]), int(q_idxs[1])
            q0 = ttnn.slice(tq_f32, [i0, 0, 0, 0], [i0 + 1, 1, n_traj, 1])
            q1 = ttnn.slice(tq_f32, [i1, 0, 0, 0], [i1 + 1, 1, n_traj, 1])
            min_tq = ttnn.minimum(q0, q1)
        else:
            min_tq = ttnn.min(tq_f32, dim=0, keepdim=True)

        term_val = min_tq
        if unc_coeff > 0:
            term_val = ttnn.subtract(term_val, ttnn.multiply(self._ttnn_batched_std_f32(tq_f32, e_size), unc_coeff))
        term_val = ttnn.multiply(term_val, running_discount)
        g_val = term_val if g_val is None else ttnn.add(g_val, term_val)

        g_np = np.array(ttnn.to_torch(g_val).float().numpy()[0, 0, :, 0], dtype=np.float32, copy=True)
        return torch.from_numpy(g_np.reshape(*lead)).to(device=device, dtype=dtype)

    @torch.no_grad()
    def estimate_value(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        z_t, _ = self._to_ttnn_packed(z)
        return self._estimate_value_from_ttnn(z_t, actions, device=z.device, dtype=z.dtype)

    @torch.no_grad()
    def plan(self, z: torch.Tensor) -> torch.Tensor:
        """Vectorized MPPI/CEM planning on Blackhole matching ``TDMPCPolicy.plan`` RNG & math 1:1."""
        t0 = time.perf_counter()
        cfg = self.pt_policy.config
        device, dtype = z.device, z.dtype
        batch_size = int(z.shape[0])
        action_dim = int(self.tt_cfg.action_dim)

        # 1. Sample N_pi trajectories from policy pi + latent dynamics resident on Blackhole
        pi_actions = torch.empty(cfg.horizon, cfg.n_pi_samples, batch_size, action_dim, device=device, dtype=dtype)
        if cfg.n_pi_samples > 0:
            _z_pt = einops.repeat(z, "b d -> n b d", n=cfg.n_pi_samples)
            _z_t, _z_lead = self._to_ttnn_packed(_z_pt)
            for t in range(cfg.horizon):
                a_t = self._run_pi_ttnn(_z_t)
                a_pt = self._from_ttnn_packed(a_t, _z_lead, device, dtype)
                if cfg.min_std > 0:
                    a_pt = a_pt + torch.randn_like(a_pt) * float(cfg.min_std)
                pi_actions[t] = a_pt
                if t < cfg.horizon - 1:
                    a_step_t, _ = self._to_ttnn_packed(a_pt)
                    _z_t = self._run_dynamics_ttnn(ttnn.concat([_z_t, a_step_t], dim=3))

        # 2. Upload repeated initial latent z ONCE before all CEM iterations
        z_rep = einops.repeat(z, "b d -> n b d", n=cfg.n_gaussian_samples + cfg.n_pi_samples)
        z_rep_t, _ = self._to_ttnn_packed(z_rep)

        mean = torch.zeros(cfg.horizon, batch_size, action_dim, device=device, dtype=dtype)
        if self.pt_policy._prev_mean is not None:
            mean[:-1] = self.pt_policy._prev_mean[1:]
        std = float(cfg.max_std) * torch.ones_like(mean)

        for _ in range(cfg.cem_iterations):
            std_normal_noise = torch.randn(
                cfg.horizon, cfg.n_gaussian_samples, batch_size, action_dim, device=device, dtype=dtype
            )
            gaussian_actions = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * std_normal_noise, -1.0, 1.0)

            actions = torch.cat([gaussian_actions, pi_actions], dim=1)
            value = self._estimate_value_from_ttnn(z_rep_t, actions, device=device, dtype=dtype).nan_to_num_(0)

            elite_idxs = torch.topk(value, cfg.n_elites, dim=0).indices  # (n_elites, batch)
            elite_value = value.take_along_dim(elite_idxs, dim=0)
            elite_actions = actions.take_along_dim(einops.rearrange(elite_idxs, "n b -> 1 n b 1"), dim=1)

            max_value = elite_value.max(0, keepdim=True)[0]
            score = torch.exp(float(cfg.elite_weighting_temperature) * (elite_value - max_value))
            score = score / score.sum(dim=0, keepdim=True)
            _mean = torch.sum(einops.rearrange(score, "n b -> n b 1") * elite_actions, dim=1)
            _std = torch.sqrt(
                torch.sum(
                    einops.rearrange(score, "n b -> n b 1")
                    * (elite_actions - einops.rearrange(_mean, "h b d -> h 1 b d")) ** 2,
                    dim=1,
                )
            )
            mean = float(cfg.gaussian_mean_momentum) * mean + (1.0 - float(cfg.gaussian_mean_momentum)) * _mean
            std = _std.clamp_(float(cfg.min_std), float(cfg.max_std))

        self.pt_policy._prev_mean = mean
        actions_out = elite_actions[:, torch.multinomial(score.T, 1).squeeze(), torch.arange(batch_size)]
        self.last_timing_ms["plan_ms"] = (time.perf_counter() - t0) * 1000.0
        self.last_timing_ms["total_ms"] = self.last_timing_ms.get("encode_ms", 0.0) + self.last_timing_ms["plan_ms"]
        return actions_out


def attach_tt_tdmpc(pt_policy: Any) -> TTTDMPCInferenceEngine:
    """Attach Blackhole ``ttml`` TOLD & vectorized CEM/MPPI planner onto an unmodified ``TDMPCPolicy``."""
    eng = TTTDMPCInferenceEngine(pt_policy)
    pt_policy.model.encode = eng.encode
    pt_policy.model.latent_dynamics = eng.latent_dynamics
    pt_policy.model.latent_dynamics_and_reward = eng.latent_dynamics_and_reward
    pt_policy.model.pi = eng.pi
    pt_policy.model.V = eng.V
    pt_policy.model.Qs = eng.Qs
    pt_policy.estimate_value = eng.estimate_value
    pt_policy.plan = eng.plan
    pt_policy._tt_inference_engine = eng
    return eng
