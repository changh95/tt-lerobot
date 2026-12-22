"""Native Blackhole ``ttml`` backend for LeRobot's ``MultiTaskDiTPolicy`` (FC-3).

Ports the entire ``DiffusionTransformer`` (``time_mlp``, ``input_proj``, optional learned
``pos_embedding``, ``num_layers`` AdaLN-Zero ``TransformerBlock`` layers with ``RoPEAttention``
or standard ``MultiheadAttention`` + GELU MLP, and ``output_proj``) to Tenstorrent Blackhole
``ttml`` with:
  - **1:1 weight loading & lossless export** back to standard ``MultiTaskDiTPolicy`` checkpoints
  - **Both objectives supported**: ``DiffusionObjective`` (DDPM/DDIM) & ``FlowMatchingObjective``
    (Euler/RK4 velocity)
  - **Exact hybrid end-to-end autograd** backpropagating ``d_cond_vec`` into host PyTorch
    ``ObservationEncoder`` (CLIPVisionEncoder + CLIPTextEncoder projection)
  - **1-chip & 4-chip DDP** training and Blackhole closed-loop inference
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.rope import apply_hf_rope, build_hf_rope_cos_sin


@dataclass(frozen=True)
class MultiTaskDiTTTMLConfig:
    action_dim: int = 2
    horizon: int = 16
    hidden_size: int = 128
    num_layers: int = 6
    num_heads: int = 4
    timestep_embed_dim: int = 128
    conditioning_dim: int = 512
    use_rope: bool = True
    rope_base: float = 10000.0
    use_positional_encoding: bool = False

    @classmethod
    def from_dit_policy(cls, pt_policy) -> "MultiTaskDiTTTMLConfig":
        np_m = pt_policy.noise_predictor
        return cls(
            action_dim=int(np_m.action_dim),
            horizon=int(np_m.horizon),
            hidden_size=int(np_m.hidden_size),
            num_layers=int(np_m.num_layers),
            num_heads=int(np_m.num_heads),
            timestep_embed_dim=int(np_m.timestep_embed_dim),
            conditioning_dim=int(np_m.conditioning_dim),
            use_rope=bool(np_m.use_rope),
            rope_base=float(pt_policy.config.rope_base),
            use_positional_encoding=np_m.pos_embedding is not None,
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


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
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


def _dit_sinusoidal_pos_emb(timesteps: np.ndarray, dim: int) -> np.ndarray:
    """Exact mirror of ``multi_task_dit.SinusoidalPosEmb(dim)(timesteps)`` -> ``[B, 1, 1, dim]``."""
    half = dim // 2
    scale = math.log(10000.0) / float(half - 1)
    freqs = np.exp(np.arange(half, dtype=np.float32) * -scale)
    args = timesteps.astype(np.float32)[:, None] * freqs[None, :]
    return np.concatenate([np.sin(args), np.cos(args)], axis=-1)[:, None, None, :]


class _DiTBlock(AbstractModuleBase):
    """Exact mirror of ``multi_task_dit.TransformerBlock`` with AdaLN-Zero + RoPE/MHA."""

    def __init__(self, hidden_size: int, num_heads: int, cond_dim: int, use_rope: bool) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_rope = use_rope

        self.qkv_proj = LinearLayer(hidden_size, 3 * hidden_size, True)
        self.out_proj = LinearLayer(hidden_size, hidden_size, True)
        self.mlp_fc1 = LinearLayer(hidden_size, 4 * hidden_size, True)
        self.mlp_fc2 = LinearLayer(4 * hidden_size, hidden_size, True)
        self.adaLN_linear = LinearLayer(cond_dim, 6 * hidden_size, True)

        # Parameter-free LayerNorm (elementwise_affine=False): non-trainable unit gamma & zero beta
        self._unit_gamma = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, hidden_size), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._unit_gamma.set_requires_grad(False)
        self._zero_beta = ttml.autograd.Tensor.from_numpy(
            np.zeros((1, 1, 1, hidden_size), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._zero_beta.set_requires_grad(False)

    def _modulate(
        self, x: ttml.autograd.Tensor, shift: ttml.autograd.Tensor, scale: ttml.autograd.Tensor
    ) -> ttml.autograd.Tensor:
        normed = ttml.ops.layernorm.layernorm(x, self._unit_gamma, self._zero_beta)
        one_plus_scale = ttml.ops.binary.add(scale, self._unit_gamma)
        return ttml.ops.binary.add(ttml.ops.binary.mul(normed, one_plus_scale), shift)

    def forward(
        self,
        x: ttml.autograd.Tensor,
        cond_features: ttml.autograd.Tensor,
        full_mask: ttml.autograd.Tensor,
        cos: Optional[ttml.autograd.Tensor],
        sin: Optional[ttml.autograd.Tensor],
    ) -> ttml.autograd.Tensor:
        h = self.hidden_size
        mod = self.adaLN_linear(ttml.ops.unary.silu(cond_features))  # [B, 1, 1, 6*H]
        shift_msa = ttml.ops.reshape.slice(mod, 3, 0 * h, 1 * h)
        scale_msa = ttml.ops.reshape.slice(mod, 3, 1 * h, 2 * h)
        gate_msa = ttml.ops.reshape.slice(mod, 3, 2 * h, 3 * h)
        shift_mlp = ttml.ops.reshape.slice(mod, 3, 3 * h, 4 * h)
        scale_mlp = ttml.ops.reshape.slice(mod, 3, 4 * h, 5 * h)
        gate_mlp = ttml.ops.reshape.slice(mod, 3, 5 * h, 6 * h)

        attn_in = self._modulate(x, shift_msa, scale_msa)
        qkv = self.qkv_proj(attn_in)
        q = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 0, h), self.num_heads)
        k = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, h, 2 * h), self.num_heads)
        v = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 2 * h, 3 * h), self.num_heads)
        if self.use_rope:
            assert cos is not None and sin is not None
            q = apply_hf_rope(q, cos, sin)
            k = apply_hf_rope(k, cos, sin)
        attn_out = self.out_proj(ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, full_mask)))
        x = ttml.ops.binary.add(x, ttml.ops.binary.mul(gate_msa, attn_out))

        mlp_in = self._modulate(x, shift_mlp, scale_mlp)
        mlp_out = self.mlp_fc2(ttml.ops.unary.gelu(self.mlp_fc1(mlp_in)))
        return ttml.ops.binary.add(x, ttml.ops.binary.mul(gate_mlp, mlp_out))

    def load_from_torch(self, blk) -> None:
        if self.use_rope:
            _set_linear(self.qkv_proj, blk.attn.qkv_proj.weight.detach().float().cpu().numpy(), blk.attn.qkv_proj.bias.detach().float().cpu().numpy())
            _set_linear(self.out_proj, blk.attn.out_proj.weight.detach().float().cpu().numpy(), blk.attn.out_proj.bias.detach().float().cpu().numpy())
        else:
            _set_linear(self.qkv_proj, blk.multihead_attn.in_proj_weight.detach().float().cpu().numpy(), blk.multihead_attn.in_proj_bias.detach().float().cpu().numpy())
            _set_linear(self.out_proj, blk.multihead_attn.out_proj.weight.detach().float().cpu().numpy(), blk.multihead_attn.out_proj.bias.detach().float().cpu().numpy())
        _set_linear(self.mlp_fc1, blk.mlp[0].weight.detach().float().cpu().numpy(), blk.mlp[0].bias.detach().float().cpu().numpy())
        _set_linear(self.mlp_fc2, blk.mlp[2].weight.detach().float().cpu().numpy(), blk.mlp[2].bias.detach().float().cpu().numpy())
        _set_linear(self.adaLN_linear, blk.adaLN_modulation[1].weight.detach().float().cpu().numpy(), blk.adaLN_modulation[1].bias.detach().float().cpu().numpy())

    def export_to_torch(self, blk) -> None:
        def _copy(lin_tt: LinearLayer, lin_pt: torch.nn.Linear) -> None:
            w, b = _get_linear(lin_tt)
            with torch.no_grad():
                lin_pt.weight.copy_(torch.from_numpy(w).to(dtype=lin_pt.weight.dtype))
                if b is not None and lin_pt.bias is not None:
                    lin_pt.bias.copy_(torch.from_numpy(b).to(dtype=lin_pt.bias.dtype))

        if self.use_rope:
            _copy(self.qkv_proj, blk.attn.qkv_proj)
            _copy(self.out_proj, blk.attn.out_proj)
        else:
            w_qkv, b_qkv = _get_linear(self.qkv_proj)
            with torch.no_grad():
                blk.multihead_attn.in_proj_weight.copy_(torch.from_numpy(w_qkv).to(dtype=blk.multihead_attn.in_proj_weight.dtype))
                if b_qkv is not None:
                    blk.multihead_attn.in_proj_bias.copy_(torch.from_numpy(b_qkv).to(dtype=blk.multihead_attn.in_proj_bias.dtype))
            _copy(self.out_proj, blk.multihead_attn.out_proj)
        _copy(self.mlp_fc1, blk.mlp[0])
        _copy(self.mlp_fc2, blk.mlp[2])
        _copy(self.adaLN_linear, blk.adaLN_modulation[1])


class MultiTaskDiTTTML(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of ``multi_task_dit.DiffusionTransformer``."""

    def __init__(self, config: MultiTaskDiTTTMLConfig) -> None:
        super().__init__()
        self.config = config
        td = config.timestep_embed_dim
        self.time_fc1 = LinearLayer(td, 2 * td, True)
        self.time_fc2 = LinearLayer(2 * td, td, True)
        self.input_proj = LinearLayer(config.action_dim, config.hidden_size, True)
        if config.use_positional_encoding:
            self.pos_embedding: Optional[Parameter] = Parameter(
                ttml.autograd.Tensor.from_numpy(
                    np.zeros((1, 1, config.horizon, config.hidden_size), dtype=np.float32),
                    ttnn.Layout.TILE,
                    ttnn.DataType.BFLOAT16,
                )
            )
        else:
            self.pos_embedding = None

        cond_dim = td + config.conditioning_dim
        self.blocks = ModuleList(
            [_DiTBlock(config.hidden_size, config.num_heads, cond_dim, config.use_rope) for _ in range(config.num_layers)]
        )
        self.output_proj = LinearLayer(config.hidden_size, config.action_dim, True)
        self._mask_cache: Dict[Tuple[int, int], ttml.autograd.Tensor] = {}

    def _get_full_mask(self, b_local: int, seq_len: int) -> ttml.autograd.Tensor:
        key = (b_local, seq_len)
        if key not in self._mask_cache:
            self._mask_cache[key] = make_attention_mask_tensor(np.ones((b_local, seq_len, seq_len), dtype=bool))
        return self._mask_cache[key]

    def load_from_dit_policy(self, pt_policy) -> None:
        np_m = pt_policy.noise_predictor
        _set_linear(self.time_fc1, np_m.time_mlp[1].weight.detach().float().cpu().numpy(), np_m.time_mlp[1].bias.detach().float().cpu().numpy())
        _set_linear(self.time_fc2, np_m.time_mlp[3].weight.detach().float().cpu().numpy(), np_m.time_mlp[3].bias.detach().float().cpu().numpy())
        _set_linear(self.input_proj, np_m.input_proj.weight.detach().float().cpu().numpy(), np_m.input_proj.bias.detach().float().cpu().numpy())
        if self.pos_embedding is not None and np_m.pos_embedding is not None:
            _upload_param(self.pos_embedding.tensor, np_m.pos_embedding.detach().float().cpu().numpy()[:, None, :, :])
        for tt_b, pt_b in zip(self.blocks, np_m.transformer_blocks, strict=True):
            tt_b.load_from_torch(pt_b)
        _set_linear(self.output_proj, np_m.output_proj.weight.detach().float().cpu().numpy(), np_m.output_proj.bias.detach().float().cpu().numpy())

    def export_to_dit_policy(self, pt_policy) -> None:
        np_m = pt_policy.noise_predictor

        def _copy(lin_tt: LinearLayer, lin_pt: torch.nn.Linear) -> None:
            w, b = _get_linear(lin_tt)
            with torch.no_grad():
                lin_pt.weight.copy_(torch.from_numpy(w).to(dtype=lin_pt.weight.dtype))
                if b is not None and lin_pt.bias is not None:
                    lin_pt.bias.copy_(torch.from_numpy(b).to(dtype=lin_pt.bias.dtype))

        _copy(self.time_fc1, np_m.time_mlp[1])
        _copy(self.time_fc2, np_m.time_mlp[3])
        _copy(self.input_proj, np_m.input_proj)
        if self.pos_embedding is not None and np_m.pos_embedding is not None:
            pe = _read_param(self.pos_embedding.tensor)[:, 0, :, :]
            with torch.no_grad():
                np_m.pos_embedding.copy_(torch.from_numpy(pe).to(dtype=np_m.pos_embedding.dtype))
        for tt_b, pt_b in zip(self.blocks, np_m.transformer_blocks, strict=True):
            tt_b.export_to_torch(pt_b)
        _copy(self.output_proj, np_m.output_proj)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        timestep_emb: ttml.autograd.Tensor,
        cond_vec: ttml.autograd.Tensor,
        cos: Optional[ttml.autograd.Tensor] = None,
        sin: Optional[ttml.autograd.Tensor] = None,
        full_mask: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """Predict noise / sample / flow velocity ``[B, 1, horizon, action_dim]``."""
        b_local = int(noisy_actions.shape()[0])
        seq_len = int(noisy_actions.shape()[2])
        if full_mask is None:
            full_mask = self._get_full_mask(b_local, seq_len)

        t_feat = ttml.ops.unary.gelu(self.time_fc2(ttml.ops.unary.gelu(self.time_fc1(timestep_emb))))
        cond_features = ttml.ops.reshape.concat([t_feat, cond_vec], 3)

        h = self.input_proj(noisy_actions)
        if self.pos_embedding is not None:
            pe = ttml.ops.reshape.slice(self.pos_embedding.tensor, 2, 0, seq_len)
            h = ttml.ops.binary.add(h, pe)

        for blk in self.blocks:
            h = blk(h, cond_features, full_mask, cos, sin)
        return self.output_proj(h)


def extract_dit_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    noise: Optional[torch.Tensor] = None,
    timesteps: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
    train_encoder: bool = False,
) -> Dict[str, Any]:
    """Prepare Blackhole ``ttml`` tensors for one ``MultiTaskDiTPolicy`` step (diffusion or flow matching)."""
    from lerobot.utils.constants import ACTION

    cfg = pt_policy.config
    batch_local = pt_policy._prepare_batch(batch)

    def _upload(arr: np.ndarray, requires_grad: bool = False) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            dp_mapper,
        )
        t.set_requires_grad(requires_grad)
        return t

    grad_ctx = torch.enable_grad() if train_encoder else torch.no_grad()
    with grad_ctx:
        cond_vec_pt = pt_policy.observation_encoder.encode(batch_local)  # [B, conditioning_dim]

    with torch.no_grad():
        clean_actions = batch_local[ACTION].float()
        bsize, seq_len, act_dim = clean_actions.shape
        if noise is None:
            noise = torch.randn_like(clean_actions)

        if cfg.is_diffusion:
            obj = pt_policy.objective
            if timesteps is None:
                timesteps = torch.randint(0, obj.noise_scheduler.config.num_train_timesteps, (bsize,)).long()
            noisy = obj.noise_scheduler.add_noise(clean_actions, noise, timesteps)
            target = noise if obj.noise_scheduler.config.prediction_type == "epsilon" else clean_actions
        else:
            obj = pt_policy.objective
            if timesteps is None:
                timesteps = obj._sample_timesteps(bsize, clean_actions.device).float()
            t_exp = timesteps.view(-1, 1, 1)
            noisy = t_exp * clean_actions + (1.0 - (1.0 - cfg.sigma_min) * t_exp) * noise
            target = clean_actions - (1.0 - cfg.sigma_min) * noise

        t_sin = _dit_sinusoidal_pos_emb(timesteps.cpu().numpy(), int(cfg.timestep_embed_dim))
        loss_mask_np = np.ones((bsize, 1, seq_len, act_dim), dtype=np.float32)
        if cfg.do_mask_loss_for_padding and "action_is_pad" in batch_local:
            valid = (~batch_local["action_is_pad"].bool()).cpu().numpy().astype(np.float32)
            loss_mask_np *= valid[:, None, :, None]

        dp_size = ttml.mesh().shape[1] if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
        if sample_weights is not None:
            from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

            loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
        else:
            valid_per_shard = float(loss_mask_np.sum()) / float(dp_size)

    cos, sin = None, None
    if cfg.use_rope:
        head_dim = int(cfg.hidden_dim) // int(cfg.num_heads)
        pos_ids = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, :], (bsize, seq_len)).copy()
        cos, sin = build_hf_rope_cos_sin(pos_ids, head_dim, float(cfg.rope_base), mapper=dp_mapper)

    return {
        "noisy_actions": _upload(noisy.float().cpu().numpy()[:, None, :, :]),
        "target": _upload(target.float().cpu().numpy()[:, None, :, :]),
        "timestep_emb": _upload(t_sin),
        "cond_vec": _upload(cond_vec_pt.detach().float().cpu().numpy()[:, None, None, :], requires_grad=train_encoder),
        "pt_cond_vec": cond_vec_pt if train_encoder else None,
        "cos": cos,
        "sin": sin,
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_per_shard,
        "noise": noise,
        "timesteps": timesteps,
    }


def backward_dit_encoder(
    cond_vec_tt: ttml.autograd.Tensor,
    pt_cond_vec: Optional[torch.Tensor],
    *,
    chips: int = 1,
    grad_composer=None,
) -> None:
    """Propagate Blackhole ``d_cond_vec`` back into host PyTorch ``ObservationEncoder``."""
    if pt_cond_vec is None:
        return
    g_ttnn = cond_vec_tt.get_grad()
    if chips > 1 and grad_composer is not None:
        d_cond = ttnn.to_torch(g_ttnn, mesh_composer=grad_composer).float()[:, 0, 0, :] / float(chips)
    else:
        d_cond = ttnn.to_torch(g_ttnn).float()[:, 0, 0, :]
    pt_cond_vec.backward(d_cond.to(device=pt_cond_vec.device, dtype=pt_cond_vec.dtype))
