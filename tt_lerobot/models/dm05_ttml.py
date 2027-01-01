"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``DM05Policy`` (Wave 1).

Ports ``lerobot.policies.dm05.core.modeling.DM05ActionExpert`` (Gemma3 Action Expert with
per-layer ``input_time_modulators``, ``mlp_time_modulators``, ``final_time_modulator``,
QK-RMSNorm, post-attention & post-feedforward GemmaRMSNorm, GeGLU, and Gemma3 attention
scaling) onto Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``DM05Policy`` checkpoints
    (directly reloadable into ``DM05Megakernel``!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact forward & backward gradient parity** against PyTorch CPU (`PCC >= 0.995`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.mlp import GeGLUMLP
from tt_lerobot.ops.norms import AdaRMSNorm, GemmaRMSNorm, gated_residual
from tt_lerobot.ops.rope import apply_hf_rope


@dataclass(frozen=True)
class DM05TTMLConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    depth: int = 34
    num_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 256
    query_pre_attn_scalar: float = 256.0
    rms_norm_eps: float = 1e-6
    action_dim: int = 32
    chunk_size: int = 10
    attention_bias: bool = False

    @classmethod
    def from_dm05_policy(cls, pt_policy) -> "DM05TTMLConfig":
        m = pt_policy.model
        ae = m.action_expert
        acfg = ae.config
        head_dim = int(getattr(acfg, "head_dim", acfg.hidden_size // acfg.num_attention_heads))
        return cls(
            hidden_size=int(acfg.hidden_size),
            intermediate_size=int(acfg.intermediate_size),
            depth=len(ae.layers),
            num_heads=int(acfg.num_attention_heads),
            num_kv_heads=int(acfg.num_key_value_heads),
            head_dim=head_dim,
            query_pre_attn_scalar=float(getattr(acfg, "query_pre_attn_scalar", head_dim)),
            rms_norm_eps=float(getattr(acfg, "rms_norm_eps", 1e-6)),
            action_dim=int(m.action_in_proj.in_features),
            chunk_size=int(getattr(pt_policy.config, "chunk_size", 10)),
            attention_bias=bool(getattr(acfg, "attention_bias", False)),
        )


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    tensor.set_value(uploaded.get_value())


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], weight[None, None, :, :])
    if bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], bias[None, None, None, :])


def _copy_linear_to_torch(tt_l: Any, pt_l: torch.nn.Linear) -> None:
    w, b = get_linear_merged(tt_l)
    with torch.no_grad():
        pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
        if b is not None and pt_l.bias is not None:
            pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))


class _DM05ActionLayer(AbstractModuleBase):
    """Exact mirror of one Gemma3 DM05 Action Expert suffix layer."""

    def __init__(self, cfg: DM05TTMLConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_scale_ratio = math.sqrt(float(cfg.head_dim) / max(float(cfg.query_pre_attn_scalar), 1e-6))

        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.input_mod = AdaRMSNorm(cfg.hidden_size, cond_dim=cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = LinearLayer(cfg.hidden_size, q_dim, has_bias=cfg.attention_bias)
        self.k_proj = LinearLayer(cfg.hidden_size, kv_dim, has_bias=cfg.attention_bias)
        self.v_proj = LinearLayer(cfg.hidden_size, kv_dim, has_bias=cfg.attention_bias)
        self.o_proj = LinearLayer(q_dim, cfg.hidden_size, has_bias=cfg.attention_bias)
        self.q_norm = GemmaRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.mlp_mod = AdaRMSNorm(cfg.hidden_size, cond_dim=cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = GeGLUMLP(cfg.hidden_size, cfg.intermediate_size, has_bias=False, gelu_variant=ttnn.GeluVariant.Tanh)
        self.post_feedforward_layernorm = GemmaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: ttml.autograd.Tensor,
        adarms_cond: ttml.autograd.Tensor,
        k_prefix: Optional[ttml.autograd.Tensor],
        v_prefix: Optional[ttml.autograd.Tensor],
        attn_mask: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        d_half = self.head_dim // 2
        cos_h = ttml.ops.reshape.slice(cos, 3, 0, d_half) if int(cos.shape()[3]) > d_half else cos
        sin_h = ttml.ops.reshape.slice(sin, 3, 0, d_half) if int(sin.shape()[3]) > d_half else sin

        prenorm, attn_gate = self.input_mod(x, adarms_cond)
        q = apply_hf_rope(self.q_norm(ttml.ops.multi_head_utils.split_heads(self.q_proj(prenorm), self.num_heads)), cos_h, sin_h)
        k_cur = apply_hf_rope(
            self.k_norm(ttml.ops.multi_head_utils.split_heads(self.k_proj(prenorm), self.num_kv_heads)), cos_h, sin_h
        )
        v_cur = ttml.ops.multi_head_utils.split_heads(self.v_proj(prenorm), self.num_kv_heads)

        if abs(self.q_scale_ratio - 1.0) > 1e-6:
            q = ttml.ops.binary.mul(q, self.q_scale_ratio)

        if k_prefix is not None and v_prefix is not None:
            k_all = ttml.ops.reshape.concat([k_prefix, k_cur], dim=2)
            v_all = ttml.ops.reshape.concat([v_prefix, v_cur], dim=2)
        else:
            k_all, v_all = k_cur, v_cur

        attn_out = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k_all, v_all, attn_mask))
        attn_emb = self.post_attention_layernorm(self.o_proj(attn_out))
        x = gated_residual(x, attn_emb, attn_gate)

        mlp_in, mlp_gate = self.mlp_mod(x, adarms_cond)
        mlp_out = self.post_feedforward_layernorm(self.mlp(mlp_in))
        return gated_residual(x, mlp_out, mlp_gate)

    def load_from_torch(self, pt_layer, in_mod: torch.nn.Linear, mlp_mod: torch.nn.Linear) -> None:
        _set_linear(self.input_mod.dense, in_mod.weight.detach().float().cpu().numpy(), in_mod.bias.detach().float().cpu().numpy())
        _set_linear(self.mlp_mod.dense, mlp_mod.weight.detach().float().cpu().numpy(), mlp_mod.bias.detach().float().cpu().numpy())
        for tt_l, pt_l in (
            (self.q_proj, pt_layer.self_attn.q_proj),
            (self.k_proj, pt_layer.self_attn.k_proj),
            (self.v_proj, pt_layer.self_attn.v_proj),
            (self.o_proj, pt_layer.self_attn.o_proj),
            (self.mlp.gate_proj, pt_layer.mlp.gate_proj),
            (self.mlp.up_proj, pt_layer.mlp.up_proj),
            (self.mlp.down_proj, pt_layer.mlp.down_proj),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        for tt_n, pt_n in (
            (self.q_norm, pt_layer.self_attn.q_norm),
            (self.k_norm, pt_layer.self_attn.k_norm),
            (self.post_attention_layernorm, pt_layer.post_attention_layernorm),
            (self.post_feedforward_layernorm, pt_layer.post_feedforward_layernorm),
        ):
            _upload_param(tt_n.weight.tensor, pt_n.weight.detach().float().cpu().numpy()[None, None, None, :])

    def export_to_torch(self, pt_layer, in_mod: torch.nn.Linear, mlp_mod: torch.nn.Linear) -> None:
        _copy_linear_to_torch(self.input_mod.dense, in_mod)
        _copy_linear_to_torch(self.mlp_mod.dense, mlp_mod)
        for tt_l, pt_l in (
            (self.q_proj, pt_layer.self_attn.q_proj),
            (self.k_proj, pt_layer.self_attn.k_proj),
            (self.v_proj, pt_layer.self_attn.v_proj),
            (self.o_proj, pt_layer.self_attn.o_proj),
            (self.mlp.gate_proj, pt_layer.mlp.gate_proj),
            (self.mlp.up_proj, pt_layer.mlp.up_proj),
            (self.mlp.down_proj, pt_layer.mlp.down_proj),
        ):
            _copy_linear_to_torch(tt_l, pt_l)
        with torch.no_grad():
            for tt_n, pt_n in (
                (self.q_norm, pt_layer.self_attn.q_norm),
                (self.k_norm, pt_layer.self_attn.k_norm),
                (self.post_attention_layernorm, pt_layer.post_attention_layernorm),
                (self.post_feedforward_layernorm, pt_layer.post_feedforward_layernorm),
            ):
                w = read_param_any_topology(tt_n.weight.tensor).reshape(-1)
                pt_n.weight.copy_(torch.from_numpy(w).to(dtype=pt_n.weight.dtype))


class DM05ActionExpertTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``DM05ActionExpert`` + action/time projections."""

    def __init__(self, config: DM05TTMLConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.action_in_proj = LinearLayer(config.action_dim, h, True)
        self.time_mlp_in = LinearLayer(h, h, True)
        self.time_mlp_out = LinearLayer(h, h, True)
        self.layers = ModuleList([_DM05ActionLayer(config) for _ in range(config.depth)])
        self.final_mod = AdaRMSNorm(h, cond_dim=h, eps=config.rms_norm_eps)
        self.action_out_proj = LinearLayer(h, config.action_dim, True)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_dm05_policy(self, pt_policy) -> None:
        m = pt_policy.model
        ae = m.action_expert
        for tt_l, pt_l in (
            (self.action_in_proj, m.action_in_proj),
            (self.time_mlp_in, m.time_mlp_in),
            (self.time_mlp_out, m.time_mlp_out),
            (self.action_out_proj, m.action_out_proj),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        for i, tt_blk in enumerate(self.layers):
            tt_blk.load_from_torch(ae.layers[i], ae.input_time_modulators[i], ae.mlp_time_modulators[i])
        _set_linear(
            self.final_mod.dense,
            ae.final_time_modulator.weight.detach().float().cpu().numpy(),
            ae.final_time_modulator.bias.detach().float().cpu().numpy(),
        )

    def export_to_dm05_policy(self, pt_policy) -> None:
        m = pt_policy.model
        ae = m.action_expert
        for tt_l, pt_l in (
            (self.action_in_proj, m.action_in_proj),
            (self.time_mlp_in, m.time_mlp_in),
            (self.time_mlp_out, m.time_mlp_out),
            (self.action_out_proj, m.action_out_proj),
        ):
            _copy_linear_to_torch(tt_l, pt_l)
        for i, tt_blk in enumerate(self.layers):
            tt_blk.export_to_torch(ae.layers[i], ae.input_time_modulators[i], ae.mlp_time_modulators[i])
        _copy_linear_to_torch(self.final_mod.dense, ae.final_time_modulator)

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        time_emb_sin: ttml.autograd.Tensor,
        prefix_kv: Optional[List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]]],
        attn_masks: List[ttml.autograd.Tensor],
        cos_per_layer: List[ttml.autograd.Tensor],
        sin_per_layer: List[ttml.autograd.Tensor],
    ) -> ttml.autograd.Tensor:
        """Predict flow-matching velocity ``[B, 1, chunk_size, action_dim]``."""
        x = self.action_in_proj(noisy_actions)
        adarms_cond = ttml.ops.unary.silu(self.time_mlp_out(ttml.ops.unary.silu(self.time_mlp_in(time_emb_sin))))
        for i, layer in enumerate(self.layers):
            kp, vp = prefix_kv[i] if prefix_kv is not None else (None, None)
            x = layer(x, adarms_cond, kp, vp, attn_masks[i], cos_per_layer[i], sin_per_layer[i])
        x, _ = self.final_mod(x, adarms_cond)
        return self.action_out_proj(x)


def extract_dm05_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare Blackhole tensors for one DM05 Action Expert flow-matching training step."""
    from lerobot.policies.dm05.core.modeling import (
        VLADynamicCache,
        build_suffix_position_ids,
        extract_prefix_cache_tensors,
        make_suffix_attn_mask,
        posemb_sincos,
    )

    m = pt_policy.model
    ae = m.action_expert
    with torch.no_grad():
        minp = pt_policy._prepare_model_inputs(batch, include_actions=True)
        actions = minp["actions"].float()
        bsize, seq_a, act_dim = actions.shape

        # Frozen VLM prefix prefill -> per-layer KV cache
        kv_cache = VLADynamicCache(m.vlm.config)
        m.vlm.model(
            input_ids=minp["input_ids"],
            attention_mask=minp.get("attention_mask"),
            pixel_values=minp.get("pixel_values"),
            past_key_values=kv_cache,
            use_cache=True,
        )
        pk_list, pv_list = extract_prefix_cache_tensors(kv_cache, num_layers=len(ae.layers))
        prefix_len = int(pk_list[0].shape[2])

        # Flow matching sample (noise at t=1 -> action at t=0, exact DM05 convention)
        t = torch.distributions.Beta(1.5, 1.0).sample((bsize,)).clamp(1e-4, 1.0 - 1e-4)
        noise = torch.randn_like(actions)
        x_t = t[:, None, None] * noise + (1.0 - t[:, None, None]) * actions
        u_t = noise - actions

        time_sin = posemb_sincos(t, m.action_in_proj.out_features, max_period=4.0).float()
        suffix_pos = build_suffix_position_ids(prefix_len, seq_a, bsize, actions.device, input_ids=minp["input_ids"])
        mask_4d = make_suffix_attn_mask(
            input_ids=minp["input_ids"],
            prefix_len=prefix_len,
            suffix_len=seq_a,
            batch_size=bsize,
            device=actions.device,
            dtype=torch.float32,
        )
        dummy_q = torch.zeros((bsize, 1, seq_a, ae.layers[0].self_attn.head_dim), dtype=torch.float32)

        def _up(arr: np.ndarray) -> ttml.autograd.Tensor:
            ten = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
            )
            ten.set_requires_grad(False)
            return ten

        prefix_kv = []
        attn_masks = []
        cos_l = []
        sin_l = []
        for idx, layer in enumerate(ae.layers):
            k_np = pk_list[idx].float().cpu().numpy()
            v_np = pv_list[idx].float().cpu().numpy()
            prefix_kv.append((_up(k_np), _up(v_np)))
            lt = getattr(layer, "attention_type", ae.layer_types[idx] if idx < len(ae.layer_types) else "full_attention")
            c_t, s_t = ae.rotary_emb(dummy_q, suffix_pos, layer_type=lt)
            cos_l.append(_up(c_t.float().cpu().numpy()[:, None, :, :]))
            sin_l.append(_up(s_t.float().cpu().numpy()[:, None, :, :]))
            m_bool = (mask_4d[:, 0, :, -(k_np.shape[2] + seq_a) :] > -1e4).cpu().numpy()
            attn_masks.append(make_attention_mask_tensor(m_bool, mapper=dp_mapper))

        loss_mask_np = np.ones((bsize, 1, seq_a, act_dim), dtype=np.float32)
        if minp.get("action_dim_mask") is not None:
            adm = minp["action_dim_mask"].bool().cpu().numpy()
            loss_mask_np *= adm[:, None, None, :].astype(np.float32)
        if minp.get("action_is_pad") is not None:
            aip = (~minp["action_is_pad"].bool()).cpu().numpy()
            loss_mask_np *= aip[:, None, :, None].astype(np.float32)

    dp_size = mesh_data_size(dp_mapper)
    if sample_weights is not None:
        from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

        loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
    else:
        valid_per_shard = max(1.0, float(loss_mask_np.sum()) / float(dp_size))

    return {
        "noisy_actions": _up(x_t.cpu().numpy()[:, None, :, :]),
        "time_emb_sin": _up(time_sin.cpu().numpy()[:, None, None, :]),
        "prefix_kv": prefix_kv,
        "attn_masks": attn_masks,
        "cos_per_layer": cos_l,
        "sin_per_layer": sin_l,
        "target_velocity": _up(u_t.cpu().numpy()[:, None, :, :]),
        "loss_mask": _up(loss_mask_np),
        "valid_count_per_shard": valid_per_shard,
    }
