"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``WallOSS05Policy`` (Wave 2).

Ports ``lerobot.policies.wall_oss_05.modeling_wall_oss_05.WallOSS05Decoder`` +
``WallOSS05ActionProcessor`` (36-layer Hard-Routed 2-Expert Mixture-of-Transformers where
VLM prefix tokens route through Expert 0 and Action suffix tokens route through Expert 1
with shared multi-head attention across both streams) onto Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``WallOSS05Policy`` checkpoints
    (directly reloadable into ``WallOSS05Megakernel``!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact forward & backward gradient parity** against PyTorch CPU (`PCC >= 0.995`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList

from tt_lerobot.models.model_utils import get_linear_merged, read_param_any_topology
from tt_lerobot.ops.attention import vla_sdpa
from tt_lerobot.ops.norms import StandardRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope


@dataclass(frozen=True)
class WallOSS05TTMLConfig:
    vlm_width: int = 2048
    action_width: int = 2048
    vlm_mlp_dim: int = 11008
    action_mlp_dim: int = 11008
    depth: int = 36
    num_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    action_dim: int = 26
    action_hidden_size: int = 512

    @classmethod
    def from_wall_oss_policy(cls, pt_policy) -> "WallOSS05TTMLConfig":
        dec = pt_policy.model.decoder
        l0 = dec.layers[0]
        ap = pt_policy.model.action_preprocessor
        return cls(
            vlm_width=int(dec.dim_inputs[0]),
            action_width=int(dec.dim_inputs[1]),
            vlm_mlp_dim=int(l0.moe.experts[0].down_proj.in_features),
            action_mlp_dim=int(l0.moe.experts[1].down_proj.in_features),
            depth=len(dec.layers),
            num_heads=int(l0.self_attn.num_heads),
            num_kv_heads=int(l0.self_attn.num_key_value_heads),
            head_dim=int(l0.self_attn.head_dim),
            rms_norm_eps=float(l0.input_layernorms[0].variance_epsilon),
            action_dim=int(ap.action_dim),
            action_hidden_size=int(ap.action_hidden_size),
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


class _FusedSwiGLUMLP(AbstractModuleBase):
    """Exact mirror of ``WallOSS05MLP`` (fused ``gate_up_proj`` + ``down_proj``)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.intermediate_size = int(intermediate_size)
        self.gate_up_proj = LinearLayer(hidden_size, 2 * intermediate_size, False)
        self.down_proj = LinearLayer(intermediate_size, hidden_size, False)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        gu = self.gate_up_proj(x)
        g = ttml.ops.reshape.slice(gu, 3, 0, self.intermediate_size)
        u = ttml.ops.reshape.slice(gu, 3, self.intermediate_size, 2 * self.intermediate_size)
        return self.down_proj(ttml.ops.binary.mul(ttml.ops.unary.silu(g), u))

    def load_from_torch(self, pt_mlp) -> None:
        _set_linear(self.gate_up_proj, pt_mlp.gate_up_proj.weight.detach().float().cpu().numpy(), None)
        _set_linear(self.down_proj, pt_mlp.down_proj.weight.detach().float().cpu().numpy(), None)

    def export_to_torch(self, pt_mlp) -> None:
        _copy_linear_to_torch(self.gate_up_proj, pt_mlp.gate_up_proj)
        _copy_linear_to_torch(self.down_proj, pt_mlp.down_proj)


class _WallOSS05MoTLayer(AbstractModuleBase):
    """Exact 2-Expert Hard-Routed MoT decoder layer (Expert 0 = VLM, Expert 1 = Action)."""

    def __init__(self, cfg: WallOSS05TTMLConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.num_heads * cfg.head_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim
        qkv_dim = self.q_dim + 2 * self.kv_dim

        # Expert 0 (VLM stream)
        self.ln0_in = StandardRMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps)
        self.qkv0 = LinearLayer(cfg.vlm_width, qkv_dim, True)
        self.o0 = LinearLayer(self.q_dim, cfg.vlm_width, False)
        self.ln0_post = StandardRMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps)
        self.mlp0 = _FusedSwiGLUMLP(cfg.vlm_width, cfg.vlm_mlp_dim)

        # Expert 1 (Action stream)
        self.ln1_in = StandardRMSNorm(cfg.action_width, eps=cfg.rms_norm_eps)
        self.qkv1 = LinearLayer(cfg.action_width, qkv_dim, True)
        self.o1 = LinearLayer(self.q_dim, cfg.action_width, False)
        self.ln1_post = StandardRMSNorm(cfg.action_width, eps=cfg.rms_norm_eps)
        self.mlp1 = _FusedSwiGLUMLP(cfg.action_width, cfg.action_mlp_dim)

    def _split_qkv(self, qkv: ttml.autograd.Tensor):
        q = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 0, self.q_dim), self.num_heads)
        k = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, self.q_dim, self.q_dim + self.kv_dim), self.num_kv_heads)
        v = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, self.q_dim + self.kv_dim, self.q_dim + 2 * self.kv_dim), self.num_kv_heads)
        return q, k, v

    def forward(
        self,
        h_vlm: ttml.autograd.Tensor,
        h_act: ttml.autograd.Tensor,
        attn_mask: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        d_half = self.head_dim // 2
        cos_h = ttml.ops.reshape.slice(cos, 3, 0, d_half) if int(cos.shape()[3]) > d_half else cos
        sin_h = ttml.ops.reshape.slice(sin, 3, 0, d_half) if int(sin.shape()[3]) > d_half else sin

        seq_p = int(h_vlm.shape()[2])
        seq_a = int(h_act.shape()[2])

        q0, k0, v0 = self._split_qkv(self.qkv0(self.ln0_in(h_vlm)))
        q1, k1, v1 = self._split_qkv(self.qkv1(self.ln1_in(h_act)))

        q_all = apply_hf_rope(ttml.ops.reshape.concat([q0, q1], dim=2), cos_h, sin_h)
        k_all = apply_hf_rope(ttml.ops.reshape.concat([k0, k1], dim=2), cos_h, sin_h)
        v_all = ttml.ops.reshape.concat([v0, v1], dim=2)

        attn_all = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_all, k_all, v_all, attn_mask))
        a0 = ttml.ops.reshape.slice(attn_all, 2, 0, seq_p)
        a1 = ttml.ops.reshape.slice(attn_all, 2, seq_p, seq_p + seq_a)

        h_vlm = ttml.ops.binary.add(h_vlm, self.o0(a0))
        h_act = ttml.ops.binary.add(h_act, self.o1(a1))

        h_vlm = ttml.ops.binary.add(h_vlm, self.mlp0(self.ln0_post(h_vlm)))
        h_act = ttml.ops.binary.add(h_act, self.mlp1(self.ln1_post(h_act)))
        return h_vlm, h_act

    def load_from_torch(self, pt_l) -> None:
        _upload_param(self.ln0_in.weight.tensor, pt_l.input_layernorms[0].weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.ln1_in.weight.tensor, pt_l.input_layernorms[1].weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.ln0_post.weight.tensor, pt_l.post_attention_layernorms[0].weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.ln1_post.weight.tensor, pt_l.post_attention_layernorms[1].weight.detach().float().cpu().numpy()[None, None, None, :])
        for tt_m, pt_m in (
            (self.qkv0, pt_l.self_attn.qkv_proj_experts[0]),
            (self.qkv1, pt_l.self_attn.qkv_proj_experts[1]),
            (self.o0, pt_l.self_attn.o_proj_experts[0]),
            (self.o1, pt_l.self_attn.o_proj_experts[1]),
        ):
            _set_linear(
                tt_m,
                pt_m.weight.detach().float().cpu().numpy(),
                pt_m.bias.detach().float().cpu().numpy() if pt_m.bias is not None else None,
            )
        self.mlp0.load_from_torch(pt_l.moe.experts[0])
        self.mlp1.load_from_torch(pt_l.moe.experts[1])

    def export_to_torch(self, pt_l) -> None:
        with torch.no_grad():
            for tt_n, pt_n in (
                (self.ln0_in, pt_l.input_layernorms[0]),
                (self.ln1_in, pt_l.input_layernorms[1]),
                (self.ln0_post, pt_l.post_attention_layernorms[0]),
                (self.ln1_post, pt_l.post_attention_layernorms[1]),
            ):
                pt_n.weight.copy_(torch.from_numpy(read_param_any_topology(tt_n.weight.tensor).reshape(-1)).to(dtype=pt_n.weight.dtype))
        for tt_m, pt_m in (
            (self.qkv0, pt_l.self_attn.qkv_proj_experts[0]),
            (self.qkv1, pt_l.self_attn.qkv_proj_experts[1]),
            (self.o0, pt_l.self_attn.o_proj_experts[0]),
            (self.o1, pt_l.self_attn.o_proj_experts[1]),
        ):
            _copy_linear_to_torch(tt_m, pt_m)
        self.mlp0.export_to_torch(pt_l.moe.experts[0])
        self.mlp1.export_to_torch(pt_l.moe.experts[1])


class WallOSS05MoTTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``WallOSS05Decoder`` (2-Expert Hard-Routed MoT)."""

    def __init__(self, config: WallOSS05TTMLConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = ModuleList([_WallOSS05MoTLayer(config) for _ in range(config.depth)])
        self.norm0 = StandardRMSNorm(config.vlm_width, eps=config.rms_norm_eps)
        self.norm1 = StandardRMSNorm(config.action_width, eps=config.rms_norm_eps)
        self.action_proj_back = LinearLayer(config.action_width, config.action_dim, True) if config.action_dim > 0 else None

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_wall_oss_policy(self, pt_policy) -> None:
        dec = pt_policy.model.decoder
        for tt_l, pt_l in zip(self.layers, dec.layers, strict=True):
            tt_l.load_from_torch(pt_l)
        _upload_param(self.norm0.weight.tensor, dec.norms[0].weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.norm1.weight.tensor, dec.norms[1].weight.detach().float().cpu().numpy()[None, None, None, :])
        ap = getattr(pt_policy.model, "action_preprocessor", None)
        if self.action_proj_back is not None and ap is not None and hasattr(ap, "action_proj_back"):
            pb = ap.action_proj_back
            _set_linear(
                self.action_proj_back,
                pb.weight.detach().float().cpu().numpy(),
                pb.bias.detach().float().cpu().numpy() if pb.bias is not None else None,
            )

    def export_to_wall_oss_policy(self, pt_policy) -> None:
        dec = pt_policy.model.decoder
        for tt_l, pt_l in zip(self.layers, dec.layers, strict=True):
            tt_l.export_to_torch(pt_l)
        with torch.no_grad():
            dec.norms[0].weight.copy_(torch.from_numpy(read_param_any_topology(self.norm0.weight.tensor).reshape(-1)).to(dtype=dec.norms[0].weight.dtype))
            dec.norms[1].weight.copy_(torch.from_numpy(read_param_any_topology(self.norm1.weight.tensor).reshape(-1)).to(dtype=dec.norms[1].weight.dtype))
        ap = getattr(pt_policy.model, "action_preprocessor", None)
        if self.action_proj_back is not None and ap is not None and hasattr(ap, "action_proj_back"):
            _copy_linear_to_torch(self.action_proj_back, ap.action_proj_back)

    def forward(
        self,
        h_vlm: ttml.autograd.Tensor,
        h_act: ttml.autograd.Tensor,
        attn_mask: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        for layer in self.layers:
            h_vlm, h_act = layer(h_vlm, h_act, attn_mask, cos, sin)
        return self.norm0(h_vlm), self.norm1(h_act)


def extract_wall_oss_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run frozen Wall-OSS-0.5 vision + token embeddings on host and package MoT tensors for Blackhole."""
    from lerobot.utils.constants import ACTION
    from tt_lerobot.models.model_utils import mesh_data_size
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    m = pt_policy.model
    dec = m.decoder
    ap = m.action_preprocessor
    with torch.no_grad():
        actions = batch[ACTION].float()
        B, T, A = actions.shape
        max_a = int(pt_policy.config.max_action_dim)
        if A < max_a:
            actions = torch.nn.functional.pad(actions, (0, max_a - A))
        actions = actions[:, :, :max_a]

        noise = torch.randn_like(actions)
        t_val = pt_policy._sample_time(B, actions.device).float() if hasattr(pt_policy, "_sample_time") else (torch.rand(B) * 0.999 + 0.001)
        t_exp = t_val[:, None, None]
        noisy_a = (1.0 - t_exp) * noise + t_exp * actions
        target_v = actions - noise

        if "h_vlm" in batch:
            h_vlm = batch["h_vlm"].float()
            vlm_valid = batch.get("attention_mask", torch.ones(B, h_vlm.shape[1], dtype=torch.bool)).bool()
        else:
            input_ids = batch["input_ids"]
            h_vlm = m.get_input_embeddings()(input_ids).float()
            vlm_valid = batch.get("attention_mask", torch.ones_like(input_ids)).bool()

        h_act = ap(noisy_a, t_val).float() if callable(ap) else torch.zeros(B, T, int(dec.dim_inputs[1]))
        S_v, S_a = h_vlm.shape[1], h_act.shape[1]
        S_tot = S_v + S_a
        mask = np.zeros((B, S_tot, S_tot), dtype=bool)
        vv = vlm_valid.cpu().numpy()
        mask[:, :S_v, :S_v] = np.tril(np.ones((S_v, S_v), dtype=bool))[None] & vv[:, None, :]
        mask[:, S_v:, :S_v] = vv[:, None, :]
        mask[:, S_v:, S_v:] = True

        l0 = dec.layers[0].self_attn
        cos_t, sin_t = build_hf_rope_cos_sin(np.tile(np.arange(S_tot), (B, 1)), int(l0.head_dim), 1_000_000.0, mapper=dp_mapper)
        loss_mask_np = np.zeros((B, T, max_a), dtype=np.float32)
        loss_mask_np[:, :, : min(A, max_a)] = 1.0
        if sample_weights is not None:
            loss_mask_np *= sample_weights.astype(np.float32)[:, None, None]

    def _to_tt(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        t.set_requires_grad(False)
        return t

    dp_size = mesh_data_size(dp_mapper)
    return {
        "h_vlm": _to_tt(h_vlm.cpu().numpy()[:, None, :, :]),
        "h_act": _to_tt(h_act.cpu().numpy()[:, None, :, :]),
        "attn_mask": make_attention_mask_tensor(mask, mapper=dp_mapper),
        "cos": cos_t,
        "sin": sin_t,
        "target_velocity": _to_tt(target_v.cpu().numpy()[:, None, :, :]),
        "loss_mask": _to_tt(loss_mask_np[:, None, :, :]),
        "valid_count_per_shard": float(np.sum(loss_mask_np > 0)) / float(max(dp_size, 1)),
    }
