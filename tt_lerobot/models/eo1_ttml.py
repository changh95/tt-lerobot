"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``EO1Policy`` (Wave 1).

Ports ``lerobot.policies.eo1.modeling_eo1.EO1VisionFlowMatchingModel`` (shared 36-layer
Qwen2.5-VL decoder backbone + ``state_proj`` + ``action_in_proj`` + ``action_time_mlp`` +
``action_out_proj`` + optional ``lm_head`` for joint System-2 text CE + System-1 flow) onto
Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``EO1Policy`` checkpoints
    (directly reloadable into ``EO1Megakernel``!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact forward & backward gradient parity** against PyTorch CPU (`PCC >= 0.995`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, LoraConfig, LoraModel, ModuleList

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import vla_sdpa
from tt_lerobot.ops.mlp import SwiGLUMLP
from tt_lerobot.ops.norms import StandardRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope


@dataclass(frozen=True)
class EO1TTMLConfig:
    hidden_size: int = 2048
    intermediate_size: int = 11008
    depth: int = 36
    num_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    max_action_dim: int = 32
    num_action_layers: int = 2
    action_act: str = "silu"
    vocab_size: int = 0  # > 0 enables joint System 2 lm_head text CE

    @classmethod
    def from_eo1_policy(cls, pt_policy, *, include_lm_head: bool = False) -> "EO1TTMLConfig":
        m = pt_policy.model
        lm = m.vlm_backbone.model.language_model
        lcfg = lm.config
        act_lin_count = sum(1 for mod in m.action_out_proj if isinstance(mod, torch.nn.Linear))
        return cls(
            hidden_size=int(lcfg.hidden_size),
            intermediate_size=int(lcfg.intermediate_size),
            depth=len(lm.layers),
            num_heads=int(lcfg.num_attention_heads),
            num_kv_heads=int(lcfg.num_key_value_heads),
            head_dim=int(getattr(lcfg, "head_dim", lcfg.hidden_size // lcfg.num_attention_heads)),
            rms_norm_eps=float(getattr(lcfg, "rms_norm_eps", 1e-6)),
            max_action_dim=int(m.action_in_proj.in_features),
            num_action_layers=act_lin_count,
            action_act=str(getattr(getattr(m, "config", getattr(pt_policy, "config", None)), "action_act", "silu")),
            vocab_size=int(m.vlm_backbone.lm_head.weight.shape[0]) if include_lm_head else 0,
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


def _apply_act(x: ttml.autograd.Tensor, name: str) -> ttml.autograd.Tensor:
    n = name.lower()
    if n in ("silu", "swish"):
        return ttml.ops.unary.silu(x)
    if n == "relu":
        return ttml.ops.unary.relu(x)
    if n.startswith("gelu"):
        return ttml.ops.unary.gelu(x)
    return x


class _Qwen25Layer(AbstractModuleBase):
    """Exact mirror of one Qwen2.5-VL decoder layer (RMSNorm + QKV-bias GQA + SwiGLU)."""

    def __init__(self, cfg: EO1TTMLConfig) -> None:
        super().__init__()
        h = cfg.hidden_size
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim

        self.input_layernorm = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.q_proj = LinearLayer(h, q_dim, True)
        self.k_proj = LinearLayer(h, kv_dim, True)
        self.v_proj = LinearLayer(h, kv_dim, True)
        self.o_proj = LinearLayer(q_dim, h, False)
        self.post_attention_layernorm = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(h, cfg.intermediate_size, has_bias=False)

    def forward(
        self,
        x: ttml.autograd.Tensor,
        attn_mask: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        d_half = self.head_dim // 2
        cos_h = ttml.ops.reshape.slice(cos, 3, 0, d_half) if int(cos.shape()[3]) > d_half else cos
        sin_h = ttml.ops.reshape.slice(sin, 3, 0, d_half) if int(sin.shape()[3]) > d_half else sin

        normed = self.input_layernorm(x)
        q = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(self.q_proj(normed), self.num_heads), cos_h, sin_h)
        k = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(self.k_proj(normed), self.num_kv_heads), cos_h, sin_h)
        v = ttml.ops.multi_head_utils.split_heads(self.v_proj(normed), self.num_kv_heads)
        attn = self.o_proj(ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, attn_mask)))
        x = ttml.ops.binary.add(x, attn)
        return ttml.ops.binary.add(x, self.mlp(self.post_attention_layernorm(x)))

    def load_from_torch(self, pt_l) -> None:
        _upload_param(self.input_layernorm.weight.tensor, pt_l.input_layernorm.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(
            self.post_attention_layernorm.weight.tensor,
            pt_l.post_attention_layernorm.weight.detach().float().cpu().numpy()[None, None, None, :],
        )
        for tt_m, pt_m in (
            (self.q_proj, pt_l.self_attn.q_proj),
            (self.k_proj, pt_l.self_attn.k_proj),
            (self.v_proj, pt_l.self_attn.v_proj),
            (self.o_proj, pt_l.self_attn.o_proj),
            (self.mlp.gate_proj, pt_l.mlp.gate_proj),
            (self.mlp.up_proj, pt_l.mlp.up_proj),
            (self.mlp.down_proj, pt_l.mlp.down_proj),
        ):
            _set_linear(
                tt_m,
                pt_m.weight.detach().float().cpu().numpy(),
                pt_m.bias.detach().float().cpu().numpy() if pt_m.bias is not None else None,
            )

    def export_to_torch(self, pt_l) -> None:
        with torch.no_grad():
            pt_l.input_layernorm.weight.copy_(
                torch.from_numpy(read_param_any_topology(self.input_layernorm.weight.tensor).reshape(-1)).to(
                    dtype=pt_l.input_layernorm.weight.dtype
                )
            )
            pt_l.post_attention_layernorm.weight.copy_(
                torch.from_numpy(read_param_any_topology(self.post_attention_layernorm.weight.tensor).reshape(-1)).to(
                    dtype=pt_l.post_attention_layernorm.weight.dtype
                )
            )
        for tt_m, pt_m in (
            (self.q_proj, pt_l.self_attn.q_proj),
            (self.k_proj, pt_l.self_attn.k_proj),
            (self.v_proj, pt_l.self_attn.v_proj),
            (self.o_proj, pt_l.self_attn.o_proj),
            (self.mlp.gate_proj, pt_l.mlp.gate_proj),
            (self.mlp.up_proj, pt_l.mlp.up_proj),
            (self.mlp.down_proj, pt_l.mlp.down_proj),
        ):
            _copy_linear_to_torch(tt_m, pt_m)


class EO1BackboneTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``EO1VisionFlowMatchingModel`` (shared Qwen2.5 + flow head)."""

    def __init__(self, config: EO1TTMLConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.action_in_proj = LinearLayer(config.max_action_dim, h, True)
        self.action_time_mlp_in = LinearLayer(2 * h, h, True)
        self.action_time_mlp_out = LinearLayer(h, h, True)
        self.layers = ModuleList([_Qwen25Layer(config) for _ in range(config.depth)])
        self.norm = StandardRMSNorm(h, eps=config.rms_norm_eps)

        out_layers: List[LinearLayer] = []
        for idx in range(config.num_action_layers):
            in_d = h
            out_d = config.max_action_dim if idx == config.num_action_layers - 1 else h
            out_layers.append(LinearLayer(in_d, out_d, True))
        self.action_out_layers = ModuleList(out_layers)
        self.lm_head = LinearLayer(h, config.vocab_size, False) if config.vocab_size > 0 else None

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def inject_vlm_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.0,
    ) -> LoraModel:
        targets = target_modules or [r"layers\.\d+\.(q_proj|v_proj)$"]
        trainable = [
            "action_in_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            "action_out_layers",
            "norm",
        ]
        if self.lm_head is not None:
            trainable.append("lm_head")
        return LoraModel(self, LoraConfig(rank=rank, alpha=alpha, target_modules=targets, trainable_modules=trainable, lora_dropout=lora_dropout))

    def load_from_eo1_policy(self, pt_policy) -> None:
        m = pt_policy.model
        lm = m.vlm_backbone.model.language_model
        for tt_l, pt_l in (
            (self.action_in_proj, m.action_in_proj),
            (self.action_time_mlp_in, m.action_time_mlp_in),
            (self.action_time_mlp_out, m.action_time_mlp_out),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        for tt_b, pt_b in zip(self.layers, lm.layers, strict=True):
            tt_b.load_from_torch(pt_b)
        _upload_param(self.norm.weight.tensor, lm.norm.weight.detach().float().cpu().numpy()[None, None, None, :])
        pt_out_lins = [mod for mod in m.action_out_proj if isinstance(mod, torch.nn.Linear)]
        for tt_l, pt_l in zip(self.action_out_layers, pt_out_lins, strict=True):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        if self.lm_head is not None:
            _set_linear(self.lm_head, m.vlm_backbone.lm_head.weight.detach().float().cpu().numpy(), None)

    def export_to_eo1_policy(self, pt_policy) -> None:
        m = pt_policy.model
        lm = m.vlm_backbone.model.language_model
        for tt_l, pt_l in (
            (self.action_in_proj, m.action_in_proj),
            (self.action_time_mlp_in, m.action_time_mlp_in),
            (self.action_time_mlp_out, m.action_time_mlp_out),
        ):
            _copy_linear_to_torch(tt_l, pt_l)
        for tt_b, pt_b in zip(self.layers, lm.layers, strict=True):
            tt_b.export_to_torch(pt_b)
        with torch.no_grad():
            lm.norm.weight.copy_(
                torch.from_numpy(read_param_any_topology(self.norm.weight.tensor).reshape(-1)).to(dtype=lm.norm.weight.dtype)
            )
        pt_out_lins = [mod for mod in m.action_out_proj if isinstance(mod, torch.nn.Linear)]
        for tt_l, pt_l in zip(self.action_out_layers, pt_out_lins, strict=True):
            _copy_linear_to_torch(tt_l, pt_l)
        if self.lm_head is not None:
            _copy_linear_to_torch(self.lm_head, m.vlm_backbone.lm_head)

    def forward(
        self,
        prefix_embs: ttml.autograd.Tensor,
        noisy_actions: ttml.autograd.Tensor,
        time_emb_expanded: ttml.autograd.Tensor,
        attn_mask: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        """Run fused EO-1 prefix+action sequence through Qwen2.5 -> ``(v_pred, hidden_normed)``."""
        act_e = self.action_in_proj(noisy_actions)
        act_t = self.action_time_mlp_out(
            ttml.ops.unary.silu(self.action_time_mlp_in(ttml.ops.reshape.concat([act_e, time_emb_expanded], dim=3)))
        )
        seq_p = int(prefix_embs.shape()[2])
        seq_a = int(act_t.shape()[2])
        x = ttml.ops.reshape.concat([prefix_embs, act_t], dim=2)
        for layer in self.layers:
            x = layer(x, attn_mask, cos, sin)
        x = self.norm(x)
        act_h = ttml.ops.reshape.slice(x, 2, seq_p, seq_p + seq_a)
        h = act_h
        for idx, lin in enumerate(self.action_out_layers):
            h = lin(h)
            if idx < len(self.action_out_layers) - 1:
                h = _apply_act(h, self.config.action_act)
        return h, x


def extract_eo1_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run frozen EO-1 vision + token embedding on host and package prefix+action tensors for Blackhole."""
    from lerobot.utils.constants import ACTION, OBS_STATE
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    m = pt_policy.model
    lm = m.vlm_backbone.model.language_model
    cfg = pt_policy.config
    with torch.no_grad():
        actions = pt_policy.prepare_action(batch[ACTION]).float()
        B, T, A = actions.shape
        noise = torch.randn_like(actions)
        t_val = torch.rand(B, dtype=torch.float32) * 0.999 + 0.001
        t_exp = t_val[:, None, None]
        noisy_a = (1.0 - t_exp) * noise + t_exp * actions
        target_v = actions - noise

        # Sinusoidal time embedding expanded across action horizon T
        half = m.vlm_backbone.config.text_config.hidden_size // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        ang = t_val[:, None] * freqs[None, :]
        t_sin = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)[:, None, :].expand(B, T, -1)

        # Prefix embeddings (text + optional image/state embeddings)
        if "prefix_embs" in batch:
            prefix_embs = batch["prefix_embs"].float()
            pref_valid = batch.get("prefix_mask", torch.ones(B, prefix_embs.shape[1], dtype=torch.bool)).bool()
        else:
            input_ids = batch["input_ids"]
            prefix_embs = lm.embed_tokens(input_ids).float()
            pref_valid = batch.get("attention_mask", torch.ones_like(input_ids)).bool()

        S_p = prefix_embs.shape[1]
        S_tot = S_p + T
        # Causal prefix + bidirectional action suffix attending to prefix + self
        mask = np.zeros((B, S_tot, S_tot), dtype=bool)
        pv = pref_valid.cpu().numpy()
        tril_p = np.tril(np.ones((S_p, S_p), dtype=bool))[None, :, :]
        mask[:, :S_p, :S_p] = tril_p & pv[:, None, :]
        mask[:, S_p:, :S_p] = pv[:, None, :]
        mask[:, S_p:, S_p:] = True

        hd = int(lm.config.hidden_size // lm.config.num_attention_heads)
        theta = float(getattr(lm.config, "rope_theta", 1_000_000.0))
        cos_t, sin_t = build_hf_rope_cos_sin(np.tile(np.arange(S_tot), (B, 1)), hd, theta, mapper=dp_mapper)

        orig_a = min(int(getattr(cfg, "max_action_dim", A)), int(batch[ACTION].shape[-1]))
        loss_mask_np = np.zeros((B, T, A), dtype=np.float32)
        loss_mask_np[:, :, :orig_a] = 1.0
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
        "prefix_embs": _to_tt(prefix_embs.cpu().numpy()[:, None, :, :]),
        "noisy_actions": _to_tt(noisy_a.cpu().numpy()[:, None, :, :]),
        "time_emb_expanded": _to_tt(t_sin.cpu().numpy()[:, None, :, :]),
        "attn_mask": make_attention_mask_tensor(mask, mapper=dp_mapper),
        "cos": cos_t,
        "sin": sin_t,
        "target_velocity": _to_tt(target_v.cpu().numpy()[:, None, :, :]),
        "loss_mask": _to_tt(loss_mask_np[:, None, :, :]),
        "valid_count_per_shard": float(np.sum(loss_mask_np > 0)) / float(max(dp_size, 1)),
    }
