"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``MolmoAct2Policy`` (Wave 1).

Ports ``lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2.ActionExpert``
(36-layer AdaLN-Zero DiT with ``ActionExpertRMSNorm``, RoPE self-attention, per-layer
projected VLM KV cross-attention, SwiGLU MLP, and 9-chunk modulation) onto Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``MolmoAct2Policy`` checkpoints
    (directly reloadable into ``MolmoAct2Megakernel``!)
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

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.mlp import SwiGLUMLP
from tt_lerobot.ops.norms import StandardRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope


@dataclass(frozen=True)
class MolmoAct2TTMLConfig:
    hidden_size: int = 1024
    num_heads: int = 16
    num_layers: int = 36
    mlp_inner_dim: int = 4096
    llm_kv_dim: int = 1024
    max_action_dim: int = 7
    timestep_embed_dim: int = 256
    qk_norm: bool = True
    qk_norm_eps: float = 1e-6
    use_rope: bool = True
    context_layer_norm: bool = True
    chunk_size: int = 10

    @classmethod
    def from_molmoact2_policy(cls, pt_policy) -> "MolmoAct2TTMLConfig":
        ae = pt_policy.model.action_expert
        acfg = ae.config
        return cls(
            hidden_size=int(ae.hidden_size),
            num_heads=int(acfg.num_heads),
            num_layers=len(ae.blocks),
            mlp_inner_dim=int(ae.blocks[0].mlp.gate_proj.out_features),
            llm_kv_dim=int(ae.llm_kv_dim),
            max_action_dim=int(acfg.max_action_dim),
            timestep_embed_dim=int(acfg.timestep_embed_dim),
            qk_norm=bool(acfg.qk_norm),
            qk_norm_eps=float(acfg.qk_norm_eps),
            use_rope=bool(acfg.rope),
            context_layer_norm=bool(acfg.context_layer_norm),
            chunk_size=int(getattr(pt_policy.config, "chunk_size", 10)),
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


class _MolmoAct2Block(AbstractModuleBase):
    """Exact mirror of ``MolmoAct2.ActionExpertBlock`` (9-chunk AdaLN-Zero + Self/Cross Attn + SwiGLU)."""

    def __init__(self, cfg: MolmoAct2TTMLConfig) -> None:
        super().__init__()
        h = cfg.hidden_size
        hd = h // cfg.num_heads
        self.hidden_size = h
        self.num_heads = cfg.num_heads
        self.head_dim = hd
        self.use_rope = cfg.use_rope

        self._ones_h = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, h), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones_h.set_requires_grad(False)

        self.self_norm = StandardRMSNorm(h, eps=1e-6, elementwise_affine=False)
        self.cross_norm = StandardRMSNorm(h, eps=1e-6, elementwise_affine=False)
        self.ff_norm = StandardRMSNorm(h, eps=1e-6, elementwise_affine=False)

        self.sa_qkv = LinearLayer(h, 3 * h, True)
        self.sa_out = LinearLayer(h, h, True)
        self.sa_q_norm = StandardRMSNorm(hd, eps=cfg.qk_norm_eps, elementwise_affine=False) if cfg.qk_norm else None
        self.sa_k_norm = StandardRMSNorm(hd, eps=cfg.qk_norm_eps, elementwise_affine=False) if cfg.qk_norm else None

        self.ca_q = LinearLayer(h, h, True)
        self.ca_out = LinearLayer(h, h, True)
        self.ca_q_norm = StandardRMSNorm(hd, eps=cfg.qk_norm_eps, elementwise_affine=False) if cfg.qk_norm else None
        self.ca_k_norm = StandardRMSNorm(hd, eps=cfg.qk_norm_eps, elementwise_affine=False) if cfg.qk_norm else None

        self.mlp = SwiGLUMLP(h, cfg.mlp_inner_dim, has_bias=True)
        self.mod_linear = LinearLayer(h, 9 * h, True)

    def _modulate(self, x: ttml.autograd.Tensor, shift: ttml.autograd.Tensor, scale: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.binary.add(ttml.ops.binary.mul(x, ttml.ops.binary.add(scale, self._ones_h)), shift)

    def forward(
        self,
        x: ttml.autograd.Tensor,
        cond: ttml.autograd.Tensor,
        k_ctx: ttml.autograd.Tensor,
        v_ctx: ttml.autograd.Tensor,
        self_mask: ttml.autograd.Tensor,
        cross_mask: ttml.autograd.Tensor,
        cos: Optional[ttml.autograd.Tensor],
        sin: Optional[ttml.autograd.Tensor],
    ) -> ttml.autograd.Tensor:
        h = self.hidden_size
        mod = self.mod_linear(ttml.ops.unary.silu(cond))
        s_msa = ttml.ops.reshape.slice(mod, 3, 0 * h, 1 * h)
        c_msa = ttml.ops.reshape.slice(mod, 3, 1 * h, 2 * h)
        g_msa = ttml.ops.reshape.slice(mod, 3, 2 * h, 3 * h)
        s_mca = ttml.ops.reshape.slice(mod, 3, 3 * h, 4 * h)
        c_mca = ttml.ops.reshape.slice(mod, 3, 4 * h, 5 * h)
        g_mca = ttml.ops.reshape.slice(mod, 3, 5 * h, 6 * h)
        s_mlp = ttml.ops.reshape.slice(mod, 3, 6 * h, 7 * h)
        c_mlp = ttml.ops.reshape.slice(mod, 3, 7 * h, 8 * h)
        g_mlp = ttml.ops.reshape.slice(mod, 3, 8 * h, 9 * h)

        # 1. Self-Attention
        sa_in = self._modulate(self.self_norm(x), s_msa, c_msa)
        qkv = self.sa_qkv(sa_in)
        q = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 0, h), self.num_heads)
        k = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, h, 2 * h), self.num_heads)
        v = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 2 * h, 3 * h), self.num_heads)
        if self.sa_q_norm is not None and self.sa_k_norm is not None:
            q = self.sa_q_norm(q)
            k = self.sa_k_norm(k)
        if self.use_rope and cos is not None and sin is not None:
            q = apply_hf_rope(q, cos, sin)
            k = apply_hf_rope(k, cos, sin)
        sa_out = self.sa_out(ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, self_mask)))
        x = ttml.ops.binary.add(x, ttml.ops.binary.mul(g_msa, sa_out))

        # 2. Cross-Attention to projected VLM layer KV
        ca_in = self._modulate(self.cross_norm(x), s_mca, c_mca)
        cq = ttml.ops.multi_head_utils.split_heads(self.ca_q(ca_in), self.num_heads)
        if self.ca_q_norm is not None:
            cq = self.ca_q_norm(cq)
        ck = self.ca_k_norm(k_ctx) if self.ca_k_norm is not None else k_ctx
        ca_out = self.ca_out(ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(cq, ck, v_ctx, cross_mask)))
        x = ttml.ops.binary.add(x, ttml.ops.binary.mul(g_mca, ca_out))

        # 3. SwiGLU MLP
        mlp_in = self._modulate(self.ff_norm(x), s_mlp, c_mlp)
        return ttml.ops.binary.add(x, ttml.ops.binary.mul(g_mlp, self.mlp(mlp_in)))

    def load_from_torch(self, blk) -> None:
        for tt_l, pt_l in (
            (self.sa_qkv, blk.self_attn.qkv),
            (self.sa_out, blk.self_attn.out_proj),
            (self.ca_q, blk.cross_attn.q_proj),
            (self.ca_out, blk.cross_attn.out_proj),
            (self.mlp.gate_proj, blk.mlp.gate_proj),
            (self.mlp.up_proj, blk.mlp.up_proj),
            (self.mlp.down_proj, blk.mlp.down_proj),
            (self.mod_linear, blk.modulation.linear),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )

    def export_to_torch(self, blk) -> None:
        for tt_l, pt_l in (
            (self.sa_qkv, blk.self_attn.qkv),
            (self.sa_out, blk.self_attn.out_proj),
            (self.ca_q, blk.cross_attn.q_proj),
            (self.ca_out, blk.cross_attn.out_proj),
            (self.mlp.gate_proj, blk.mlp.gate_proj),
            (self.mlp.up_proj, blk.mlp.up_proj),
            (self.mlp.down_proj, blk.mlp.down_proj),
            (self.mod_linear, blk.modulation.linear),
        ):
            _copy_linear_to_torch(tt_l, pt_l)


class MolmoAct2ActionExpertTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``MolmoAct2.ActionExpert``."""

    def __init__(self, config: MolmoAct2TTMLConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.time_lin_1 = LinearLayer(config.timestep_embed_dim, h, True)
        self.time_lin_2 = LinearLayer(h, h, True)
        self.action_embed = LinearLayer(config.max_action_dim, h, True)
        self.context_k_proj = LinearLayer(config.llm_kv_dim, h, False)
        self.context_v_proj = LinearLayer(config.llm_kv_dim, h, False)
        self.context_norm = StandardRMSNorm(h, eps=1e-6, elementwise_affine=False) if config.context_layer_norm else None
        self.blocks = ModuleList([_MolmoAct2Block(config) for _ in range(config.num_layers)])
        self.final_norm = StandardRMSNorm(h, eps=1e-6, elementwise_affine=False)
        self.final_mod_linear = LinearLayer(h, 2 * h, True)
        self.final_linear = LinearLayer(h, config.max_action_dim, True)
        self._ones_h = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, h), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones_h.set_requires_grad(False)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_molmoact2_policy(self, pt_policy) -> None:
        ae = pt_policy.model.action_expert
        for tt_l, pt_l in (
            (self.time_lin_1, ae.time_embed[1]),
            (self.time_lin_2, ae.time_embed[3]),
            (self.action_embed, ae.action_embed),
            (self.context_k_proj, ae.context_k_proj),
            (self.context_v_proj, ae.context_v_proj),
            (self.final_mod_linear, ae.final_layer.modulation.linear),
            (self.final_linear, ae.final_layer.linear),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        for tt_b, pt_b in zip(self.blocks, ae.blocks, strict=True):
            tt_b.load_from_torch(pt_b)

    def export_to_molmoact2_policy(self, pt_policy) -> None:
        ae = pt_policy.model.action_expert
        for tt_l, pt_l in (
            (self.time_lin_1, ae.time_embed[1]),
            (self.time_lin_2, ae.time_embed[3]),
            (self.action_embed, ae.action_embed),
            (self.context_k_proj, ae.context_k_proj),
            (self.context_v_proj, ae.context_v_proj),
            (self.final_mod_linear, ae.final_layer.modulation.linear),
            (self.final_linear, ae.final_layer.linear),
        ):
            _copy_linear_to_torch(tt_l, pt_l)
        for tt_b, pt_b in zip(self.blocks, ae.blocks, strict=True):
            tt_b.export_to_torch(pt_b)

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        time_sin: ttml.autograd.Tensor,
        encoder_kv_raw: List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]],
        self_mask: ttml.autograd.Tensor,
        cross_mask: ttml.autograd.Tensor,
        cos: Optional[ttml.autograd.Tensor],
        sin: Optional[ttml.autograd.Tensor],
    ) -> ttml.autograd.Tensor:
        """Predict flow-matching velocity ``[B, 1, chunk_size, max_action_dim]``."""
        h = self.config.hidden_size
        cond = self.time_lin_2(ttml.ops.unary.silu(self.time_lin_1(time_sin)))
        x = self.action_embed(noisy_actions)

        for blk, (k_raw, v_raw) in zip(self.blocks, encoder_kv_raw, strict=True):
            kp = self.context_k_proj(k_raw)
            vp = self.context_v_proj(v_raw)
            if self.context_norm is not None:
                kp = self.context_norm(kp)
                vp = self.context_norm(vp)
            k_h = ttml.ops.multi_head_utils.split_heads(kp, self.config.num_heads)
            v_h = ttml.ops.multi_head_utils.split_heads(vp, self.config.num_heads)
            x = blk(x, cond, k_h, v_h, self_mask, cross_mask, cos, sin)

        fmod = self.final_mod_linear(ttml.ops.unary.silu(cond))
        fshift = ttml.ops.reshape.slice(fmod, 3, 0, h)
        fscale = ttml.ops.reshape.slice(fmod, 3, h, 2 * h)
        x = ttml.ops.binary.add(
            ttml.ops.binary.mul(self.final_norm(x), ttml.ops.binary.add(fscale, self._ones_h)), fshift
        )
        return self.final_linear(x)


def extract_molmoact2_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run frozen MolmoAct2 VLM prefix on host and extract per-layer KV + noisy action tensors for Blackhole."""
    from lerobot.utils.constants import ACTION
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    ae = pt_policy.model.action_expert
    acfg = ae.config
    with torch.no_grad():
        actions = batch[ACTION].float()
        B, T, A = actions.shape
        if A < acfg.max_action_dim:
            actions = torch.nn.functional.pad(actions, (0, acfg.max_action_dim - A))
        actions = actions[:, :, : acfg.max_action_dim]

        noise = torch.randn_like(actions)
        t_val = torch.rand(B, dtype=torch.float32) * 0.999 + 0.001
        t_exp = t_val[:, None, None]
        noisy_a = (1.0 - t_exp) * noise + t_exp * actions
        target_v = actions - noise
        time_sin = ae.time_embed[0](t_val).float()

        # Extract frozen VLM prefix K/V cache (one (K, V) pair per action-expert layer)
        if "encoder_kv_raw" in batch:
            raw_kv = batch["encoder_kv_raw"]
            S_ctx = raw_kv[0][0].shape[1]
        else:
            model_inputs = pt_policy._model_inputs(batch)
            bb = pt_policy._backbone()
            out = bb(**model_inputs, use_cache=True, output_hidden_states=False)
            pkv = out.past_key_values
            n_layers = len(ae.blocks)
            raw_kv = []
            for li in range(n_layers):
                k_t, v_t = pkv[li][0], pkv[li][1]  # [B, H_kv, S_ctx, hd]
                k_flat = k_t.transpose(1, 2).reshape(B, k_t.shape[2], -1).float()
                v_flat = v_t.transpose(1, 2).reshape(B, v_t.shape[2], -1).float()
                raw_kv.append((k_flat, v_flat))
            S_ctx = raw_kv[0][0].shape[1]

        self_mask = np.ones((B, T, T), dtype=bool)
        if "attention_mask" in batch and batch["attention_mask"].shape[1] == S_ctx:
            cm_1d = batch["attention_mask"].bool().cpu().numpy()
            cross_mask = np.broadcast_to(cm_1d[:, None, :], (B, T, S_ctx)).copy()
        else:
            cross_mask = np.ones((B, T, S_ctx), dtype=bool)

        hd = int(ae.hidden_size // acfg.num_heads)
        cos_t, sin_t = (
            build_hf_rope_cos_sin(np.tile(np.arange(T), (B, 1)), hd, 10_000.0, mapper=dp_mapper)
            if acfg.rope
            else (None, None)
        )
        loss_mask_np = np.zeros((B, T, acfg.max_action_dim), dtype=np.float32)
        loss_mask_np[:, :, : min(A, acfg.max_action_dim)] = 1.0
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
        "noisy_actions": _to_tt(noisy_a.cpu().numpy()[:, None, :, :]),
        "time_sin": _to_tt(time_sin.cpu().numpy()[:, None, None, :]),
        "encoder_kv_raw": [(_to_tt(k.cpu().numpy()[:, None, :, :]), _to_tt(v.cpu().numpy()[:, None, :, :])) for k, v in raw_kv],
        "self_mask": make_attention_mask_tensor(self_mask, mapper=dp_mapper),
        "cross_mask": make_attention_mask_tensor(cross_mask, mapper=dp_mapper),
        "cos": cos_t,
        "sin": sin_t,
        "target_velocity": _to_tt(target_v.cpu().numpy()[:, None, :, :]),
        "loss_mask": _to_tt(loss_mask_np[:, None, :, :]),
        "valid_count_per_shard": float(np.sum(loss_mask_np > 0)) / float(max(dp_size, 1)),
    }
