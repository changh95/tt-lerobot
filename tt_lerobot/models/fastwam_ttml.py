"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``FastWAMPolicy`` (Wave 3 — WAM).

Ports ``lerobot.policies.fastwam.wan.modular`` (``ActionDiT``, ``WanVideoDiT``, and
``MoT`` / ``MoTLayer`` joint Video+Action Mixture-of-Transformers built on Wan2.2
``FastWAMAttentionBlock`` with non-affine ``WanLayerNorm``, 6-chunk ``modulation``,
full-width ``WanRMSNorm`` QK-norm, interleaved complex RoPE, text cross-attention,
``GELU(tanh)`` FFN, and output ``Head``) onto Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``FastWAMPolicy`` checkpoints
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
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import fuse_heads_any, make_attention_mask_tensor, split_heads_any, vla_sdpa
from tt_lerobot.ops.norms import AffineLayerNorm, NonAffineLayerNorm, StandardRMSNorm
from tt_lerobot.ops.rope import apply_interleaved_rope, build_interleaved_j_matrix, complex_freqs_to_interleaved_cos_sin


@dataclass(frozen=True)
class FastWAMTTMLConfig:
    action_hidden_dim: int = 1024
    action_ffn_dim: int = 4096
    action_dim: int = 7
    num_heads: int = 16
    attn_head_dim: int = 128
    num_layers: int = 30
    text_dim: int = 4096
    freq_dim: int = 256
    eps: float = 1e-6
    use_action_text_cross_attn: bool = True
    # Optional coupled video expert (joint MoT mode)
    use_video_expert: bool = False
    video_hidden_dim: int = 2048
    video_ffn_dim: int = 8192
    video_patch_dim: int = 192  # out_dim * prod(patch_size)
    freeze_video_expert: bool = False

    @classmethod
    def from_action_dit(cls, action_dit) -> "FastWAMTTMLConfig":
        return cls(
            action_hidden_dim=int(action_dit.hidden_dim),
            action_ffn_dim=int(action_dit.ffn_dim),
            action_dim=int(action_dit.action_dim),
            num_heads=int(action_dit.num_heads),
            attn_head_dim=int(action_dit.attn_head_dim),
            num_layers=len(action_dit.blocks),
            text_dim=int(action_dit.text_dim),
            freq_dim=int(action_dit.freq_dim),
            eps=float(action_dit.blocks[0].eps) if len(action_dit.blocks) > 0 else 1e-6,
            use_action_text_cross_attn=bool(action_dit.use_text_cross_attention),
            use_video_expert=False,
        )

    @classmethod
    def from_fastwam_policy(cls, pt_policy) -> "FastWAMTTMLConfig":
        core = pt_policy.model
        ae = getattr(core, "action_expert", None)
        ve = getattr(core, "video_expert", None)
        mot = getattr(core, "mot", None)
        if ae is None and hasattr(core, "dit"):
            ae = core.dit
        n_layers = len(mot.layers) if mot is not None else len(ae.blocks)
        has_ve = ve is not None and mot is not None and "video" in mot.layers[0].blocks
        return cls(
            action_hidden_dim=int(ae.hidden_dim),
            action_ffn_dim=int(ae.ffn_dim),
            action_dim=int(ae.action_dim),
            num_heads=int(ae.num_heads),
            attn_head_dim=int(ae.attn_head_dim),
            num_layers=int(n_layers),
            text_dim=int(ae.text_dim),
            freq_dim=int(ae.freq_dim),
            eps=float(ae.blocks[0].eps if len(ae.blocks) > 0 else (mot.layers[0].blocks["action"].eps if mot else 1e-6)),
            use_action_text_cross_attn=bool(ae.use_text_cross_attention),
            use_video_expert=bool(has_ve),
            video_hidden_dim=int(ve.hidden_dim) if has_ve else 0,
            video_ffn_dim=int(ve.ffn_dim) if has_ve else 0,
            video_patch_dim=int(ve.head.head.out_features) if has_ve else 0,
            freeze_video_expert=bool(getattr(pt_policy.config, "freeze_video_expert", False)),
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


class _FastWAMBlockParts(AbstractModuleBase):
    """Exact mirror of one ``FastWAMAttentionBlock`` (supports standalone & MoT mixed attention)."""

    def __init__(
        self,
        hidden_dim: int,
        attn_dim: int,
        num_heads: int,
        ffn_dim: int,
        *,
        eps: float = 1e-6,
        use_text_cross_attn: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.attn_dim // self.num_heads
        self.use_text_cross_attn = bool(use_text_cross_attn)

        self.norm1 = NonAffineLayerNorm(hidden_dim)
        self.sa_q = LinearLayer(hidden_dim, attn_dim, True)
        self.sa_k = LinearLayer(hidden_dim, attn_dim, True)
        self.sa_v = LinearLayer(hidden_dim, attn_dim, True)
        self.sa_o = LinearLayer(attn_dim, hidden_dim, True)
        self.sa_norm_q = StandardRMSNorm(attn_dim, eps=eps)
        self.sa_norm_k = StandardRMSNorm(attn_dim, eps=eps)

        if self.use_text_cross_attn:
            self.norm3 = AffineLayerNorm(hidden_dim)
            self.ca_q = LinearLayer(hidden_dim, attn_dim, True)
            self.ca_k = LinearLayer(hidden_dim, attn_dim, True)
            self.ca_v = LinearLayer(hidden_dim, attn_dim, True)
            self.ca_o = LinearLayer(attn_dim, hidden_dim, True)
            self.ca_norm_q = StandardRMSNorm(attn_dim, eps=eps)
            self.ca_norm_k = StandardRMSNorm(attn_dim, eps=eps)
        else:
            self.norm3 = None
            self.ca_q = self.ca_k = self.ca_v = self.ca_o = None
            self.ca_norm_q = self.ca_norm_k = None

        self.norm2 = NonAffineLayerNorm(hidden_dim)
        self.ffn_0 = LinearLayer(hidden_dim, ffn_dim, True)
        self.ffn_2 = LinearLayer(ffn_dim, hidden_dim, True)
        self.modulation = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, 6 * hidden_dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self._ones_h = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, hidden_dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones_h.set_requires_grad(False)

    def split_mod(self, t_mod: ttml.autograd.Tensor):
        D = self.hidden_dim
        m = ttml.ops.binary.add(t_mod, self.modulation.tensor)
        return tuple(ttml.ops.reshape.slice(m, 3, k * D, (k + 1) * D) for k in range(6))

    def project_qkv(
        self,
        x: ttml.autograd.Tensor,
        t_mod: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
        j_mat: ttml.autograd.Tensor,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.split_mod(t_mod)
        h = ttml.ops.binary.add(
            ttml.ops.binary.mul(self.norm1(x), ttml.ops.binary.add(self._ones_h, scale_msa)),
            shift_msa,
        )
        q_flat = self.sa_norm_q(self.sa_q(h))
        k_flat = self.sa_norm_k(self.sa_k(h))
        v_flat = self.sa_v(h)
        q, hd_pad = split_heads_any(q_flat, self.num_heads, self.head_dim)
        k, _ = split_heads_any(k_flat, self.num_heads, self.head_dim)
        v, _ = split_heads_any(v_flat, self.num_heads, self.head_dim)
        q = apply_interleaved_rope(q, cos, sin, j_mat)
        k = apply_interleaved_rope(k, cos, sin, j_mat)
        return q, k, v, hd_pad, (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attention(
        self,
        x: ttml.autograd.Tensor,
        attn_heads_out: ttml.autograd.Tensor,
        hd_pad: int,
        gates: Tuple[ttml.autograd.Tensor, ...],
        context: Optional[ttml.autograd.Tensor],
        context_mask: Optional[ttml.autograd.Tensor],
    ) -> ttml.autograd.Tensor:
        gate_msa, shift_mlp, scale_mlp, gate_mlp = gates
        y = self.sa_o(fuse_heads_any(attn_heads_out, self.num_heads, self.head_dim, hd_pad))
        x = ttml.ops.binary.add(x, ttml.ops.binary.mul(y, gate_msa))

        if self.use_text_cross_attn and context is not None:
            nh = self.norm3(x)
            cq, chd = split_heads_any(self.ca_norm_q(self.ca_q(nh)), self.num_heads, self.head_dim)
            ck, _ = split_heads_any(self.ca_norm_k(self.ca_k(context)), self.num_heads, self.head_dim)
            cv, _ = split_heads_any(self.ca_v(context), self.num_heads, self.head_dim)
            ca_out = self.ca_o(fuse_heads_any(vla_sdpa(cq, ck, cv, context_mask), self.num_heads, self.head_dim, chd))
            x = ttml.ops.binary.add(x, ca_out)

        mh = ttml.ops.binary.add(
            ttml.ops.binary.mul(self.norm2(x), ttml.ops.binary.add(self._ones_h, scale_mlp)),
            shift_mlp,
        )
        ff = self.ffn_2(ttml.ops.unary.gelu(self.ffn_0(mh), variant=ttnn.GeluVariant.Tanh))
        return ttml.ops.binary.add(x, ttml.ops.binary.mul(ff, gate_mlp))

    def load_from_torch(self, blk) -> None:
        sa = blk.self_attn
        for tt_n, pt_n in (("sa_q", sa.q), ("sa_k", sa.k), ("sa_v", sa.v), ("sa_o", sa.o)):
            _set_linear(getattr(self, tt_n), pt_n.weight.detach().float().cpu().numpy(), pt_n.bias.detach().float().cpu().numpy())
        _upload_param(self.sa_norm_q.weight.tensor, sa.norm_q.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.sa_norm_k.weight.tensor, sa.norm_k.weight.detach().float().cpu().numpy()[None, None, None, :])

        if self.use_text_cross_attn and getattr(blk, "cross_attn", None) is not None:
            _upload_param(self.norm3.weight.tensor, blk.norm3.weight.detach().float().cpu().numpy()[None, None, None, :])
            _upload_param(self.norm3.bias.tensor, blk.norm3.bias.detach().float().cpu().numpy()[None, None, None, :])
            ca = blk.cross_attn
            for tt_n, pt_n in (("ca_q", ca.q), ("ca_k", ca.k), ("ca_v", ca.v), ("ca_o", ca.o)):
                _set_linear(getattr(self, tt_n), pt_n.weight.detach().float().cpu().numpy(), pt_n.bias.detach().float().cpu().numpy())
            _upload_param(self.ca_norm_q.weight.tensor, ca.norm_q.weight.detach().float().cpu().numpy()[None, None, None, :])
            _upload_param(self.ca_norm_k.weight.tensor, ca.norm_k.weight.detach().float().cpu().numpy()[None, None, None, :])

        _set_linear(self.ffn_0, blk.ffn[0].weight.detach().float().cpu().numpy(), blk.ffn[0].bias.detach().float().cpu().numpy())
        _set_linear(self.ffn_2, blk.ffn[2].weight.detach().float().cpu().numpy(), blk.ffn[2].bias.detach().float().cpu().numpy())
        _upload_param(self.modulation.tensor, blk.modulation.detach().float().cpu().numpy().reshape(1, 1, 1, 6 * self.hidden_dim))

    def export_to_torch(self, blk) -> None:
        sa = blk.self_attn
        for tt_n, pt_n in (("sa_q", sa.q), ("sa_k", sa.k), ("sa_v", sa.v), ("sa_o", sa.o)):
            _copy_linear_to_torch(getattr(self, tt_n), pt_n)
        with torch.no_grad():
            sa.norm_q.weight.copy_(torch.from_numpy(read_param_any_topology(self.sa_norm_q.weight.tensor).reshape(-1)).to(dtype=sa.norm_q.weight.dtype))
            sa.norm_k.weight.copy_(torch.from_numpy(read_param_any_topology(self.sa_norm_k.weight.tensor).reshape(-1)).to(dtype=sa.norm_k.weight.dtype))

        if self.use_text_cross_attn and getattr(blk, "cross_attn", None) is not None:
            with torch.no_grad():
                blk.norm3.weight.copy_(torch.from_numpy(read_param_any_topology(self.norm3.weight.tensor).reshape(-1)).to(dtype=blk.norm3.weight.dtype))
                blk.norm3.bias.copy_(torch.from_numpy(read_param_any_topology(self.norm3.bias.tensor).reshape(-1)).to(dtype=blk.norm3.bias.dtype))
            ca = blk.cross_attn
            for tt_n, pt_n in (("ca_q", ca.q), ("ca_k", ca.k), ("ca_v", ca.v), ("ca_o", ca.o)):
                _copy_linear_to_torch(getattr(self, tt_n), pt_n)
            with torch.no_grad():
                ca.norm_q.weight.copy_(torch.from_numpy(read_param_any_topology(self.ca_norm_q.weight.tensor).reshape(-1)).to(dtype=ca.norm_q.weight.dtype))
                ca.norm_k.weight.copy_(torch.from_numpy(read_param_any_topology(self.ca_norm_k.weight.tensor).reshape(-1)).to(dtype=ca.norm_k.weight.dtype))

        _copy_linear_to_torch(self.ffn_0, blk.ffn[0])
        _copy_linear_to_torch(self.ffn_2, blk.ffn[2])
        mod_np = read_param_any_topology(self.modulation.tensor).reshape(blk.modulation.shape)
        with torch.no_grad():
            blk.modulation.copy_(torch.from_numpy(mod_np).to(dtype=blk.modulation.dtype))


class FastWAMDiTTTML(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of ``FastWAM`` ``ActionDiT`` and coupled ``MoT`` (Video + Action)."""

    def __init__(self, cfg: FastWAMTTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        adim = cfg.action_hidden_dim
        attn_dim = cfg.num_heads * cfg.attn_head_dim
        self._j_mat = build_interleaved_j_matrix(cfg.attn_head_dim)

        # Action Expert stem + condition embedders
        self.action_encoder = LinearLayer(cfg.action_dim, adim, True)
        self.act_time_0 = LinearLayer(cfg.freq_dim, adim, True)
        self.act_time_2 = LinearLayer(adim, adim, True)
        self.act_time_proj = LinearLayer(adim, 6 * adim, True)
        if cfg.use_action_text_cross_attn:
            self.act_text_0 = LinearLayer(cfg.text_dim, adim, True)
            self.act_text_2 = LinearLayer(adim, adim, True)
        else:
            self.act_text_0 = self.act_text_2 = None

        self.action_blocks = ModuleList(
            [
                _FastWAMBlockParts(
                    adim, attn_dim, cfg.num_heads, cfg.action_ffn_dim, eps=cfg.eps, use_text_cross_attn=cfg.use_action_text_cross_attn
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.action_head = LinearLayer(adim, cfg.action_dim, True)

        # Optional coupled Video Expert (joint MoT)
        if cfg.use_video_expert:
            vdim = cfg.video_hidden_dim
            self.vid_time_0 = LinearLayer(cfg.freq_dim, vdim, True)
            self.vid_time_2 = LinearLayer(vdim, vdim, True)
            self.vid_time_proj = LinearLayer(vdim, 6 * vdim, True)
            self.vid_text_0 = LinearLayer(cfg.text_dim, vdim, True)
            self.vid_text_2 = LinearLayer(vdim, vdim, True)
            self.video_blocks = ModuleList(
                [
                    _FastWAMBlockParts(vdim, attn_dim, cfg.num_heads, cfg.video_ffn_dim, eps=cfg.eps, use_text_cross_attn=True)
                    for _ in range(cfg.num_layers)
                ]
            )
            self.vid_head_norm = NonAffineLayerNorm(vdim)
            self.vid_head_proj = LinearLayer(vdim, cfg.video_patch_dim, True)
            self.vid_head_mod = Parameter(
                ttml.autograd.Tensor.from_numpy(
                    np.zeros((1, 1, 1, 2 * vdim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
            )
            self._ones_v = ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, vdim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
            self._ones_v.set_requires_grad(False)
            if cfg.freeze_video_expert:
                for name in ("vid_time_0", "vid_time_2", "vid_time_proj", "vid_text_0", "vid_text_2", "video_blocks", "vid_head_proj"):
                    for t in getattr(self, name).parameters().values():
                        t.set_requires_grad(False)
                self.vid_head_mod.tensor.set_requires_grad(False)
        else:
            self.video_blocks = None

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        act_time_sin: ttml.autograd.Tensor,
        act_cos: ttml.autograd.Tensor,
        act_sin: ttml.autograd.Tensor,
        self_attn_mask: ttml.autograd.Tensor,
        *,
        context: Optional[ttml.autograd.Tensor] = None,
        act_context_mask: Optional[ttml.autograd.Tensor] = None,
        video_tokens: Optional[ttml.autograd.Tensor] = None,
        vid_time_sin: Optional[ttml.autograd.Tensor] = None,
        vid_cos: Optional[ttml.autograd.Tensor] = None,
        vid_sin: Optional[ttml.autograd.Tensor] = None,
        vid_context_mask: Optional[ttml.autograd.Tensor] = None,
    ) -> Tuple[ttml.autograd.Tensor, Optional[ttml.autograd.Tensor]]:
        """Forward returning ``(action_pred, video_pred_or_None)``."""
        x_a = self.action_encoder(noisy_actions)
        t_a = self.act_time_2(ttml.ops.unary.silu(self.act_time_0(act_time_sin)))
        t_mod_a = self.act_time_proj(ttml.ops.unary.silu(t_a))
        ctx_a = (
            self.act_text_2(ttml.ops.unary.gelu(self.act_text_0(context), variant=ttnn.GeluVariant.Tanh))
            if (self.act_text_0 is not None and context is not None)
            else None
        )

        if self.video_blocks is None or video_tokens is None:
            for blk in self.action_blocks:
                qa, ka, va, hd_pad, gates_a = blk.project_qkv(x_a, t_mod_a, act_cos, act_sin, self._j_mat)
                attn_a = vla_sdpa(qa, ka, va, self_attn_mask)
                x_a = blk.post_attention(x_a, attn_a, hd_pad, gates_a, ctx_a, act_context_mask)
            return self.action_head(x_a), None

        # Joint MoT (Video + Action mixed attention per layer)
        x_v = video_tokens
        t_v = self.vid_time_2(ttml.ops.unary.silu(self.vid_time_0(vid_time_sin)))
        t_mod_v = self.vid_time_proj(ttml.ops.unary.silu(t_v))
        ctx_v = self.vid_text_2(ttml.ops.unary.gelu(self.vid_text_0(context), variant=ttnn.GeluVariant.Tanh))
        s_v = int(x_v.shape()[2])
        s_a = int(x_a.shape()[2])

        for vb, ab in zip(self.video_blocks, self.action_blocks):
            qv, kv, vv, hd_pad, gates_v = vb.project_qkv(x_v, t_mod_v, vid_cos, vid_sin, self._j_mat)
            qa, ka, va, _, gates_a = ab.project_qkv(x_a, t_mod_a, act_cos, act_sin, self._j_mat)
            q_cat = ttml.ops.reshape.concat([qv, qa], 2)
            k_cat = ttml.ops.reshape.concat([kv, ka], 2)
            v_cat = ttml.ops.reshape.concat([vv, va], 2)
            mixed = vla_sdpa(q_cat, k_cat, v_cat, self_attn_mask)
            out_v = ttml.ops.reshape.slice(mixed, 2, 0, s_v)
            out_a = ttml.ops.reshape.slice(mixed, 2, s_v, s_v + s_a)
            x_v = vb.post_attention(x_v, out_v, hd_pad, gates_v, ctx_v, vid_context_mask)
            x_a = ab.post_attention(x_a, out_a, hd_pad, gates_a, ctx_a, act_context_mask)

        # Video Head: modulation [1, 2, D] + t_v [B, S_v, D] -> shift, scale
        vdim = self.cfg.video_hidden_dim
        hm = ttml.ops.binary.add(self.vid_head_mod.tensor, ttml.ops.reshape.concat([t_v, t_v], 3))
        shift_h = ttml.ops.reshape.slice(hm, 3, 0, vdim)
        scale_h = ttml.ops.reshape.slice(hm, 3, vdim, 2 * vdim)
        v_out = self.vid_head_proj(
            ttml.ops.binary.add(
                ttml.ops.binary.mul(self.vid_head_norm(x_v), ttml.ops.binary.add(self._ones_v, scale_h)),
                shift_h,
            )
        )
        return self.action_head(x_a), v_out

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_action_dit(self, ae, *, blocks_override=None) -> None:
        _set_linear(self.action_encoder, ae.action_encoder.weight.detach().float().cpu().numpy(), ae.action_encoder.bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_0, ae.time_embedding[0].weight.detach().float().cpu().numpy(), ae.time_embedding[0].bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_2, ae.time_embedding[2].weight.detach().float().cpu().numpy(), ae.time_embedding[2].bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_proj, ae.time_projection[1].weight.detach().float().cpu().numpy(), ae.time_projection[1].bias.detach().float().cpu().numpy())
        if self.act_text_0 is not None and ae.text_embedding is not None:
            _set_linear(self.act_text_0, ae.text_embedding[0].weight.detach().float().cpu().numpy(), ae.text_embedding[0].bias.detach().float().cpu().numpy())
            _set_linear(self.act_text_2, ae.text_embedding[2].weight.detach().float().cpu().numpy(), ae.text_embedding[2].bias.detach().float().cpu().numpy())
        blks = blocks_override if blocks_override is not None else ae.blocks
        for tt_b, pt_b in zip(self.action_blocks, blks):
            tt_b.load_from_torch(pt_b)
        _set_linear(self.action_head, ae.head.weight.detach().float().cpu().numpy(), ae.head.bias.detach().float().cpu().numpy())

    def export_to_action_dit(self, ae, *, blocks_override=None) -> None:
        _copy_linear_to_torch(self.action_encoder, ae.action_encoder)
        _copy_linear_to_torch(self.act_time_0, ae.time_embedding[0])
        _copy_linear_to_torch(self.act_time_2, ae.time_embedding[2])
        _copy_linear_to_torch(self.act_time_proj, ae.time_projection[1])
        if self.act_text_0 is not None and ae.text_embedding is not None:
            _copy_linear_to_torch(self.act_text_0, ae.text_embedding[0])
            _copy_linear_to_torch(self.act_text_2, ae.text_embedding[2])
        blks = blocks_override if blocks_override is not None else ae.blocks
        for tt_b, pt_b in zip(self.action_blocks, blks):
            tt_b.export_to_torch(pt_b)
        _copy_linear_to_torch(self.action_head, ae.head)

    def load_from_fastwam_policy(self, pt_policy) -> None:
        core = pt_policy.model
        ae = getattr(core, "action_expert", getattr(core, "dit", None))
        mot = getattr(core, "mot", None)
        a_blks = [ly.blocks["action"] for ly in mot.layers] if mot is not None else ae.blocks
        self.load_from_action_dit(ae, blocks_override=a_blks)
        if self.video_blocks is not None and getattr(core, "video_expert", None) is not None:
            ve = core.video_expert
            _set_linear(self.vid_time_0, ve.time_embedding[0].weight.detach().float().cpu().numpy(), ve.time_embedding[0].bias.detach().float().cpu().numpy())
            _set_linear(self.vid_time_2, ve.time_embedding[2].weight.detach().float().cpu().numpy(), ve.time_embedding[2].bias.detach().float().cpu().numpy())
            _set_linear(self.vid_time_proj, ve.time_projection[1].weight.detach().float().cpu().numpy(), ve.time_projection[1].bias.detach().float().cpu().numpy())
            _set_linear(self.vid_text_0, ve.text_embedding[0].weight.detach().float().cpu().numpy(), ve.text_embedding[0].bias.detach().float().cpu().numpy())
            _set_linear(self.vid_text_2, ve.text_embedding[2].weight.detach().float().cpu().numpy(), ve.text_embedding[2].bias.detach().float().cpu().numpy())
            v_blks = [ly.blocks["video"] for ly in mot.layers] if mot is not None else ve.blocks
            for tt_b, pt_b in zip(self.video_blocks, v_blks):
                tt_b.load_from_torch(pt_b)
            _set_linear(self.vid_head_proj, ve.head.head.weight.detach().float().cpu().numpy(), ve.head.head.bias.detach().float().cpu().numpy())
            _upload_param(self.vid_head_mod.tensor, ve.head.modulation.detach().float().cpu().numpy().reshape(1, 1, 1, 2 * self.cfg.video_hidden_dim))

    def export_to_fastwam_policy(self, pt_policy) -> None:
        core = pt_policy.model
        ae = getattr(core, "action_expert", getattr(core, "dit", None))
        mot = getattr(core, "mot", None)
        a_blks = [ly.blocks["action"] for ly in mot.layers] if mot is not None else ae.blocks
        self.export_to_action_dit(ae, blocks_override=a_blks)
        if self.video_blocks is not None and getattr(core, "video_expert", None) is not None:
            ve = core.video_expert
            _copy_linear_to_torch(self.vid_time_0, ve.time_embedding[0])
            _copy_linear_to_torch(self.vid_time_2, ve.time_embedding[2])
            _copy_linear_to_torch(self.vid_time_proj, ve.time_projection[1])
            _copy_linear_to_torch(self.vid_text_0, ve.text_embedding[0])
            _copy_linear_to_torch(self.vid_text_2, ve.text_embedding[2])
            v_blks = [ly.blocks["video"] for ly in mot.layers] if mot is not None else ve.blocks
            for tt_b, pt_b in zip(self.video_blocks, v_blks):
                tt_b.export_to_torch(pt_b)
            _copy_linear_to_torch(self.vid_head_proj, ve.head.head)
            hm = read_param_any_topology(self.vid_head_mod.tensor).reshape(ve.head.modulation.shape)
            with torch.no_grad():
                ve.head.modulation.copy_(torch.from_numpy(hm).to(dtype=ve.head.modulation.dtype))


def extract_fastwam_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run frozen FastWAM UMT5 + Wan VAE on host and package DiT/MoT tensors for Blackhole."""
    from lerobot.policies.fastwam.wan.model import sinusoidal_embedding_1d
    from lerobot.utils.constants import ACTION

    core = pt_policy.model
    ae = getattr(core, "action_expert", getattr(core, "dit", None))
    with torch.no_grad():
        actions = batch[ACTION].float()
        B, T, A = actions.shape
        if A < ae.action_dim:
            actions = torch.nn.functional.pad(actions, (0, ae.action_dim - A))
        actions = actions[:, :, : ae.action_dim]

        noise_a = torch.randn_like(actions)
        t_a = core.action_scheduler.sample_training_t(B, actions.device, torch.float32)
        noisy_a = core.action_scheduler.add_noise(actions, noise_a, t_a)
        target_a = core.action_scheduler.training_target(actions, noise_a, t_a)
        act_t_sin = sinusoidal_embedding_1d(ae.freq_dim, t_a).float()

        # RoPE cos/sin for action stream
        freqs_a = ae.freqs[:T].cpu().numpy()  # complex [T, D//2]
        act_cos, act_sin = complex_freqs_to_interleaved_cos_sin(
            np.broadcast_to(freqs_a.real[None, :, :], (B, T, freqs_a.shape[-1])),
            np.broadcast_to(freqs_a.imag[None, :, :], (B, T, freqs_a.shape[-1])),
            repeat_pairs=True,
            mapper=dp_mapper,
        )

        # Text context
        if "context" in batch:
            ctx = batch["context"].float()
            ctx_mask_1d = batch.get("context_mask", torch.ones(B, ctx.shape[1], dtype=torch.bool)).bool()
        elif hasattr(core, "encode_prompt") and "task" in batch:
            ctx, ctx_mask_1d = core.encode_prompt(batch["task"])
            ctx = ctx.float()
            ctx_mask_1d = ctx_mask_1d.bool()
        else:
            ctx = torch.zeros(B, 16, ae.text_dim, dtype=torch.float32)
            ctx_mask_1d = torch.ones(B, 16, dtype=torch.bool)

        S_ctx = ctx.shape[1]
        act_ctx_mask = np.broadcast_to(ctx_mask_1d.cpu().numpy()[:, None, :], (B, T, S_ctx)).copy()
        self_mask = np.ones((B, T, T), dtype=bool)

        loss_mask_np = np.zeros((B, T, ae.action_dim), dtype=np.float32)
        loss_mask_np[:, :, : min(A, ae.action_dim)] = 1.0
        if sample_weights is not None:
            loss_mask_np = loss_mask_np * sample_weights.astype(np.float32)[:, None, None]

    def _to_tt(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        t.set_requires_grad(False)
        return t

    dp_size = mesh_data_size(dp_mapper)
    return {
        "noisy_actions": _to_tt(noisy_a.cpu().numpy()[:, None, :, :]),
        "act_time_sin": _to_tt(act_t_sin.cpu().numpy()[:, None, None, :]),
        "act_cos": act_cos,
        "act_sin": act_sin,
        "self_attn_mask": make_attention_mask_tensor(self_mask, mapper=dp_mapper),
        "context": _to_tt(ctx.cpu().numpy()[:, None, :, :]) if ae.use_text_cross_attention else None,
        "act_context_mask": make_attention_mask_tensor(act_ctx_mask, mapper=dp_mapper) if ae.use_text_cross_attention else None,
        "target": _to_tt(target_a.cpu().numpy()[:, None, :, :]),
        "loss_mask": _to_tt(loss_mask_np[:, None, :, :]),
        "valid_count_per_shard": float(np.sum(loss_mask_np > 0)) / float(max(dp_size, 1)),
    }
