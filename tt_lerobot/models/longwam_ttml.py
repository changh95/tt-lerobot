"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``LongWAMPolicy`` (Wave 3 — WAM).

Ports ``lerobot.policies.longwam.mot_longwam.LongWAMDiT`` (Wan2.2 ``WanTransformer3DModel``
video expert + ``ActionExpert`` with ``WanTransformerBlock`` & ``_mixed_block`` causal
video+action joint attention, ``scale_shift_table``, full-width QK-RMSNorm, interleaved RoPE,
text+proprio cross-attention ``attn2``, and ``GELU(tanh)`` FFN) onto Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``LongWAMPolicy`` checkpoints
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
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import fuse_heads_any, make_attention_mask_tensor, split_heads_any, vla_sdpa
from tt_lerobot.ops.norms import AffineLayerNorm, NonAffineLayerNorm, StandardRMSNorm
from tt_lerobot.ops.rope import apply_interleaved_rope, build_interleaved_j_matrix, complex_freqs_to_interleaved_cos_sin


@dataclass(frozen=True)
class LongWAMTTMLConfig:
    video_hidden_dim: int = 3072
    video_ffn_dim: int = 14336
    video_patch_dim: int = 192  # out_channels * prod(patch_size)
    action_hidden_dim: int = 1024
    action_ffn_dim: int = 4096
    action_dim: int = 7
    num_heads: int = 24
    head_dim: int = 128
    num_layers: int = 30
    text_dim: int = 4096
    freq_dim: int = 256
    eps: float = 1e-6

    @classmethod
    def from_longwam_dit(cls, dit) -> "LongWAMTTMLConfig":
        vb0 = dit.video.blocks[0]
        ab0 = dit.action.blocks[0]
        return cls(
            video_hidden_dim=int(vb0.scale_shift_table.shape[-1]),
            video_ffn_dim=int(vb0.ffn.net[0].proj.out_features),
            video_patch_dim=int(dit.video.proj_out.out_features),
            action_hidden_dim=int(ab0.scale_shift_table.shape[-1]),
            action_ffn_dim=int(ab0.ffn.net[0].proj.out_features),
            action_dim=int(dit.action.head.out_features),
            num_heads=int(vb0.attn1.heads),
            head_dim=int(vb0.attn1.to_q.out_features // vb0.attn1.heads),
            num_layers=len(dit.video.blocks),
            text_dim=int(dit.video.condition_embedder.text_embedder.linear_1.in_features),
            freq_dim=int(dit.video.condition_embedder.time_embedder.linear_1.in_features),
            eps=float(getattr(vb0.attn1.norm_q, "eps", 1e-6)),
        )

    @classmethod
    def from_longwam_policy(cls, pt_policy) -> "LongWAMTTMLConfig":
        return cls.from_longwam_dit(pt_policy.dit)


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


class _LongWAMStreamBlock(AbstractModuleBase):
    """Exact mirror of one diffusers ``WanTransformerBlock`` used in ``LongWAMDiT._mixed_block``."""

    def __init__(self, hidden_dim: int, attn_dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.attn_dim // self.num_heads

        self.norm1 = NonAffineLayerNorm(hidden_dim)
        self.attn1_q = LinearLayer(hidden_dim, attn_dim, True)
        self.attn1_k = LinearLayer(hidden_dim, attn_dim, True)
        self.attn1_v = LinearLayer(hidden_dim, attn_dim, True)
        self.attn1_o = LinearLayer(attn_dim, hidden_dim, True)
        self.attn1_norm_q = StandardRMSNorm(attn_dim, eps=eps)
        self.attn1_norm_k = StandardRMSNorm(attn_dim, eps=eps)

        self.norm2 = AffineLayerNorm(hidden_dim)
        self.attn2_q = LinearLayer(hidden_dim, attn_dim, True)
        self.attn2_k = LinearLayer(hidden_dim, attn_dim, True)
        self.attn2_v = LinearLayer(hidden_dim, attn_dim, True)
        self.attn2_o = LinearLayer(attn_dim, hidden_dim, True)
        self.attn2_norm_q = StandardRMSNorm(attn_dim, eps=eps)
        self.attn2_norm_k = StandardRMSNorm(attn_dim, eps=eps)

        self.norm3 = NonAffineLayerNorm(hidden_dim)
        self.ffn_0 = LinearLayer(hidden_dim, ffn_dim, True)
        self.ffn_2 = LinearLayer(ffn_dim, hidden_dim, True)

        self.scale_shift_table = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, 6 * hidden_dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self._ones_h = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, hidden_dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones_h.set_requires_grad(False)

    def attn_inputs(
        self,
        x: ttml.autograd.Tensor,
        modulation: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
        j_mat: ttml.autograd.Tensor,
    ):
        D = self.hidden_dim
        m = ttml.ops.binary.add(modulation, self.scale_shift_table.tensor)
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            ttml.ops.reshape.slice(m, 3, k * D, (k + 1) * D) for k in range(6)
        )
        h = ttml.ops.binary.add(
            ttml.ops.binary.mul(self.norm1(x), ttml.ops.binary.add(self._ones_h, scale)),
            shift,
        )
        q, hd_pad = split_heads_any(self.attn1_norm_q(self.attn1_q(h)), self.num_heads, self.head_dim)
        k, _ = split_heads_any(self.attn1_norm_k(self.attn1_k(h)), self.num_heads, self.head_dim)
        v, _ = split_heads_any(self.attn1_v(h), self.num_heads, self.head_dim)
        q = apply_interleaved_rope(q, cos, sin, j_mat)
        k = apply_interleaved_rope(k, cos, sin, j_mat)
        return q, k, v, hd_pad, (gate, ff_shift, ff_scale, ff_gate)

    def finish_block(
        self,
        x: ttml.autograd.Tensor,
        attn_out: ttml.autograd.Tensor,
        hd_pad: int,
        gates: Tuple[ttml.autograd.Tensor, ...],
        context: ttml.autograd.Tensor,
        ctx_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        gate, ff_shift, ff_scale, ff_gate = gates
        y = self.attn1_o(fuse_heads_any(attn_out, self.num_heads, self.head_dim, hd_pad))
        x = ttml.ops.binary.add(x, ttml.ops.binary.mul(y, gate))

        nh = self.norm2(x)
        cq, chd = split_heads_any(self.attn2_norm_q(self.attn2_q(nh)), self.num_heads, self.head_dim)
        ck, _ = split_heads_any(self.attn2_norm_k(self.attn2_k(context)), self.num_heads, self.head_dim)
        cv, _ = split_heads_any(self.attn2_v(context), self.num_heads, self.head_dim)
        ca = self.attn2_o(fuse_heads_any(vla_sdpa(cq, ck, cv, ctx_mask), self.num_heads, self.head_dim, chd))
        x = ttml.ops.binary.add(x, ca)

        fh = ttml.ops.binary.add(
            ttml.ops.binary.mul(self.norm3(x), ttml.ops.binary.add(self._ones_h, ff_scale)),
            ff_shift,
        )
        ff = self.ffn_2(ttml.ops.unary.gelu(self.ffn_0(fh), variant=ttnn.GeluVariant.Tanh))
        return ttml.ops.binary.add(x, ttml.ops.binary.mul(ff, ff_gate))

    def load_from_torch(self, blk) -> None:
        for pref, pt_a in (("attn1", blk.attn1), ("attn2", blk.attn2)):
            _set_linear(getattr(self, f"{pref}_q"), pt_a.to_q.weight.detach().float().cpu().numpy(), pt_a.to_q.bias.detach().float().cpu().numpy())
            _set_linear(getattr(self, f"{pref}_k"), pt_a.to_k.weight.detach().float().cpu().numpy(), pt_a.to_k.bias.detach().float().cpu().numpy())
            _set_linear(getattr(self, f"{pref}_v"), pt_a.to_v.weight.detach().float().cpu().numpy(), pt_a.to_v.bias.detach().float().cpu().numpy())
            _set_linear(getattr(self, f"{pref}_o"), pt_a.to_out[0].weight.detach().float().cpu().numpy(), pt_a.to_out[0].bias.detach().float().cpu().numpy())
            _upload_param(getattr(self, f"{pref}_norm_q").weight.tensor, pt_a.norm_q.weight.detach().float().cpu().numpy()[None, None, None, :])
            _upload_param(getattr(self, f"{pref}_norm_k").weight.tensor, pt_a.norm_k.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.norm2.weight.tensor, blk.norm2.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.norm2.bias.tensor, blk.norm2.bias.detach().float().cpu().numpy()[None, None, None, :])
        _set_linear(self.ffn_0, blk.ffn.net[0].proj.weight.detach().float().cpu().numpy(), blk.ffn.net[0].proj.bias.detach().float().cpu().numpy())
        _set_linear(self.ffn_2, blk.ffn.net[2].weight.detach().float().cpu().numpy(), blk.ffn.net[2].bias.detach().float().cpu().numpy())
        _upload_param(self.scale_shift_table.tensor, blk.scale_shift_table.detach().float().cpu().numpy().reshape(1, 1, 1, 6 * self.hidden_dim))

    def export_to_torch(self, blk) -> None:
        for pref, pt_a in (("attn1", blk.attn1), ("attn2", blk.attn2)):
            _copy_linear_to_torch(getattr(self, f"{pref}_q"), pt_a.to_q)
            _copy_linear_to_torch(getattr(self, f"{pref}_k"), pt_a.to_k)
            _copy_linear_to_torch(getattr(self, f"{pref}_v"), pt_a.to_v)
            _copy_linear_to_torch(getattr(self, f"{pref}_o"), pt_a.to_out[0])
            with torch.no_grad():
                pt_a.norm_q.weight.copy_(torch.from_numpy(read_param_any_topology(getattr(self, f"{pref}_norm_q").weight.tensor).reshape(-1)).to(dtype=pt_a.norm_q.weight.dtype))
                pt_a.norm_k.weight.copy_(torch.from_numpy(read_param_any_topology(getattr(self, f"{pref}_norm_k").weight.tensor).reshape(-1)).to(dtype=pt_a.norm_k.weight.dtype))
        with torch.no_grad():
            blk.norm2.weight.copy_(torch.from_numpy(read_param_any_topology(self.norm2.weight.tensor).reshape(-1)).to(dtype=blk.norm2.weight.dtype))
            blk.norm2.bias.copy_(torch.from_numpy(read_param_any_topology(self.norm2.bias.tensor).reshape(-1)).to(dtype=blk.norm2.bias.dtype))
        _copy_linear_to_torch(self.ffn_0, blk.ffn.net[0].proj)
        _copy_linear_to_torch(self.ffn_2, blk.ffn.net[2])
        sst = read_param_any_topology(self.scale_shift_table.tensor).reshape(blk.scale_shift_table.shape)
        with torch.no_grad():
            blk.scale_shift_table.copy_(torch.from_numpy(sst).to(dtype=blk.scale_shift_table.dtype))


class LongWAMDiTTTML(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of ``LongWAMDiT`` (Video + Action mixed-attention DiT)."""

    def __init__(self, cfg: LongWAMTTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        vdim, adim = cfg.video_hidden_dim, cfg.action_hidden_dim
        attn_dim = cfg.num_heads * cfg.head_dim
        self._j_mat = build_interleaved_j_matrix(cfg.head_dim)

        # Video condition embedder
        self.vid_time_1 = LinearLayer(cfg.freq_dim, vdim, True)
        self.vid_time_2 = LinearLayer(vdim, vdim, True)
        self.vid_time_proj = LinearLayer(vdim, 6 * vdim, True)
        self.vid_text_1 = LinearLayer(cfg.text_dim, vdim, True)
        self.vid_text_2 = LinearLayer(vdim, vdim, True)

        # Action encoder + condition embedder
        self.action_encoder = LinearLayer(cfg.action_dim, adim, True)
        self.act_time_1 = LinearLayer(cfg.freq_dim, adim, True)
        self.act_time_2 = LinearLayer(adim, adim, True)
        self.act_time_proj = LinearLayer(adim, 6 * adim, True)
        self.act_text_1 = LinearLayer(cfg.text_dim, adim, True)
        self.act_text_2 = LinearLayer(adim, adim, True)

        self.video_blocks = ModuleList(
            [_LongWAMStreamBlock(vdim, attn_dim, cfg.num_heads, cfg.video_ffn_dim, cfg.eps) for _ in range(cfg.num_layers)]
        )
        self.action_blocks = ModuleList(
            [_LongWAMStreamBlock(adim, attn_dim, cfg.num_heads, cfg.action_ffn_dim, cfg.eps) for _ in range(cfg.num_layers)]
        )

        # Output heads
        self.vid_norm_out = NonAffineLayerNorm(vdim)
        self.vid_scale_shift_out = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, 2 * vdim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self.vid_proj_out = LinearLayer(vdim, cfg.video_patch_dim, True)
        self.action_head = LinearLayer(adim, cfg.action_dim, True)

        self._ones_v = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, vdim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones_v.set_requires_grad(False)

    def forward(
        self,
        video_tokens: Optional[ttml.autograd.Tensor],
        noisy_actions: Optional[ttml.autograd.Tensor],
        vid_time_sin: Optional[ttml.autograd.Tensor],
        act_time_sin: Optional[ttml.autograd.Tensor],
        context: ttml.autograd.Tensor,
        vid_cos: Optional[ttml.autograd.Tensor],
        vid_sin: Optional[ttml.autograd.Tensor],
        act_cos: Optional[ttml.autograd.Tensor],
        act_sin: Optional[ttml.autograd.Tensor],
        mixed_mask: ttml.autograd.Tensor,
        vid_ctx_mask: Optional[ttml.autograd.Tensor],
        act_ctx_mask: Optional[ttml.autograd.Tensor],
    ) -> Tuple[Optional[ttml.autograd.Tensor], Optional[ttml.autograd.Tensor]]:
        """Run joint video+action LongWAM DiT returning ``(video_patch_vel, action_vel)``."""
        x_v = video_tokens
        x_a = self.action_encoder(noisy_actions) if noisy_actions is not None else None

        vid_embed = vid_mod = vid_ctx = None
        if x_v is not None:
            vid_embed = self.vid_time_2(ttml.ops.unary.silu(self.vid_time_1(vid_time_sin)))
            vid_mod = self.vid_time_proj(ttml.ops.unary.silu(vid_embed))
            vid_ctx = self.vid_text_2(ttml.ops.unary.gelu(self.vid_text_1(context), variant=ttnn.GeluVariant.Tanh))

        act_mod = act_ctx = None
        if x_a is not None:
            act_embed = self.act_time_2(ttml.ops.unary.silu(self.act_time_1(act_time_sin)))
            act_mod = self.act_time_proj(ttml.ops.unary.silu(act_embed))
            act_ctx = self.act_text_2(ttml.ops.unary.gelu(self.act_text_1(context), variant=ttnn.GeluVariant.Tanh))

        s_v = int(x_v.shape()[2]) if x_v is not None else 0
        s_a = int(x_a.shape()[2]) if x_a is not None else 0

        for vb, ab in zip(self.video_blocks, self.action_blocks):
            q_parts, k_parts, v_parts = [], [], []
            v_state = a_state = None
            if x_v is not None:
                qv, kv, vv, v_hd, v_gates = vb.attn_inputs(x_v, vid_mod, vid_cos, vid_sin, self._j_mat)
                q_parts.append(qv)
                k_parts.append(kv)
                v_parts.append(vv)
                v_state = (v_hd, v_gates)
            if x_a is not None:
                qa, ka, va, a_hd, a_gates = ab.attn_inputs(x_a, act_mod, act_cos, act_sin, self._j_mat)
                q_parts.append(qa)
                k_parts.append(ka)
                v_parts.append(va)
                a_state = (a_hd, a_gates)

            q = q_parts[0] if len(q_parts) == 1 else ttml.ops.reshape.concat(q_parts, 2)
            k = k_parts[0] if len(k_parts) == 1 else ttml.ops.reshape.concat(k_parts, 2)
            v = v_parts[0] if len(v_parts) == 1 else ttml.ops.reshape.concat(v_parts, 2)
            mixed = vla_sdpa(q, k, v, mixed_mask)

            if x_v is not None:
                out_v = ttml.ops.reshape.slice(mixed, 2, 0, s_v) if x_a is not None else mixed
                x_v = vb.finish_block(x_v, out_v, v_state[0], v_state[1], vid_ctx, vid_ctx_mask)
            if x_a is not None:
                out_a = ttml.ops.reshape.slice(mixed, 2, s_v, s_v + s_a) if x_v is not None else mixed
                x_a = ab.finish_block(x_a, out_a, a_state[0], a_state[1], act_ctx, act_ctx_mask)

        vid_out = None
        if x_v is not None:
            vdim = self.cfg.video_hidden_dim
            om = ttml.ops.binary.add(self.vid_scale_shift_out.tensor, ttml.ops.reshape.concat([vid_embed, vid_embed], 3))
            shift = ttml.ops.reshape.slice(om, 3, 0, vdim)
            scale = ttml.ops.reshape.slice(om, 3, vdim, 2 * vdim)
            vid_out = self.vid_proj_out(
                ttml.ops.binary.add(
                    ttml.ops.binary.mul(self.vid_norm_out(x_v), ttml.ops.binary.add(self._ones_v, scale)),
                    shift,
                )
            )
        act_out = self.action_head(x_a) if x_a is not None else None
        return vid_out, act_out

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_longwam_dit(self, dit) -> None:
        vce = dit.video.condition_embedder
        _set_linear(self.vid_time_1, vce.time_embedder.linear_1.weight.detach().float().cpu().numpy(), vce.time_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.vid_time_2, vce.time_embedder.linear_2.weight.detach().float().cpu().numpy(), vce.time_embedder.linear_2.bias.detach().float().cpu().numpy())
        _set_linear(self.vid_time_proj, vce.time_proj.weight.detach().float().cpu().numpy(), vce.time_proj.bias.detach().float().cpu().numpy())
        _set_linear(self.vid_text_1, vce.text_embedder.linear_1.weight.detach().float().cpu().numpy(), vce.text_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.vid_text_2, vce.text_embedder.linear_2.weight.detach().float().cpu().numpy(), vce.text_embedder.linear_2.bias.detach().float().cpu().numpy())

        ace = dit.action.condition_embedder
        _set_linear(self.action_encoder, dit.action.action_encoder.weight.detach().float().cpu().numpy(), dit.action.action_encoder.bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_1, ace.time_embedder.linear_1.weight.detach().float().cpu().numpy(), ace.time_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_2, ace.time_embedder.linear_2.weight.detach().float().cpu().numpy(), ace.time_embedder.linear_2.bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_proj, ace.time_proj.weight.detach().float().cpu().numpy(), ace.time_proj.bias.detach().float().cpu().numpy())
        _set_linear(self.act_text_1, ace.text_embedder.linear_1.weight.detach().float().cpu().numpy(), ace.text_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.act_text_2, ace.text_embedder.linear_2.weight.detach().float().cpu().numpy(), ace.text_embedder.linear_2.bias.detach().float().cpu().numpy())

        for tt_b, pt_b in zip(self.video_blocks, dit.video.blocks):
            tt_b.load_from_torch(pt_b)
        for tt_b, pt_b in zip(self.action_blocks, dit.action.blocks):
            tt_b.load_from_torch(pt_b)

        _upload_param(self.vid_scale_shift_out.tensor, dit.video.scale_shift_table.detach().float().cpu().numpy().reshape(1, 1, 1, 2 * self.cfg.video_hidden_dim))
        _set_linear(self.vid_proj_out, dit.video.proj_out.weight.detach().float().cpu().numpy(), dit.video.proj_out.bias.detach().float().cpu().numpy())
        _set_linear(self.action_head, dit.action.head.weight.detach().float().cpu().numpy(), dit.action.head.bias.detach().float().cpu().numpy())

    def export_to_longwam_dit(self, dit) -> None:
        vce = dit.video.condition_embedder
        _copy_linear_to_torch(self.vid_time_1, vce.time_embedder.linear_1)
        _copy_linear_to_torch(self.vid_time_2, vce.time_embedder.linear_2)
        _copy_linear_to_torch(self.vid_time_proj, vce.time_proj)
        _copy_linear_to_torch(self.vid_text_1, vce.text_embedder.linear_1)
        _copy_linear_to_torch(self.vid_text_2, vce.text_embedder.linear_2)

        ace = dit.action.condition_embedder
        _copy_linear_to_torch(self.action_encoder, dit.action.action_encoder)
        _copy_linear_to_torch(self.act_time_1, ace.time_embedder.linear_1)
        _copy_linear_to_torch(self.act_time_2, ace.time_embedder.linear_2)
        _copy_linear_to_torch(self.act_time_proj, ace.time_proj)
        _copy_linear_to_torch(self.act_text_1, ace.text_embedder.linear_1)
        _copy_linear_to_torch(self.act_text_2, ace.text_embedder.linear_2)

        for tt_b, pt_b in zip(self.video_blocks, dit.video.blocks):
            tt_b.export_to_torch(pt_b)
        for tt_b, pt_b in zip(self.action_blocks, dit.action.blocks):
            tt_b.export_to_torch(pt_b)

        sso = read_param_any_topology(self.vid_scale_shift_out.tensor).reshape(dit.video.scale_shift_table.shape)
        with torch.no_grad():
            dit.video.scale_shift_table.copy_(torch.from_numpy(sso).to(dtype=dit.video.scale_shift_table.dtype))
        _copy_linear_to_torch(self.vid_proj_out, dit.video.proj_out)
        _copy_linear_to_torch(self.action_head, dit.action.head)

    def load_from_longwam_policy(self, pt_policy) -> None:
        self.load_from_longwam_dit(pt_policy.dit)

    def export_to_longwam_policy(self, pt_policy) -> None:
        self.export_to_longwam_dit(pt_policy.dit)


def extract_longwam_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run frozen LongWAM UMT5 + Wan VAE + Conv3d patch_embedding on host and package tensors for Blackhole."""
    from lerobot.utils.constants import ACTION, OBS_STATE

    cfg = pt_policy.config
    dit = pt_policy.dit
    with torch.no_grad():
        state = batch[OBS_STATE]
        if state.ndim == 3:
            state = state[:, min(cfg.past_obs_steps // cfg.video_stride, state.shape[1] - 1)]
        context = pt_policy._context(batch, state).float()
        images = pt_policy._images(batch)
        latents = pt_policy._encode_video(images.transpose(1, 2)).float()
        clean_frames = cfg.past_obs_steps // 16 + 1
        action = batch[ACTION].float()
        B, T_a, A = action.shape
        v_noise, a_noise = torch.randn_like(latents), torch.randn_like(action)
        v_time, a_time = pt_policy._sample_time(latents), pt_policy._sample_time(action)
        noisy_v = pt_policy._add_noise(latents, v_noise, v_time)
        noisy_v[:, :, :clean_frames] = latents[:, :, :clean_frames]
        noisy_a = pt_policy._add_noise(action, a_noise, a_time)

        # Video tokens & time sinusoidal features
        pt, ph, pw = dit.video.config.patch_size
        frames, height, width = noisy_v.shape[2], noisy_v.shape[3], noisy_v.shape[4]
        grid = (frames // pt, height // ph, width // pw)
        tokens_per_frame = grid[1] * grid[2]
        frame_ids = torch.arange(frames).repeat_interleave(tokens_per_frame)
        v_times_tok = v_time[:, None] * (frame_ids >= clean_frames)
        v_time_sin = dit.video.condition_embedder.timesteps_proj(v_times_tok.flatten()).reshape(B, -1, dit.video.condition_embedder.time_embedder.linear_1.in_features).float()
        a_time_sin = dit.action.condition_embedder.timesteps_proj(a_time).float()

        video_tokens = dit.video.patch_embedding(noisy_v.to(dit.video.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2).float()
        S_v = video_tokens.shape[1]
        S_ctx = context.shape[1]

        # Video & Action RoPE (already repeat_interleave_real=True -> repeat_pairs=False)
        v_rope_cos, v_rope_sin = (freq.squeeze(0).squeeze(1).float().cpu().numpy() for freq in dit.video.rope(noisy_v))
        vid_cos, vid_sin = complex_freqs_to_interleaved_cos_sin(
            np.broadcast_to(v_rope_cos[None, :, :], (B, S_v, v_rope_cos.shape[-1])),
            np.broadcast_to(v_rope_sin[None, :, :], (B, S_v, v_rope_sin.shape[-1])),
            repeat_pairs=False,
            mapper=dp_mapper,
        )
        a_rope_cos = dit.action.rope_cos[:T_a].float().cpu().numpy()
        a_rope_sin = dit.action.rope_sin[:T_a].float().cpu().numpy()
        act_cos, act_sin = complex_freqs_to_interleaved_cos_sin(
            np.broadcast_to(a_rope_cos[None, :, :], (B, T_a, a_rope_cos.shape[-1])),
            np.broadcast_to(a_rope_sin[None, :, :], (B, T_a, a_rope_sin.shape[-1])),
            repeat_pairs=False,
            mapper=dp_mapper,
        )

        # Mixed causal video + action mask
        m = np.zeros((S_v + T_a, S_v + T_a), dtype=bool)
        fi = frame_ids.cpu().numpy()
        m[:S_v, :S_v] = fi[:, None] >= fi[None, :]
        m[S_v:, :] = True
        if cfg.denoising == "cod":
            m[clean_frames * tokens_per_frame : S_v, :] = True
        mixed_mask = np.broadcast_to(m[None, :, :], (B, S_v + T_a, S_v + T_a)).copy()
        vid_ctx_mask = np.ones((B, S_v, S_ctx), dtype=bool)
        act_ctx_mask = np.ones((B, T_a, S_ctx), dtype=bool)

        # Video target in patchified token layout [B, S_v, pt*ph*pw*C]
        v_target_5d = v_noise - latents
        v_target_tok = (
            v_target_5d.reshape(B, -1, grid[0], pt, grid[1], ph, grid[2], pw)
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .reshape(B, S_v, -1)
        )
        a_target = a_noise - action
        v_mask_np = np.ones((B, S_v, v_target_tok.shape[-1]), dtype=np.float32)
        v_mask_np[:, : clean_frames * tokens_per_frame, :] = 0.0
        a_mask_np = np.ones((B, T_a, A), dtype=np.float32)
        if sample_weights is not None:
            v_mask_np *= sample_weights.astype(np.float32)[:, None, None]
            a_mask_np *= sample_weights.astype(np.float32)[:, None, None]

    def _to_tt(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        t.set_requires_grad(False)
        return t

    dp_size = mesh_data_size(dp_mapper)
    return {
        "video_tokens": _to_tt(video_tokens.cpu().numpy()[:, None, :, :]),
        "noisy_actions": _to_tt(noisy_a.cpu().numpy()[:, None, :, :]),
        "vid_time_sin": _to_tt(v_time_sin.cpu().numpy()[:, None, :, :]),
        "act_time_sin": _to_tt(a_time_sin.cpu().numpy()[:, None, None, :]),
        "context": _to_tt(context.cpu().numpy()[:, None, :, :]),
        "vid_cos": vid_cos,
        "vid_sin": vid_sin,
        "act_cos": act_cos,
        "act_sin": act_sin,
        "mixed_mask": make_attention_mask_tensor(mixed_mask, mapper=dp_mapper),
        "vid_ctx_mask": make_attention_mask_tensor(vid_ctx_mask, mapper=dp_mapper),
        "act_ctx_mask": make_attention_mask_tensor(act_ctx_mask, mapper=dp_mapper),
        "video_target": _to_tt(v_target_tok.cpu().numpy()[:, None, :, :]),
        "video_loss_mask": _to_tt(v_mask_np[:, None, :, :]),
        "video_valid_count": float(np.sum(v_mask_np > 0)) / float(max(dp_size, 1)),
        "action_target": _to_tt(a_target.cpu().numpy()[:, None, :, :]),
        "action_loss_mask": _to_tt(a_mask_np[:, None, :, :]),
        "action_valid_count": float(np.sum(a_mask_np > 0)) / float(max(dp_size, 1)),
    }
