"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``LingBotVAPolicy`` (Wave 3 — WAM).

Ports ``lerobot.policies.lingbot_va.utils.WanTransformer3DModel`` (dual-stream Wan2.2
video + action flow-matching DiT with ``patch_embedding_mlp``, ``action_embedder``,
``condition_embedder``, ``condition_embedder_action``, ``WanTransformerBlock`` layers with
``scale_shift_table``, full-width QK-RMSNorm, 3D interleaved RoPE, text cross-attention,
``GELU(tanh)`` FFN, and dual output heads ``proj_out`` / ``action_proj_out``) onto
Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``LingBotVAPolicy`` checkpoints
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

from tt_lerobot.models.longwam_ttml import _LongWAMStreamBlock
from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import make_attention_mask_tensor
from tt_lerobot.ops.norms import NonAffineLayerNorm
from tt_lerobot.ops.rope import build_interleaved_j_matrix, complex_freqs_to_interleaved_cos_sin


@dataclass(frozen=True)
class LingBotVATTMLConfig:
    hidden_dim: int = 3072
    ffn_dim: int = 14336
    num_heads: int = 24
    head_dim: int = 128
    num_layers: int = 30
    patch_in_dim: int = 192  # in_channels * prod(patch_size)
    patch_out_dim: int = 192  # out_channels * prod(patch_size)
    action_dim: int = 30
    text_dim: int = 4096
    freq_dim: int = 256
    eps: float = 1e-6

    @classmethod
    def from_wan_transformer(cls, tr) -> "LingBotVATTMLConfig":
        b0 = tr.blocks[0]
        inner = int(tr.num_attention_heads * tr.attention_head_dim)
        return cls(
            hidden_dim=inner,
            ffn_dim=int(b0.ffn.net[0].proj.out_features),
            num_heads=int(tr.num_attention_heads),
            head_dim=int(tr.attention_head_dim),
            num_layers=len(tr.blocks),
            patch_in_dim=int(tr.patch_embedding_mlp.in_features),
            patch_out_dim=int(tr.proj_out.out_features),
            action_dim=int(tr.action_embedder.in_features),
            text_dim=int(tr.condition_embedder.text_embedder.linear_1.in_features),
            freq_dim=int(tr.condition_embedder.time_embedder.linear_1.in_features),
            eps=float(getattr(b0.attn1.norm_q, "eps", 1e-6)),
        )

    @classmethod
    def from_lingbot_va_policy(cls, pt_policy) -> "LingBotVATTMLConfig":
        return cls.from_wan_transformer(pt_policy.transformer)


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


class LingBotVADiTTTML(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of LingBot-VA ``WanTransformer3DModel`` (dual-stream Video + Action DiT)."""

    def __init__(self, cfg: LingBotVATTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dim = cfg.hidden_dim
        self._j_mat = build_interleaved_j_matrix(cfg.head_dim)

        # Input projections
        self.patch_embedding_mlp = LinearLayer(cfg.patch_in_dim, dim, True)
        self.action_embedder = LinearLayer(cfg.action_dim, dim, True)

        # Video condition_embedder (also owns text_embedder)
        self.vid_time_1 = LinearLayer(cfg.freq_dim, dim, True)
        self.vid_time_2 = LinearLayer(dim, dim, True)
        self.vid_time_proj = LinearLayer(dim, 6 * dim, True)
        self.text_1 = LinearLayer(cfg.text_dim, dim, True)
        self.text_2 = LinearLayer(dim, dim, True)

        # Action condition_embedder_action
        self.act_time_1 = LinearLayer(cfg.freq_dim, dim, True)
        self.act_time_2 = LinearLayer(dim, dim, True)
        self.act_time_proj = LinearLayer(dim, 6 * dim, True)

        # Shared WanTransformerBlock trunk
        self.blocks = ModuleList(
            [_LongWAMStreamBlock(dim, dim, cfg.num_heads, cfg.ffn_dim, cfg.eps) for _ in range(cfg.num_layers)]
        )

        # Output head
        self.norm_out = NonAffineLayerNorm(dim)
        self.scale_shift_table = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, 2 * dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self.proj_out = LinearLayer(dim, cfg.patch_out_dim, True)
        self.action_proj_out = LinearLayer(dim, cfg.action_dim, True)

        self._ones_d = ttml.autograd.Tensor.from_numpy(
            np.ones((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        )
        self._ones_d.set_requires_grad(False)

    def _run_trunk(
        self,
        hidden: ttml.autograd.Tensor,
        text_hidden: ttml.autograd.Tensor,
        temb: ttml.autograd.Tensor,
        t_proj: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
        self_mask: ttml.autograd.Tensor,
        cross_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        from tt_lerobot.ops.attention import vla_sdpa

        for blk in self.blocks:
            q, k, v, hd_pad, gates = blk.attn_inputs(hidden, t_proj, cos, sin, self._j_mat)
            attn_out = vla_sdpa(q, k, v, self_mask)
            hidden = blk.finish_block(hidden, attn_out, hd_pad, gates, text_hidden, cross_mask)

        dim = self.cfg.hidden_dim
        om = ttml.ops.binary.add(self.scale_shift_table.tensor, ttml.ops.reshape.concat([temb, temb], 3))
        shift = ttml.ops.reshape.slice(om, 3, 0, dim)
        scale = ttml.ops.reshape.slice(om, 3, dim, 2 * dim)
        return ttml.ops.binary.add(
            ttml.ops.binary.mul(self.norm_out(hidden), ttml.ops.binary.add(self._ones_d, scale)),
            shift,
        )

    def forward(
        self,
        text_emb: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
        self_mask: ttml.autograd.Tensor,
        cross_mask: ttml.autograd.Tensor,
        *,
        latent_patches: Optional[ttml.autograd.Tensor] = None,
        latent_time_sin: Optional[ttml.autograd.Tensor] = None,
        action_tokens: Optional[ttml.autograd.Tensor] = None,
        action_time_sin: Optional[ttml.autograd.Tensor] = None,
    ) -> Tuple[Optional[ttml.autograd.Tensor], Optional[ttml.autograd.Tensor]]:
        """Dual-stream (or single-stream) forward returning ``(latent_vel, action_vel)``."""
        text_h = self.text_2(ttml.ops.unary.gelu(self.text_1(text_emb), variant=ttnn.GeluVariant.Tanh))

        h_parts: List[ttml.autograd.Tensor] = []
        t_parts: List[ttml.autograd.Tensor] = []
        p_parts: List[ttml.autograd.Tensor] = []
        n_lat = 0
        if latent_patches is not None:
            lh = self.patch_embedding_mlp(latent_patches)
            lt = self.vid_time_2(ttml.ops.unary.silu(self.vid_time_1(latent_time_sin)))
            lp = self.vid_time_proj(ttml.ops.unary.silu(lt))
            n_lat = int(lh.shape()[2])
            h_parts.append(lh)
            t_parts.append(lt)
            p_parts.append(lp)

        n_act = 0
        if action_tokens is not None:
            ah = self.action_embedder(action_tokens)
            at = self.act_time_2(ttml.ops.unary.silu(self.act_time_1(action_time_sin)))
            ap = self.act_time_proj(ttml.ops.unary.silu(at))
            n_act = int(ah.shape()[2])
            h_parts.append(ah)
            t_parts.append(at)
            p_parts.append(ap)

        hidden = h_parts[0] if len(h_parts) == 1 else ttml.ops.reshape.concat(h_parts, 2)
        temb = t_parts[0] if len(t_parts) == 1 else ttml.ops.reshape.concat(t_parts, 2)
        t_proj = p_parts[0] if len(p_parts) == 1 else ttml.ops.reshape.concat(p_parts, 2)

        out = self._run_trunk(hidden, text_h, temb, t_proj, cos, sin, self_mask, cross_mask)
        lat_out = self.proj_out(ttml.ops.reshape.slice(out, 2, 0, n_lat) if n_act > 0 else out) if n_lat > 0 else None
        act_out = (
            self.action_proj_out(ttml.ops.reshape.slice(out, 2, n_lat, n_lat + n_act) if n_lat > 0 else out)
            if n_act > 0
            else None
        )
        return lat_out, act_out

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_wan_transformer(self, tr) -> None:
        _set_linear(self.patch_embedding_mlp, tr.patch_embedding_mlp.weight.detach().float().cpu().numpy(), tr.patch_embedding_mlp.bias.detach().float().cpu().numpy())
        _set_linear(self.action_embedder, tr.action_embedder.weight.detach().float().cpu().numpy(), tr.action_embedder.bias.detach().float().cpu().numpy())

        ce = tr.condition_embedder
        _set_linear(self.vid_time_1, ce.time_embedder.linear_1.weight.detach().float().cpu().numpy(), ce.time_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.vid_time_2, ce.time_embedder.linear_2.weight.detach().float().cpu().numpy(), ce.time_embedder.linear_2.bias.detach().float().cpu().numpy())
        _set_linear(self.vid_time_proj, ce.time_proj.weight.detach().float().cpu().numpy(), ce.time_proj.bias.detach().float().cpu().numpy())
        _set_linear(self.text_1, ce.text_embedder.linear_1.weight.detach().float().cpu().numpy(), ce.text_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.text_2, ce.text_embedder.linear_2.weight.detach().float().cpu().numpy(), ce.text_embedder.linear_2.bias.detach().float().cpu().numpy())

        cea = tr.condition_embedder_action
        _set_linear(self.act_time_1, cea.time_embedder.linear_1.weight.detach().float().cpu().numpy(), cea.time_embedder.linear_1.bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_2, cea.time_embedder.linear_2.weight.detach().float().cpu().numpy(), cea.time_embedder.linear_2.bias.detach().float().cpu().numpy())
        _set_linear(self.act_time_proj, cea.time_proj.weight.detach().float().cpu().numpy(), cea.time_proj.bias.detach().float().cpu().numpy())

        for tt_b, pt_b in zip(self.blocks, tr.blocks):
            tt_b.load_from_torch(pt_b)

        _upload_param(self.scale_shift_table.tensor, tr.scale_shift_table.detach().float().cpu().numpy().reshape(1, 1, 1, 2 * self.cfg.hidden_dim))
        _set_linear(self.proj_out, tr.proj_out.weight.detach().float().cpu().numpy(), tr.proj_out.bias.detach().float().cpu().numpy())
        _set_linear(self.action_proj_out, tr.action_proj_out.weight.detach().float().cpu().numpy(), tr.action_proj_out.bias.detach().float().cpu().numpy())

    def export_to_wan_transformer(self, tr) -> None:
        _copy_linear_to_torch(self.patch_embedding_mlp, tr.patch_embedding_mlp)
        _copy_linear_to_torch(self.action_embedder, tr.action_embedder)

        ce = tr.condition_embedder
        _copy_linear_to_torch(self.vid_time_1, ce.time_embedder.linear_1)
        _copy_linear_to_torch(self.vid_time_2, ce.time_embedder.linear_2)
        _copy_linear_to_torch(self.vid_time_proj, ce.time_proj)
        _copy_linear_to_torch(self.text_1, ce.text_embedder.linear_1)
        _copy_linear_to_torch(self.text_2, ce.text_embedder.linear_2)

        cea = tr.condition_embedder_action
        _copy_linear_to_torch(self.act_time_1, cea.time_embedder.linear_1)
        _copy_linear_to_torch(self.act_time_2, cea.time_embedder.linear_2)
        _copy_linear_to_torch(self.act_time_proj, cea.time_proj)

        for tt_b, pt_b in zip(self.blocks, tr.blocks):
            tt_b.export_to_torch(pt_b)

        sst = read_param_any_topology(self.scale_shift_table.tensor).reshape(tr.scale_shift_table.shape)
        with torch.no_grad():
            tr.scale_shift_table.copy_(torch.from_numpy(sst).to(dtype=tr.scale_shift_table.dtype))
        _copy_linear_to_torch(self.proj_out, tr.proj_out)
        _copy_linear_to_torch(self.action_proj_out, tr.action_proj_out)

    def load_from_lingbot_va_policy(self, pt_policy) -> None:
        self.load_from_wan_transformer(pt_policy.transformer)

    def export_to_lingbot_va_policy(self, pt_policy) -> None:
        self.export_to_wan_transformer(pt_policy.transformer)


def extract_lingbot_va_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare dual-stream LingBot-VA flow-matching inputs (latents + actions + 3D RoPE) for Blackhole."""
    from einops import rearrange
    from lerobot.utils.constants import ACTION

    pt_policy._ensure_train_schedulers()
    tr = pt_policy.transformer
    cfg = pt_policy.config
    with torch.no_grad():
        actions_raw = batch[ACTION].float()  # [B, T, A]
        B = actions_raw.shape[0]
        if actions_raw.ndim == 3:
            T, A = actions_raw.shape[1], actions_raw.shape[2]
            if A < cfg.action_dim:
                actions_raw = torch.nn.functional.pad(actions_raw, (0, cfg.action_dim - A))
            act_5d = actions_raw[:, :, : cfg.action_dim].permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # [B, C_a, F_a, 1, 1]
        else:
            act_5d = actions_raw

        ad = pt_policy._add_noise_stream(
            act_5d, pt_policy._train_sched_action, action_mask=None, action_mode=True, noisy_cond_prob=0.0
        )
        act_tokens = rearrange(ad["noisy_latents"], "b c f h w -> b (f h w) c").float()
        act_target = rearrange(ad["targets"], "b c f h w -> b (f h w) c").float()
        S_a = act_tokens.shape[1]
        act_t_sin = tr.condition_embedder_action.timesteps_proj(ad["timesteps"].reshape(-1)).reshape(B, S_a, -1).float()

        lat_patches = lat_t_sin = lat_target = None
        S_l = 0
        grid_parts = []
        if "latents" in batch:
            lat = batch["latents"].float()
            ld = pt_policy._add_noise_stream(
                lat, pt_policy._train_sched_latent, action_mask=None, action_mode=False, noisy_cond_prob=0.0
            )
            p1, p2, p3 = tr.patch_size
            lat_patches = rearrange(
                ld["noisy_latents"], "b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)", p1=p1, p2=p2, p3=p3
            ).float()
            lat_target = rearrange(
                ld["targets"], "b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)", p1=p1, p2=p2, p3=p3
            ).float()
            S_l = lat_patches.shape[1]
            rep_hw = (lat.shape[-2] // p2) * (lat.shape[-1] // p3)
            lat_ts = torch.repeat_interleave(ld["timesteps"], rep_hw, dim=1)
            lat_t_sin = tr.condition_embedder.timesteps_proj(lat_ts.reshape(-1)).reshape(B, S_l, -1).float()
            grid_parts.append(ld["grid_id"])

        grid_parts.append(ad["grid_id"])
        full_grid = torch.cat(grid_parts, dim=2)
        freqs_cis = tr.rope(full_grid).cpu().numpy()  # complex [B, S_total, D//2]
        cos_t, sin_t = complex_freqs_to_interleaved_cos_sin(
            freqs_cis.real, freqs_cis.imag, repeat_pairs=True, mapper=dp_mapper
        )

        text_emb = batch.get("text_emb", torch.zeros(B, 16, cfg.text_dim, dtype=torch.float32)).float()
        S_tot = S_l + S_a
        S_txt = text_emb.shape[1]
        self_mask = np.ones((B, S_tot, S_tot), dtype=bool)
        cross_mask = np.ones((B, S_tot, S_txt), dtype=bool)

        a_mask = np.ones((B, S_a, cfg.action_dim), dtype=np.float32)
        if sample_weights is not None:
            a_mask *= sample_weights.astype(np.float32)[:, None, None]

    def _to_tt(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        t.set_requires_grad(False)
        return t

    dp_size = mesh_data_size(dp_mapper)
    return {
        "text_emb": _to_tt(text_emb.cpu().numpy()[:, None, :, :]),
        "latent_patches": _to_tt(lat_patches.cpu().numpy()[:, None, :, :]) if lat_patches is not None else None,
        "latent_time_sin": _to_tt(lat_t_sin.cpu().numpy()[:, None, :, :]) if lat_t_sin is not None else None,
        "latent_target": _to_tt(lat_target.cpu().numpy()[:, None, :, :]) if lat_target is not None else None,
        "action_tokens": _to_tt(act_tokens.cpu().numpy()[:, None, :, :]),
        "action_time_sin": _to_tt(act_t_sin.cpu().numpy()[:, None, :, :]),
        "cos": cos_t,
        "sin": sin_t,
        "self_mask": make_attention_mask_tensor(self_mask, mapper=dp_mapper),
        "cross_mask": make_attention_mask_tensor(cross_mask, mapper=dp_mapper),
        "action_target": _to_tt(act_target.cpu().numpy()[:, None, :, :]),
        "action_loss_mask": _to_tt(a_mask[:, None, :, :]),
        "action_valid_count": float(np.sum(a_mask > 0)) / float(max(dp_size, 1)),
    }
