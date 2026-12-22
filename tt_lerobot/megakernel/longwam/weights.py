# SPDX-License-Identifier: Apache-2.0
"""Long-WAM checkpoint loader, algebraic weight folding, 8-bank Blackhole packing, and runtime step_mod builders.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of
file mmaps into anonymous RAM before any ``ttnn.from_torch`` upload.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from . import config as C
from .preprocess import compute_flow_schedule, timesteps_proj_wan

INV_SQRT_HD = 1.0 / math.sqrt(float(C.V_HD))  # 1 / sqrt(128)


def head_eo_perm(num_heads: int = C.V_HEADS, head_dim: int = C.V_HD) -> torch.Tensor:
    """Permutation mapping interleaved ``(e0,o0,e1,o1,...)`` -> half-split ``(e0..e63, o0..o63)`` per head."""
    idx = []
    for h in range(num_heads):
        base = h * head_dim
        idx.extend(range(base, base + head_dim, 2))
        idx.extend(range(base + 1, base + head_dim, 2))
    return torch.tensor(idx, dtype=torch.long)


PERM_EO_3072 = head_eo_perm(C.V_HEADS, C.V_HD)


def w_tiles(w_kn: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Kt, Nt, 32, 32]``."""
    k, n = w_kn.shape
    assert k % TILE == 0 and n % TILE == 0, (k, n)
    return w_kn.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3).contiguous()


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    """``[N]`` -> ``[Nt, 32, 32]`` (each row equals ``v[32j:32j+32]``)."""
    n = v.numel()
    assert n % TILE == 0, n
    return v.reshape(n // TILE, 1, TILE).expand(-1, TILE, TILE).contiguous()


def pack_direct_regions(regions: Sequence[List[torch.Tensor]], *, dtype=torch.float32) -> torch.Tensor:
    """Pack regions of tile-items into 8-bank striped ``[8, T_per_bank, 32, 32]``.

    Item ``g`` of a region sits at ``bank = g % 8``, ``slot = g // 8``.
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for items in regions:
        n_items = len(items)
        t_item = items[0].shape[0]
        slots = (n_items + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        buf = torch.zeros(N_DRAM_BANKS, slots, t_item, TILE, TILE, dtype=dtype)
        for g, ten in enumerate(items):
            buf[g % N_DRAM_BANKS, g // N_DRAM_BANKS] = ten.to(dtype)
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(buf[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def resolve_snapshot(repo_or_dir: str, *, allow_patterns: Optional[List[str]] = None) -> str:
    p = Path(repo_or_dir)
    if p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_or_dir, allow_patterns=allow_patterns)


@dataclass
class VAE3DResBlockWeights:
    norm1_g: torch.Tensor  # [C_in]
    conv1_w: torch.Tensor  # [C_out, C_in, 3, 3, 3]
    conv1_b: torch.Tensor  # [C_out]
    norm2_g: torch.Tensor  # [C_out]
    conv2_w: torch.Tensor  # [C_out, C_out, 3, 3, 3]
    conv2_b: torch.Tensor  # [C_out]
    short_w: Optional[torch.Tensor]  # [C_out, C_in] if C_in != C_out else None
    short_b: Optional[torch.Tensor]  # [C_out] if C_in != C_out else None


@dataclass
class VAE3DDownBlockWeights:
    in_dim: int
    out_dim: int
    factor_t: int
    factor_s: int
    resnets: List[VAE3DResBlockWeights]
    down_w: Optional[torch.Tensor]  # [out_dim, out_dim, 3, 3] stride 2 pad (0,1,0,1)
    down_b: Optional[torch.Tensor]  # [out_dim]
    time_w: Optional[torch.Tensor]  # [out_dim, out_dim, 3] (3x1x1 stride 2 temporal conv)
    time_b: Optional[torch.Tensor]  # [out_dim]


@dataclass
class VAE3DEncoderWeights:
    """Exact 3D causal Wan2.2 VAE encoder (T=13 -> 4 latent frames) + fused quant_conv / std / patch_embedding."""

    conv_in_w: torch.Tensor  # [160, 32, 3, 3, 3] (12 input ch padded to 32)
    conv_in_b: torch.Tensor  # [160]
    down_blocks: List[VAE3DDownBlockWeights]
    mid_res0: VAE3DResBlockWeights
    mid_attn_norm_g: torch.Tensor  # [640]
    mid_attn_qkv_w: torch.Tensor  # [640, 1920] (Q pre-scaled by 1/sqrt(640))
    mid_attn_qkv_b: torch.Tensor  # [1920]
    mid_attn_proj_w: torch.Tensor  # [640, 640]
    mid_attn_proj_b: torch.Tensor  # [640]
    mid_res1: VAE3DResBlockWeights
    norm_out_g: torch.Tensor  # [640]
    conv_out_w: torch.Tensor  # [96, 640, 3, 3, 3]
    conv_out_b: torch.Tensor  # [96]
    # Fused quant_conv(96->48) + (mu - mean)/std + patch_embedding(4x48->3072): [384, 3072] + [3072]
    fused_patch_w: torch.Tensor  # [384, 3072]
    fused_patch_b: torch.Tensor  # [3072]


@dataclass
class VideoLayerWeights:
    """Folded Wan2.2-5B Video DiT layer weights (all linear W stored as ``[K, N]`` bf16; SA Q/K permuted EO)."""

    scale_shift_table: torch.Tensor  # [6, 3072] bf16 (raw block base table)
    mod_t0: torch.Tensor  # [6, 3072] fp32: [1+scale_msa, shift_msa, gate_msa, 1+scale_mlp, shift_mlp, gate_mlp] at t=0
    sa_q_w: torch.Tensor  # [3072, 3072]
    sa_q_b: torch.Tensor  # [3072]
    sa_k_w: torch.Tensor  # [3072, 3072]
    sa_k_b: torch.Tensor  # [3072]
    sa_v_w: torch.Tensor  # [3072, 3072]
    sa_v_b: torch.Tensor  # [3072]
    sa_norm_q_w: torch.Tensor  # [3072] (pre-scaled by 1/sqrt(128))
    sa_norm_k_w: torch.Tensor  # [3072]
    sa_o_w: torch.Tensor  # [3072, 3072]
    sa_o_b: torch.Tensor  # [3072]
    norm2_w: torch.Tensor  # [3072] (cross-attn affine LayerNorm weight)
    norm2_b: torch.Tensor  # [3072]
    ca_q_w: torch.Tensor  # [3072, 3072]
    ca_q_b: torch.Tensor  # [3072]
    ca_k_w: torch.Tensor  # [3072, 3072]
    ca_k_b: torch.Tensor  # [3072]
    ca_v_w: torch.Tensor  # [3072, 3072]
    ca_v_b: torch.Tensor  # [3072]
    ca_norm_q_w: torch.Tensor  # [3072] (pre-scaled by 1/sqrt(128))
    ca_norm_k_w: torch.Tensor  # [3072]
    ca_o_w: torch.Tensor  # [3072, 3072]
    ca_o_b: torch.Tensor  # [3072]
    ffn0_w: torch.Tensor  # [3072, 14336]
    ffn0_b: torch.Tensor  # [14336]
    ffn2_w: torch.Tensor  # [14336, 3072]
    ffn2_b: torch.Tensor  # [3072]


@dataclass
class ActionLayerWeights:
    """Folded Long-WAM ActionExpert layer weights (all linear W stored as ``[K, N]`` bf16; SA Q/K permuted EO)."""

    scale_shift_table: torch.Tensor  # [6, 1024] bf16
    sa_q_w: torch.Tensor  # [1024, 3072]
    sa_q_b: torch.Tensor  # [3072]
    sa_k_w: torch.Tensor  # [1024, 3072]
    sa_k_b: torch.Tensor  # [3072]
    sa_v_w: torch.Tensor  # [1024, 3072]
    sa_v_b: torch.Tensor  # [3072]
    sa_norm_q_w: torch.Tensor  # [3072] (pre-scaled by 1/sqrt(128))
    sa_norm_k_w: torch.Tensor  # [3072]
    sa_o_w: torch.Tensor  # [3072, 1024]
    sa_o_b: torch.Tensor  # [1024]
    norm2_w: torch.Tensor  # [1024]
    norm2_b: torch.Tensor  # [1024]
    ca_q_w: torch.Tensor  # [1024, 3072]
    ca_q_b: torch.Tensor  # [3072]
    ca_k_w: torch.Tensor  # [1024, 3072]
    ca_k_b: torch.Tensor  # [3072]
    ca_v_w: torch.Tensor  # [1024, 3072]
    ca_v_b: torch.Tensor  # [3072]
    ca_norm_q_w: torch.Tensor  # [3072] (pre-scaled by 1/sqrt(128))
    ca_norm_k_w: torch.Tensor  # [3072]
    ca_o_w: torch.Tensor  # [3072, 1024]
    ca_o_b: torch.Tensor  # [1024]
    ffn0_w: torch.Tensor  # [1024, 4096]
    ffn0_b: torch.Tensor  # [4096]
    ffn2_w: torch.Tensor  # [4096, 1024]
    ffn2_b: torch.Tensor  # [1024]


@dataclass
class LongWAMFoldedWeights:
    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    toggle_dims: Tuple[int, ...]
    # MIN_MAX normalization stats
    state_min: torch.Tensor  # [8] fp32
    state_max: torch.Tensor  # [8] fp32
    action_min: torch.Tensor  # [7] fp32
    action_max: torch.Tensor  # [7] fp32
    # Stage 1: 3D Causal Wan2.2 VAE Encoder + fused clean patch_embedding
    vae: VAE3DEncoderWeights
    # Stage 2 & 3: Proprio + Text Embeddings + Video DiT
    proprio_w: torch.Tensor  # [32, 4096] (rows 0..7 real, 8..31 zero)
    proprio_b: torch.Tensor  # [4096]
    v_text0_w: torch.Tensor  # [4096, 3072]
    v_text0_b: torch.Tensor  # [3072]
    v_text2_w: torch.Tensor  # [3072, 3072]
    v_text2_b: torch.Tensor  # [3072]
    a_text0_w: torch.Tensor  # [4096, 1024]
    a_text0_b: torch.Tensor  # [1024]
    a_text2_w: torch.Tensor  # [1024, 1024]
    a_text2_b: torch.Tensor  # [1024]
    # Future video patch_embedding (in (dy, dx, c) order matching proj_out!) & output head
    v_patch_w: torch.Tensor  # [192, 3072] bf16
    v_patch_b: torch.Tensor  # [3072] bf16
    v_proj_out_w: torch.Tensor  # [3072, 192] bf16
    v_proj_out_b: torch.Tensor  # [192] bf16
    v_out_table: torch.Tensor  # [2, 3072] bf16 ([shift, scale])
    v_time0_w: torch.Tensor  # [3072, 256] bf16
    v_time0_b: torch.Tensor  # [3072] bf16
    v_time2_w: torch.Tensor  # [3072, 3072] bf16
    v_time2_b: torch.Tensor  # [3072] bf16
    v_tproj_w: torch.Tensor  # [18432, 3072] bf16
    v_tproj_b: torch.Tensor  # [18432] bf16
    video_layers: List[VideoLayerWeights]
    # Stage 4: Action Expert
    a_enc_w: torch.Tensor  # [32, 1024] (rows 0..6 real, 7..31 zero)
    a_enc_b: torch.Tensor  # [1024]
    a_head_w: torch.Tensor  # [1024, 32] (cols 0..6 real, 7..31 zero)
    a_head_b: torch.Tensor  # [32]
    a_time0_w: torch.Tensor  # [1024, 256] bf16
    a_time0_b: torch.Tensor  # [1024] bf16
    a_time2_w: torch.Tensor  # [1024, 1024] bf16
    a_time2_b: torch.Tensor  # [1024] bf16
    a_tproj_w: torch.Tensor  # [6144, 1024] bf16
    a_tproj_b: torch.Tensor  # [6144] bf16
    action_layers: List[ActionLayerWeights]

    def precompute_video_imagine_mod(
        self,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        imagine_sigma: float = C.DEFAULT_IMAGINE_SIGMA,
        flow_shift: float = C.DEFAULT_FLOW_SHIFT,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute Future Video DiT AdaLN modulations for ``imagine_steps`` Euler steps + 1 final cache pass.

        Returns:
          - ``block_mod``: ``[imagine_steps + 1, 30, 6, 3072]`` fp32
            order: ``[1 + scale_msa, shift_msa, gate_msa, 1 + scale_mlp, shift_mlp, gate_mlp]``
            slot ``0..imagine_steps-1`` = Euler steps; slot ``imagine_steps`` = final cache pass at ``imagine_sigma * 1000``.
          - ``out_mod``:   ``[imagine_steps, 2, 3072]`` fp32 order ``[1 + scale_out, shift_out]``
          - ``deltas``:    ``[imagine_steps]`` fp32 (Euler step sizes ``following - current``)
        """
        n = int(imagine_steps)
        ts_steps, deltas = compute_flow_schedule(n, flow_shift=flow_shift, target=imagine_sigma)
        t_cache = torch.tensor([float(imagine_sigma) * float(C.NUM_TRAIN_TIMESTEPS)], dtype=torch.bfloat16).float()
        all_ts = torch.cat([ts_steps, t_cache], dim=0)  # [n + 1]

        block_mod = torch.zeros(n + 1, C.V_LAYERS, 6, C.V_HIDDEN, dtype=torch.float32)
        out_mod = torch.zeros(max(n, 1), 2, C.V_HIDDEN, dtype=torch.float32)

        for s in range(n + 1):
            t_emb = timesteps_proj_wan(all_ts[s : s + 1], C.V_FREQ_DIM).to(torch.bfloat16)
            temb = F.linear(F.silu(F.linear(t_emb, self.v_time0_w, self.v_time0_b)), self.v_time2_w, self.v_time2_b)
            t_mod = F.linear(F.silu(temb), self.v_tproj_w, self.v_tproj_b).view(6, C.V_HIDDEN)  # bf16
            for l, lay in enumerate(self.video_layers):
                m = (lay.scale_shift_table + t_mod).float()
                block_mod[s, l, 0] = 1.0 + m[1]
                block_mod[s, l, 1] = m[0]
                block_mod[s, l, 2] = m[2]
                block_mod[s, l, 3] = 1.0 + m[4]
                block_mod[s, l, 4] = m[3]
                block_mod[s, l, 5] = m[5]
            if s < n:
                # mot_longwam.py: shift, scale = (self.video.scale_shift_table.unsqueeze(0) + embed.unsqueeze(2)).unbind(2)
                om = (self.v_out_table + temb).float()  # [2, 3072]: [shift, scale]
                out_mod[s, 0] = 1.0 + om[1]  # 1 + scale
                out_mod[s, 1] = om[0]        # shift

        return block_mod, out_mod, deltas

    def precompute_action_step_mod(
        self,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        flow_shift: float = C.DEFAULT_FLOW_SHIFT,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute ActionExpert AdaLN modulations and Euler deltas for runtime ``(num_steps, flow_shift)``.

        Returns:
          - ``step_mod``: ``[num_steps, 30, 6, 1024]`` fp32
            order: ``[1 + scale_msa, shift_msa, gate_msa, 1 + scale_mlp, shift_mlp, gate_mlp]``
          - ``deltas``:   ``[num_steps]`` fp32
        """
        timesteps, deltas = compute_flow_schedule(num_steps, flow_shift=flow_shift, target=0.0)
        out = torch.zeros(num_steps, C.A_LAYERS, 6, C.A_HIDDEN, dtype=torch.float32)

        for s in range(num_steps):
            t_emb = timesteps_proj_wan(timesteps[s : s + 1], C.A_FREQ_DIM).to(torch.bfloat16)
            temb = F.linear(F.silu(F.linear(t_emb, self.a_time0_w, self.a_time0_b)), self.a_time2_w, self.a_time2_b)
            t_mod = F.linear(F.silu(temb), self.a_tproj_w, self.a_tproj_b).view(6, C.A_HIDDEN)  # bf16
            for l, lay in enumerate(self.action_layers):
                m = (lay.scale_shift_table + t_mod).float()
                out[s, l, 0] = 1.0 + m[1]
                out[s, l, 1] = m[0]
                out[s, l, 2] = m[2]
                out[s, l, 3] = 1.0 + m[4]
                out[s, l, 4] = m[3]
                out[s, l, 5] = m[5]
        return out, deltas


def _load_vae_encoder_3d(
    f: Any,
    keys: set[str],
    vae_cfg: Dict[str, Any],
    patch_emb_w: torch.Tensor,
    patch_emb_b: torch.Tensor,
) -> VAE3DEncoderWeights:
    latents_mean = torch.tensor(vae_cfg["latents_mean"], dtype=torch.float32)  # [48]
    latents_std = torch.tensor(vae_cfg["latents_std"], dtype=torch.float32)    # [48]

    def get(k: str) -> torch.Tensor:
        return f.get_tensor(k).to(torch.bfloat16).clone()

    def load_res(prefix: str) -> VAE3DResBlockWeights:
        sw_k = f"{prefix}.conv_shortcut.weight"
        if sw_k in keys:
            sw = get(sw_k)[:, :, 0, 0, 0].contiguous()
            sb = get(f"{prefix}.conv_shortcut.bias")
        else:
            sw, sb = None, None
        return VAE3DResBlockWeights(
            norm1_g=get(f"{prefix}.norm1.gamma").reshape(-1),
            conv1_w=get(f"{prefix}.conv1.weight"),
            conv1_b=get(f"{prefix}.conv1.bias"),
            norm2_g=get(f"{prefix}.norm2.gamma").reshape(-1),
            conv2_w=get(f"{prefix}.conv2.weight"),
            conv2_b=get(f"{prefix}.conv2.bias"),
            short_w=sw,
            short_b=sb,
        )

    # conv_in: [160, 12, 3, 3, 3] -> pad Cin 12->32
    cin_raw = get("vae.encoder.conv_in.weight")
    conv_in_w = torch.zeros(160, 32, 3, 3, 3, dtype=torch.bfloat16)
    conv_in_w[:, :12, :, :, :] = cin_raw
    conv_in_b = get("vae.encoder.conv_in.bias")

    # 4 down_blocks: dims [160, 160, 320, 640, 640], temperal_downsample=[False, True, True]
    down_specs = [
        (0, 160, 160, 1, 2, True, False),
        (1, 160, 320, 2, 2, True, True),
        (2, 320, 640, 2, 2, True, True),
        (3, 640, 640, 1, 1, False, False),
    ]
    down_blocks: List[VAE3DDownBlockWeights] = []
    for idx, ind, outd, ft, fs, has_down, has_time in down_specs:
        pfx = f"vae.encoder.down_blocks.{idx}"
        resnets = [load_res(f"{pfx}.resnets.{r}") for r in range(2)]
        if has_down:
            dw = get(f"{pfx}.downsampler.resample.1.weight")  # [outd, outd, 3, 3]
            db = get(f"{pfx}.downsampler.resample.1.bias")
        else:
            dw, db = None, None
        if has_time:
            tw = get(f"{pfx}.downsampler.time_conv.weight")[:, :, :, 0, 0].contiguous()  # [outd, outd, 3]
            tb = get(f"{pfx}.downsampler.time_conv.bias")
        else:
            tw, tb = None, None
        down_blocks.append(VAE3DDownBlockWeights(ind, outd, ft, fs, resnets, dw, db, tw, tb))

    # mid_block
    mid_res0 = load_res("vae.encoder.mid_block.resnets.0")
    mid_attn_norm_g = get("vae.encoder.mid_block.attentions.0.norm.gamma").reshape(-1)
    qkv_w_raw = get("vae.encoder.mid_block.attentions.0.to_qkv.weight")[:, :, 0, 0].float()  # [1920, 640]
    qkv_b_raw = get("vae.encoder.mid_block.attentions.0.to_qkv.bias").float()
    inv_sqrt_640 = 1.0 / math.sqrt(640.0)
    qkv_w_raw[:640] *= inv_sqrt_640
    qkv_b_raw[:640] *= inv_sqrt_640
    mid_attn_qkv_w = qkv_w_raw.t().contiguous().to(torch.bfloat16)  # [640, 1920]
    mid_attn_qkv_b = qkv_b_raw.to(torch.bfloat16)
    mid_attn_proj_w = get("vae.encoder.mid_block.attentions.0.proj.weight")[:, :, 0, 0].t().contiguous()
    mid_attn_proj_b = get("vae.encoder.mid_block.attentions.0.proj.bias")
    mid_res1 = load_res("vae.encoder.mid_block.resnets.1")

    norm_out_g = get("vae.encoder.norm_out.gamma").reshape(-1)
    conv_out_w = get("vae.encoder.conv_out.weight")  # [96, 640, 3, 3, 3]
    conv_out_b = get("vae.encoder.conv_out.bias")

    # Fused quant_conv(96->48) + (mu - mean)/std + patch_embedding(48, 1, 2, 2 -> 3072)
    q_w = get("vae.quant_conv.weight")[:48, :, 0, 0, 0].float()  # [48, 96]
    q_b = get("vae.quant_conv.bias")[:48].float()               # [48]
    A = q_w / latents_std[:, None]                              # [48, 96]
    b_z = (q_b - latents_mean) / latents_std                    # [48]

    pw = patch_emb_w.float()  # [3072, 48, 1, 2, 2]
    pb = patch_emb_b.float()  # [3072]
    fused_blocks = []
    fused_b = pb.clone()
    for dy in (0, 1):
        for dx in (0, 1):
            w_sub = pw[:, :, 0, dy, dx]  # [3072, 48]
            fused_blocks.append((w_sub @ A).t())  # [96, 3072]
            fused_b = fused_b + (w_sub @ b_z)
    fused_patch_w = torch.cat(fused_blocks, dim=0).contiguous().to(torch.bfloat16)  # [384, 3072]
    fused_patch_b = fused_b.to(torch.bfloat16)

    return VAE3DEncoderWeights(
        conv_in_w=conv_in_w,
        conv_in_b=conv_in_b,
        down_blocks=down_blocks,
        mid_res0=mid_res0,
        mid_attn_norm_g=mid_attn_norm_g,
        mid_attn_qkv_w=mid_attn_qkv_w,
        mid_attn_qkv_b=mid_attn_qkv_b,
        mid_attn_proj_w=mid_attn_proj_w,
        mid_attn_proj_b=mid_attn_proj_b,
        mid_res1=mid_res1,
        norm_out_g=norm_out_g,
        conv_out_w=conv_out_w,
        conv_out_b=conv_out_b,
        fused_patch_w=fused_patch_w,
        fused_patch_b=fused_patch_b,
    )


def load_longwam_weights(
    repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
) -> LongWAMFoldedWeights:
    """Load and algebraically fold all Long-WAM weights (excluding UMT5 text encoder) into anonymous host RAM."""
    snap_dir = resolve_snapshot(repo_or_dir)
    snap = Path(snap_dir)
    cfg = json.loads((snap / "config.json").read_text())
    toggle_dims = tuple(int(d) for d in cfg.get("toggle_action_dimensions", [-1]))

    # Load preprocessor/postprocessor MIN_MAX stats
    pre_sf = snap / "policy_preprocessor_step_2_normalizer_processor.safetensors"
    post_sf = snap / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    with safe_open(str(pre_sf), framework="pt", device="cpu") as f:
        state_min = f.get_tensor("observation.state.min").float().clone()
        state_max = f.get_tensor("observation.state.max").float().clone()
    with safe_open(str(post_sf), framework="pt", device="cpu") as f:
        action_min = f.get_tensor("action.min").float().clone()
        action_max = f.get_tensor("action.max").float().clone()

    perm = PERM_EO_3072
    sf_path = snap / "model.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def get(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        patch_w_5d = get("dit.video.patch_embedding.weight")  # [3072, 48, 1, 2, 2]
        patch_b = get("dit.video.patch_embedding.bias")       # [3072]

        # Stage 1: 3D Causal Wan2.2 VAE + fused clean patch_embedding
        vae = _load_vae_encoder_3d(f, keys, cfg["vae_config"], patch_w_5d, patch_b)

        # Future patch_embedding aligned to proj_out's (dy, dx, c) order:
        # [3072, 48, 1, 2, 2] -> permute(0, 2, 3, 4, 1) -> [3072, 1, 2, 2, 48] -> [3072, 192] -> t() -> [192, 3072]
        v_patch_w = patch_w_5d.permute(0, 2, 3, 4, 1).contiguous().view(C.V_HIDDEN, C.V_PATCH_DIM).t().contiguous()
        v_patch_b = patch_b
        v_proj_out_w = get("dit.video.proj_out.weight").t().contiguous()  # [3072, 192]
        v_proj_out_b = get("dit.video.proj_out.bias")                     # [192]
        v_out_table = get("dit.video.scale_shift_table")[0]               # [2, 3072]

        # Proprio + text embeddings
        pw_raw = get("proprio_encoder.weight")  # [4096, 8]
        proprio_w = torch.zeros(32, C.TEXT_DIM, dtype=torch.bfloat16)
        proprio_w[: C.PROPRIO_DIM, :] = pw_raw.t()
        proprio_b = get("proprio_encoder.bias")

        v_text0_w = get("dit.video.condition_embedder.text_embedder.linear_1.weight").t().contiguous()
        v_text0_b = get("dit.video.condition_embedder.text_embedder.linear_1.bias")
        v_text2_w = get("dit.video.condition_embedder.text_embedder.linear_2.weight").t().contiguous()
        v_text2_b = get("dit.video.condition_embedder.text_embedder.linear_2.bias")

        a_text0_w = get("dit.action.condition_embedder.text_embedder.linear_1.weight").t().contiguous()
        a_text0_b = get("dit.action.condition_embedder.text_embedder.linear_1.bias")
        a_text2_w = get("dit.action.condition_embedder.text_embedder.linear_2.weight").t().contiguous()
        a_text2_b = get("dit.action.condition_embedder.text_embedder.linear_2.bias")

        # Video time embedder (bf16 matching modeling_longwam.py)
        v_time0_w = get("dit.video.condition_embedder.time_embedder.linear_1.weight")
        v_time0_b = get("dit.video.condition_embedder.time_embedder.linear_1.bias")
        v_time2_w = get("dit.video.condition_embedder.time_embedder.linear_2.weight")
        v_time2_b = get("dit.video.condition_embedder.time_embedder.linear_2.bias")
        v_tproj_w = get("dit.video.condition_embedder.time_proj.weight")
        v_tproj_b = get("dit.video.condition_embedder.time_proj.bias")

        # Precompute clean video t=0 modulation
        t0_emb = timesteps_proj_wan(torch.zeros(1), C.V_FREQ_DIM).to(torch.bfloat16)
        t0_h = F.linear(F.silu(F.linear(t0_emb, v_time0_w, v_time0_b)), v_time2_w, v_time2_b)
        v_tmod0 = F.linear(F.silu(t0_h), v_tproj_w, v_tproj_b).view(6, C.V_HIDDEN)  # bf16

        # 30 Wan2.2-5B Video DiT layers (all 30 full — needed by both Clean Prefill & Future Imagine!)
        video_layers: List[VideoLayerWeights] = []
        for l in range(C.V_LAYERS):
            pfx = f"dit.video.blocks.{l}"
            ss_tab = get(f"{pfx}.scale_shift_table")[0]  # [6, 3072] bf16
            m0 = (ss_tab + v_tmod0).float()
            mod_t0 = torch.stack([1.0 + m0[1], m0[0], m0[2], 1.0 + m0[4], m0[3], m0[5]], dim=0)

            video_layers.append(
                VideoLayerWeights(
                    scale_shift_table=ss_tab,
                    mod_t0=mod_t0,
                    sa_q_w=get(f"{pfx}.attn1.to_q.weight")[perm].t().contiguous(),
                    sa_q_b=get(f"{pfx}.attn1.to_q.bias")[perm].contiguous(),
                    sa_k_w=get(f"{pfx}.attn1.to_k.weight")[perm].t().contiguous(),
                    sa_k_b=get(f"{pfx}.attn1.to_k.bias")[perm].contiguous(),
                    sa_v_w=get(f"{pfx}.attn1.to_v.weight").t().contiguous(),
                    sa_v_b=get(f"{pfx}.attn1.to_v.bias"),
                    sa_norm_q_w=(get(f"{pfx}.attn1.norm_q.weight")[perm].float() * INV_SQRT_HD).to(torch.bfloat16),
                    sa_norm_k_w=get(f"{pfx}.attn1.norm_k.weight")[perm].contiguous(),
                    sa_o_w=get(f"{pfx}.attn1.to_out.0.weight").t().contiguous(),
                    sa_o_b=get(f"{pfx}.attn1.to_out.0.bias"),
                    norm2_w=get(f"{pfx}.norm2.weight"),
                    norm2_b=get(f"{pfx}.norm2.bias"),
                    ca_q_w=get(f"{pfx}.attn2.to_q.weight").t().contiguous(),
                    ca_q_b=get(f"{pfx}.attn2.to_q.bias"),
                    ca_k_w=get(f"{pfx}.attn2.to_k.weight").t().contiguous(),
                    ca_k_b=get(f"{pfx}.attn2.to_k.bias"),
                    ca_v_w=get(f"{pfx}.attn2.to_v.weight").t().contiguous(),
                    ca_v_b=get(f"{pfx}.attn2.to_v.bias"),
                    ca_norm_q_w=(get(f"{pfx}.attn2.norm_q.weight").float() * INV_SQRT_HD).to(torch.bfloat16),
                    ca_norm_k_w=get(f"{pfx}.attn2.norm_k.weight"),
                    ca_o_w=get(f"{pfx}.attn2.to_out.0.weight").t().contiguous(),
                    ca_o_b=get(f"{pfx}.attn2.to_out.0.bias"),
                    ffn0_w=get(f"{pfx}.ffn.net.0.proj.weight").t().contiguous(),
                    ffn0_b=get(f"{pfx}.ffn.net.0.proj.bias"),
                    ffn2_w=get(f"{pfx}.ffn.net.2.weight").t().contiguous(),
                    ffn2_b=get(f"{pfx}.ffn.net.2.bias"),
                )
            )

        # Action Expert encoder, head, time MLP, and 30 layers
        a_enc_raw = get("dit.action.action_encoder.weight")  # [1024, 7]
        a_enc_w = torch.zeros(32, C.A_HIDDEN, dtype=torch.bfloat16)
        a_enc_w[: C.ACTION_DIM, :] = a_enc_raw.t()
        a_enc_b = get("dit.action.action_encoder.bias")

        a_head_raw = get("dit.action.head.weight")  # [7, 1024]
        a_head_w = torch.zeros(C.A_HIDDEN, 32, dtype=torch.bfloat16)
        a_head_w[:, : C.ACTION_DIM] = a_head_raw.t()
        a_head_b = torch.zeros(32, dtype=torch.bfloat16)
        a_head_b[: C.ACTION_DIM] = get("dit.action.head.bias")

        a_time0_w = get("dit.action.condition_embedder.time_embedder.linear_1.weight")
        a_time0_b = get("dit.action.condition_embedder.time_embedder.linear_1.bias")
        a_time2_w = get("dit.action.condition_embedder.time_embedder.linear_2.weight")
        a_time2_b = get("dit.action.condition_embedder.time_embedder.linear_2.bias")
        a_tproj_w = get("dit.action.condition_embedder.time_proj.weight")
        a_tproj_b = get("dit.action.condition_embedder.time_proj.bias")

        action_layers: List[ActionLayerWeights] = []
        for l in range(C.A_LAYERS):
            pfx = f"dit.action.blocks.{l}"
            action_layers.append(
                ActionLayerWeights(
                    scale_shift_table=get(f"{pfx}.scale_shift_table")[0],
                    sa_q_w=get(f"{pfx}.attn1.to_q.weight")[perm].t().contiguous(),
                    sa_q_b=get(f"{pfx}.attn1.to_q.bias")[perm].contiguous(),
                    sa_k_w=get(f"{pfx}.attn1.to_k.weight")[perm].t().contiguous(),
                    sa_k_b=get(f"{pfx}.attn1.to_k.bias")[perm].contiguous(),
                    sa_v_w=get(f"{pfx}.attn1.to_v.weight").t().contiguous(),
                    sa_v_b=get(f"{pfx}.attn1.to_v.bias"),
                    sa_norm_q_w=(get(f"{pfx}.attn1.norm_q.weight")[perm].float() * INV_SQRT_HD).to(torch.bfloat16),
                    sa_norm_k_w=get(f"{pfx}.attn1.norm_k.weight")[perm].contiguous(),
                    sa_o_w=get(f"{pfx}.attn1.to_out.0.weight").t().contiguous(),
                    sa_o_b=get(f"{pfx}.attn1.to_out.0.bias"),
                    norm2_w=get(f"{pfx}.norm2.weight"),
                    norm2_b=get(f"{pfx}.norm2.bias"),
                    ca_q_w=get(f"{pfx}.attn2.to_q.weight").t().contiguous(),
                    ca_q_b=get(f"{pfx}.attn2.to_q.bias"),
                    ca_k_w=get(f"{pfx}.attn2.to_k.weight").t().contiguous(),
                    ca_k_b=get(f"{pfx}.attn2.to_k.bias"),
                    ca_v_w=get(f"{pfx}.attn2.to_v.weight").t().contiguous(),
                    ca_v_b=get(f"{pfx}.attn2.to_v.bias"),
                    ca_norm_q_w=(get(f"{pfx}.attn2.norm_q.weight").float() * INV_SQRT_HD).to(torch.bfloat16),
                    ca_norm_k_w=get(f"{pfx}.attn2.norm_k.weight"),
                    ca_o_w=get(f"{pfx}.attn2.to_out.0.weight").t().contiguous(),
                    ca_o_b=get(f"{pfx}.attn2.to_out.0.bias"),
                    ffn0_w=get(f"{pfx}.ffn.net.0.proj.weight").t().contiguous(),
                    ffn0_b=get(f"{pfx}.ffn.net.0.proj.bias"),
                    ffn2_w=get(f"{pfx}.ffn.net.2.weight").t().contiguous(),
                    ffn2_b=get(f"{pfx}.ffn.net.2.bias"),
                )
            )

    return LongWAMFoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap_dir,
        config_json=cfg,
        toggle_dims=toggle_dims,
        state_min=state_min,
        state_max=state_max,
        action_min=action_min,
        action_max=action_max,
        vae=vae,
        proprio_w=proprio_w,
        proprio_b=proprio_b,
        v_text0_w=v_text0_w,
        v_text0_b=v_text0_b,
        v_text2_w=v_text2_w,
        v_text2_b=v_text2_b,
        a_text0_w=a_text0_w,
        a_text0_b=a_text0_b,
        a_text2_w=a_text2_w,
        a_text2_b=a_text2_b,
        v_patch_w=v_patch_w,
        v_patch_b=v_patch_b,
        v_proj_out_w=v_proj_out_w,
        v_proj_out_b=v_proj_out_b,
        v_out_table=v_out_table,
        v_time0_w=v_time0_w,
        v_time0_b=v_time0_b,
        v_time2_w=v_time2_w,
        v_time2_b=v_time2_b,
        v_tproj_w=v_tproj_w,
        v_tproj_b=v_tproj_b,
        video_layers=video_layers,
        a_enc_w=a_enc_w,
        a_enc_b=a_enc_b,
        a_head_w=a_head_w,
        a_head_b=a_head_b,
        a_time0_w=a_time0_w,
        a_time0_b=a_time0_b,
        a_time2_w=a_time2_w,
        a_time2_b=a_time2_b,
        a_tproj_w=a_tproj_w,
        a_tproj_b=a_tproj_b,
        action_layers=action_layers,
    )
