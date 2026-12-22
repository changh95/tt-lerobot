# SPDX-License-Identifier: Apache-2.0
"""FastWAM checkpoint loader, algebraic weight folding, 8-bank Blackhole packing, and step_mod builder.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` / VAE safetensors
is cloned out of file mmaps into anonymous RAM before any ``ttnn.from_torch`` upload.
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
from .preprocess import compute_flow_schedule, sinusoidal_embedding_1d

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
class VAEResBlockWeights:
    norm1_g: torch.Tensor  # [C_in]
    conv1_w: torch.Tensor  # [C_out, C_in, 3, 3]
    conv1_b: torch.Tensor  # [C_out]
    norm2_g: torch.Tensor  # [C_out]
    conv2_w: torch.Tensor  # [C_out, C_out, 3, 3]
    conv2_b: torch.Tensor  # [C_out]
    short_w: Optional[torch.Tensor]  # [C_out, C_in] if C_in != C_out else None
    short_b: Optional[torch.Tensor]  # [C_out] if C_in != C_out else None


@dataclass
class VAEDownBlockWeights:
    in_dim: int
    out_dim: int
    factor_t: int
    factor_s: int
    resnets: List[VAEResBlockWeights]
    down_w: Optional[torch.Tensor]  # [out_dim, out_dim, 3, 3] stride 2 pad (0,1,0,1)
    down_b: Optional[torch.Tensor]  # [out_dim]


@dataclass
class VAEEncoder2DWeights:
    """2D-collapsed Wan2.2 VAE encoder + fused quant_conv / standardization / patch_embedding."""

    conv_in_w: torch.Tensor  # [160, 32, 3, 3] (12 input ch padded to 32)
    conv_in_b: torch.Tensor  # [160]
    down_blocks: List[VAEDownBlockWeights]
    mid_res0: VAEResBlockWeights
    mid_attn_norm_g: torch.Tensor  # [640]
    mid_attn_qkv_w: torch.Tensor  # [640, 1920] (Q rows pre-scaled by 1/sqrt(640))
    mid_attn_qkv_b: torch.Tensor  # [1920]
    mid_attn_proj_w: torch.Tensor  # [640, 640]
    mid_attn_proj_b: torch.Tensor  # [640]
    mid_res1: VAEResBlockWeights
    norm_out_g: torch.Tensor  # [640]
    conv_out_w: torch.Tensor  # [96, 640, 3, 3]
    conv_out_b: torch.Tensor  # [96]
    # Fused quant_conv(96->48) + (mu - mean)/std + patch_embedding(4x48->3072): [384, 3072] + [3072]
    fused_patch_w: torch.Tensor  # [384, 3072]
    fused_patch_b: torch.Tensor  # [3072]


@dataclass
class VideoLayerWeights:
    """Folded WanVideoDiT layer weights (all linear W stored as ``[K, N]`` bf16; Q/K permuted EO)."""

    # Precomputed t=0 modulations: [6, 3072] = [1+scale_msa, shift_msa, gate_msa, 1+scale_mlp, shift_mlp, gate_mlp]
    mod_t0: torch.Tensor  # [6, 3072] fp32
    sa_q_w: Optional[torch.Tensor]  # [3072, 3072] (None for layer 29)
    sa_q_b: Optional[torch.Tensor]
    sa_k_w: torch.Tensor  # [3072, 3072]
    sa_k_b: torch.Tensor
    sa_v_w: torch.Tensor  # [3072, 3072]
    sa_v_b: torch.Tensor
    sa_norm_q_w: Optional[torch.Tensor]  # [3072] (pre-scaled by 1/sqrt(128))
    sa_norm_k_w: torch.Tensor  # [3072]
    sa_o_w: Optional[torch.Tensor]
    sa_o_b: Optional[torch.Tensor]
    norm3_w: Optional[torch.Tensor]
    norm3_b: Optional[torch.Tensor]
    ca_q_w: Optional[torch.Tensor]
    ca_q_b: Optional[torch.Tensor]
    ca_k_w: Optional[torch.Tensor]
    ca_k_b: Optional[torch.Tensor]
    ca_v_w: Optional[torch.Tensor]
    ca_v_b: Optional[torch.Tensor]
    ca_norm_q_w: Optional[torch.Tensor]  # [3072] (pre-scaled by 1/sqrt(128))
    ca_norm_k_w: Optional[torch.Tensor]  # [3072]
    ca_o_w: Optional[torch.Tensor]
    ca_o_b: Optional[torch.Tensor]
    ffn0_w: Optional[torch.Tensor]  # [3072, 14336]
    ffn0_b: Optional[torch.Tensor]
    ffn2_w: Optional[torch.Tensor]  # [14336, 3072]
    ffn2_b: Optional[torch.Tensor]


@dataclass
class ActionLayerWeights:
    """Folded ActionDiT layer weights (all linear W stored as ``[K, N]`` bf16; self_attn Q/K permuted EO)."""

    modulation: torch.Tensor  # [6, 1024] bf16 (raw block base modulation for runtime step_mod)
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
    norm3_w: torch.Tensor  # [1024]
    norm3_b: torch.Tensor  # [1024]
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
class FastWAMFoldedWeights:
    repo_id: str
    snapshot_dir: str
    vae_dir: str
    config_json: Dict[str, Any]
    toggle_dims: Tuple[int, ...]
    # Normalization stats (MIN_MAX)
    state_min: torch.Tensor  # [8] fp32
    state_max: torch.Tensor  # [8] fp32
    action_min: torch.Tensor  # [7] fp32
    action_max: torch.Tensor  # [7] fp32
    # Stage 1: VAE + fused patch_embedding
    vae: VAEEncoder2DWeights
    # Stage 2: Proprio + Text Embeddings + Video Expert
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
    video_layers: List[VideoLayerWeights]
    # Stage 3: Action Expert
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

    def precompute_action_step_mod(
        self,
        num_steps: int,
        sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute ActionDiT AdaLN modulations and Euler deltas for runtime ``(num_steps, sigma_shift)``.

        Returns:
          - ``step_mod``: ``[num_steps, 30, 6, 1024]`` fp32 with order
            ``[1 + scale_msa, shift_msa, gate_msa, 1 + scale_mlp, shift_mlp, gate_mlp]``
          - ``deltas``:   ``[num_steps]`` fp32 (negative step sizes ``sigma_next - sigma``)
        """
        timesteps, deltas = compute_flow_schedule(num_steps, sigma_shift)
        out = torch.zeros(num_steps, C.A_LAYERS, 6, C.A_HIDDEN, dtype=torch.float32)

        for s in range(num_steps):
            t_emb = sinusoidal_embedding_1d(C.A_FREQ_DIM, timesteps[s : s + 1]).to(torch.bfloat16)
            t = F.linear(F.silu(F.linear(t_emb, self.a_time0_w, self.a_time0_b)), self.a_time2_w, self.a_time2_b)
            t_mod = F.linear(F.silu(t), self.a_tproj_w, self.a_tproj_b).view(6, C.A_HIDDEN)  # bf16
            for l, lay in enumerate(self.action_layers):
                m = (lay.modulation + t_mod).float()  # [6, 1024] = [sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp]
                out[s, l, 0] = 1.0 + m[1]  # 1 + scale_msa
                out[s, l, 1] = m[0]        # shift_msa
                out[s, l, 2] = m[2]        # gate_msa
                out[s, l, 3] = 1.0 + m[4]  # 1 + scale_mlp
                out[s, l, 4] = m[3]        # shift_mlp
                out[s, l, 5] = m[5]        # gate_mlp
        return out, deltas


def _load_vae_encoder_2d(vae_dir: str, patch_emb_w: torch.Tensor, patch_emb_b: torch.Tensor) -> VAEEncoder2DWeights:
    vpath = Path(vae_dir) / "vae"
    cfg = json.loads((vpath / "config.json").read_text())
    latents_mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32)  # [48]
    latents_std = torch.tensor(cfg["latents_std"], dtype=torch.float32)    # [48]

    sf_path = vpath / "diffusion_pytorch_model.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def get(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        def get_conv3d_2d(k: str) -> torch.Tensor:
            w = get(k)  # [Cout, Cin, Kt, 3, 3]
            return w[:, :, -1, :, :].contiguous()

        def load_res(prefix: str) -> VAEResBlockWeights:
            sw_k = f"{prefix}.conv_shortcut.weight"
            if sw_k in keys:
                sw = get(sw_k)[:, :, 0, 0, 0].contiguous()
                sb = get(f"{prefix}.conv_shortcut.bias")
            else:
                sw, sb = None, None
            return VAEResBlockWeights(
                norm1_g=get(f"{prefix}.norm1.gamma").reshape(-1),
                conv1_w=get_conv3d_2d(f"{prefix}.conv1.weight"),
                conv1_b=get(f"{prefix}.conv1.bias"),
                norm2_g=get(f"{prefix}.norm2.gamma").reshape(-1),
                conv2_w=get_conv3d_2d(f"{prefix}.conv2.weight"),
                conv2_b=get(f"{prefix}.conv2.bias"),
                short_w=sw,
                short_b=sb,
            )

        # conv_in: [160, 12, 3, 3] -> pad Cin 12->32
        cin_raw = get_conv3d_2d("encoder.conv_in.weight")
        conv_in_w = torch.zeros(160, 32, 3, 3, dtype=torch.bfloat16)
        conv_in_w[:, :12, :, :] = cin_raw
        conv_in_b = get("encoder.conv_in.bias")

        # 4 down_blocks matching vae/config.json: dims [160, 160, 320, 640, 640], temperal=[F, T, T]
        down_specs = [
            (0, 160, 160, 1, 2, True),
            (1, 160, 320, 2, 2, True),
            (2, 320, 640, 2, 2, True),
            (3, 640, 640, 1, 1, False),
        ]
        down_blocks: List[VAEDownBlockWeights] = []
        for idx, ind, outd, ft, fs, has_down in down_specs:
            pfx = f"encoder.down_blocks.{idx}"
            resnets = [load_res(f"{pfx}.resnets.{r}") for r in range(2)]
            if has_down:
                dw = get(f"{pfx}.downsampler.resample.1.weight")  # [outd, outd, 3, 3]
                db = get(f"{pfx}.downsampler.resample.1.bias")
            else:
                dw, db = None, None
            down_blocks.append(VAEDownBlockWeights(ind, outd, ft, fs, resnets, dw, db))

        # mid_block
        mid_res0 = load_res("encoder.mid_block.resnets.0")
        mid_attn_norm_g = get("encoder.mid_block.attentions.0.norm.gamma").reshape(-1)
        qkv_w_raw = get("encoder.mid_block.attentions.0.to_qkv.weight")[:, :, 0, 0].float()  # [1920, 640]
        qkv_b_raw = get("encoder.mid_block.attentions.0.to_qkv.bias").float()
        # Fold 1/sqrt(640) into Q projection
        inv_sqrt_640 = 1.0 / math.sqrt(640.0)
        qkv_w_raw[:640] *= inv_sqrt_640
        qkv_b_raw[:640] *= inv_sqrt_640
        mid_attn_qkv_w = qkv_w_raw.t().contiguous().to(torch.bfloat16)  # [640, 1920]
        mid_attn_qkv_b = qkv_b_raw.to(torch.bfloat16)
        mid_attn_proj_w = get("encoder.mid_block.attentions.0.proj.weight")[:, :, 0, 0].t().contiguous()  # [640, 640]
        mid_attn_proj_b = get("encoder.mid_block.attentions.0.proj.bias")
        mid_res1 = load_res("encoder.mid_block.resnets.1")

        norm_out_g = get("encoder.norm_out.gamma").reshape(-1)
        conv_out_w = get_conv3d_2d("encoder.conv_out.weight")  # [96, 640, 3, 3]
        conv_out_b = get("encoder.conv_out.bias")

        # Fused quant_conv(96->48) + (mu - mean)/std + patch_embedding(48, 1, 2, 2 -> 3072)
        q_w = get("quant_conv.weight")[:48, :, 0, 0, 0].float()  # [48, 96]
        q_b = get("quant_conv.bias")[:48].float()               # [48]
        A = q_w / latents_std[:, None]                          # [48, 96]
        b_z = (q_b - latents_mean) / latents_std                # [48]

        pw = patch_emb_w.float()  # [3072, 48, 1, 2, 2]
        pb = patch_emb_b.float()  # [3072]
        # Stack order of 4 pixels in a 2x2 patch: (dy=0,dx=0), (dy=0,dx=1), (dy=1,dx=0), (dy=1,dx=1)
        fused_blocks = []
        fused_b = pb.clone()
        for dy in (0, 1):
            for dx in (0, 1):
                w_sub = pw[:, :, 0, dy, dx]  # [3072, 48]
                fused_blocks.append((w_sub @ A).t())  # [96, 3072]
                fused_b = fused_b + (w_sub @ b_z)
        fused_patch_w = torch.cat(fused_blocks, dim=0).contiguous().to(torch.bfloat16)  # [384, 3072]
        fused_patch_b = fused_b.to(torch.bfloat16)

    return VAEEncoder2DWeights(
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


def load_fastwam_weights(
    repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
    *,
    vae_repo_or_dir: str = C.WAN22_DIFFUSERS_REPO,
) -> FastWAMFoldedWeights:
    """Load and algebraically fold all FastWAM + Wan2.2 VAE weights into anonymous host RAM."""
    snap_dir = resolve_snapshot(repo_or_dir)
    vae_dir = resolve_snapshot(vae_repo_or_dir, allow_patterns=["vae/*"])
    snap = Path(snap_dir)
    cfg = json.loads((snap / "config.json").read_text())
    toggle_dims = tuple(int(d) for d in cfg.get("toggle_action_dimensions", [-1]))

    # Load preprocessor/postprocessor MIN_MAX stats
    pre_sf = snap / "policy_preprocessor_step_3_normalizer_processor.safetensors"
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

        def blk_key(expert: str, layer: int, rest: str) -> str:
            k_leg = f"model.mot.mixtures.{expert}.blocks.{layer}.{rest}"
            if k_leg in keys:
                return k_leg
            return f"model.mot.layers.{layer}.blocks.{expert}.{rest}"

        # Stage 1 fused patch embedding
        patch_w = get("model.mot.mixtures.video.patch_embedding.weight")
        patch_b = get("model.mot.mixtures.video.patch_embedding.bias")
        vae = _load_vae_encoder_2d(vae_dir, patch_w, patch_b)

        # Proprio + text embeddings
        pw_raw = get("model.proprio_encoder.weight")  # [4096, 8]
        proprio_w = torch.zeros(32, C.TEXT_DIM, dtype=torch.bfloat16)
        proprio_w[: C.PROPRIO_DIM, :] = pw_raw.t()
        proprio_b = get("model.proprio_encoder.bias")

        v_text0_w = get("model.mot.mixtures.video.text_embedding.0.weight").t().contiguous()
        v_text0_b = get("model.mot.mixtures.video.text_embedding.0.bias")
        v_text2_w = get("model.mot.mixtures.video.text_embedding.2.weight").t().contiguous()
        v_text2_b = get("model.mot.mixtures.video.text_embedding.2.bias")

        a_text0_w = get("model.mot.mixtures.action.text_embedding.0.weight").t().contiguous()
        a_text0_b = get("model.mot.mixtures.action.text_embedding.0.bias")
        a_text2_w = get("model.mot.mixtures.action.text_embedding.2.weight").t().contiguous()
        a_text2_b = get("model.mot.mixtures.action.text_embedding.2.bias")

        # Video t=0 modulation (fp32 autocast matching CUDA reference, then bf16->fp32)
        vt0_w = get("model.mot.mixtures.video.time_embedding.0.weight").float()
        vt0_b = get("model.mot.mixtures.video.time_embedding.0.bias").float()
        vt2_w = get("model.mot.mixtures.video.time_embedding.2.weight").float()
        vt2_b = get("model.mot.mixtures.video.time_embedding.2.bias").float()
        vtp_w = get("model.mot.mixtures.video.time_projection.1.weight").float()
        vtp_b = get("model.mot.mixtures.video.time_projection.1.bias").float()
        t0_emb = sinusoidal_embedding_1d(C.V_FREQ_DIM, torch.zeros(1)).float()
        t0_h = F.linear(F.silu(F.linear(t0_emb, vt0_w, vt0_b)), vt2_w, vt2_b)
        v_tmod0 = F.linear(F.silu(t0_h), vtp_w, vtp_b).view(6, C.V_HIDDEN).to(torch.bfloat16)

        # Video 30 layers (layers 0..28 full; layer 29 K/V only!)
        video_layers: List[VideoLayerWeights] = []
        for l in range(C.V_LAYERS):
            bk = lambda r: blk_key("video", l, r)
            bm = get(bk("modulation"))[0]  # [6, 3072] bf16
            m = (bm + v_tmod0).float()
            mod_t0 = torch.stack([1.0 + m[1], m[0], m[2], 1.0 + m[4], m[3], m[5]], dim=0)  # [6, 3072]

            sa_k_w = get(bk("self_attn.k.weight"))[perm].t().contiguous()
            sa_k_b = get(bk("self_attn.k.bias"))[perm].contiguous()
            sa_v_w = get(bk("self_attn.v.weight")).t().contiguous()
            sa_v_b = get(bk("self_attn.v.bias"))
            sa_norm_k_w = get(bk("self_attn.norm_k.weight"))[perm].contiguous()

            if l < C.V_LAYERS - 1:
                sa_q_w = get(bk("self_attn.q.weight"))[perm].t().contiguous()
                sa_q_b = get(bk("self_attn.q.bias"))[perm].contiguous()
                sa_norm_q_w = (get(bk("self_attn.norm_q.weight"))[perm].float() * INV_SQRT_HD).to(torch.bfloat16)
                sa_o_w = get(bk("self_attn.o.weight")).t().contiguous()
                sa_o_b = get(bk("self_attn.o.bias"))
                norm3_w = get(bk("norm3.weight"))
                norm3_b = get(bk("norm3.bias"))
                ca_q_w = get(bk("cross_attn.q.weight")).t().contiguous()
                ca_q_b = get(bk("cross_attn.q.bias"))
                ca_k_w = get(bk("cross_attn.k.weight")).t().contiguous()
                ca_k_b = get(bk("cross_attn.k.bias"))
                ca_v_w = get(bk("cross_attn.v.weight")).t().contiguous()
                ca_v_b = get(bk("cross_attn.v.bias"))
                ca_norm_q_w = (get(bk("cross_attn.norm_q.weight")).float() * INV_SQRT_HD).to(torch.bfloat16)
                ca_norm_k_w = get(bk("cross_attn.norm_k.weight"))
                ca_o_w = get(bk("cross_attn.o.weight")).t().contiguous()
                ca_o_b = get(bk("cross_attn.o.bias"))
                ffn0_w = get(bk("ffn.0.weight")).t().contiguous()
                ffn0_b = get(bk("ffn.0.bias"))
                ffn2_w = get(bk("ffn.2.weight")).t().contiguous()
                ffn2_b = get(bk("ffn.2.bias"))
            else:
                sa_q_w = sa_q_b = sa_norm_q_w = sa_o_w = sa_o_b = None
                norm3_w = norm3_b = ca_q_w = ca_q_b = ca_k_w = ca_k_b = ca_v_w = ca_v_b = None
                ca_norm_q_w = ca_norm_k_w = ca_o_w = ca_o_b = ffn0_w = ffn0_b = ffn2_w = ffn2_b = None

            video_layers.append(
                VideoLayerWeights(
                    mod_t0=mod_t0,
                    sa_q_w=sa_q_w, sa_q_b=sa_q_b, sa_k_w=sa_k_w, sa_k_b=sa_k_b,
                    sa_v_w=sa_v_w, sa_v_b=sa_v_b, sa_norm_q_w=sa_norm_q_w, sa_norm_k_w=sa_norm_k_w,
                    sa_o_w=sa_o_w, sa_o_b=sa_o_b, norm3_w=norm3_w, norm3_b=norm3_b,
                    ca_q_w=ca_q_w, ca_q_b=ca_q_b, ca_k_w=ca_k_w, ca_k_b=ca_k_b,
                    ca_v_w=ca_v_w, ca_v_b=ca_v_b, ca_norm_q_w=ca_norm_q_w, ca_norm_k_w=ca_norm_k_w,
                    ca_o_w=ca_o_w, ca_o_b=ca_o_b, ffn0_w=ffn0_w, ffn0_b=ffn0_b,
                    ffn2_w=ffn2_w, ffn2_b=ffn2_b,
                )
            )

        # Action Expert encoder, head, time MLP, and 30 layers
        a_enc_raw = get("model.mot.mixtures.action.action_encoder.weight")  # [1024, 7]
        a_enc_w = torch.zeros(32, C.A_HIDDEN, dtype=torch.bfloat16)
        a_enc_w[: C.ACTION_DIM, :] = a_enc_raw.t()
        a_enc_b = get("model.mot.mixtures.action.action_encoder.bias")

        a_head_raw = get("model.mot.mixtures.action.head.weight")  # [7, 1024]
        a_head_w = torch.zeros(C.A_HIDDEN, 32, dtype=torch.bfloat16)
        a_head_w[:, : C.ACTION_DIM] = a_head_raw.t()
        a_head_b = torch.zeros(32, dtype=torch.bfloat16)
        a_head_b[: C.ACTION_DIM] = get("model.mot.mixtures.action.head.bias")

        a_time0_w = get("model.mot.mixtures.action.time_embedding.0.weight")
        a_time0_b = get("model.mot.mixtures.action.time_embedding.0.bias")
        a_time2_w = get("model.mot.mixtures.action.time_embedding.2.weight")
        a_time2_b = get("model.mot.mixtures.action.time_embedding.2.bias")
        a_tproj_w = get("model.mot.mixtures.action.time_projection.1.weight")
        a_tproj_b = get("model.mot.mixtures.action.time_projection.1.bias")

        action_layers: List[ActionLayerWeights] = []
        for l in range(C.A_LAYERS):
            bk = lambda r: blk_key("action", l, r)
            action_layers.append(
                ActionLayerWeights(
                    modulation=get(bk("modulation"))[0],
                    sa_q_w=get(bk("self_attn.q.weight"))[perm].t().contiguous(),
                    sa_q_b=get(bk("self_attn.q.bias"))[perm].contiguous(),
                    sa_k_w=get(bk("self_attn.k.weight"))[perm].t().contiguous(),
                    sa_k_b=get(bk("self_attn.k.bias"))[perm].contiguous(),
                    sa_v_w=get(bk("self_attn.v.weight")).t().contiguous(),
                    sa_v_b=get(bk("self_attn.v.bias")),
                    sa_norm_q_w=(get(bk("self_attn.norm_q.weight"))[perm].float() * INV_SQRT_HD).to(torch.bfloat16),
                    sa_norm_k_w=get(bk("self_attn.norm_k.weight"))[perm].contiguous(),
                    sa_o_w=get(bk("self_attn.o.weight")).t().contiguous(),
                    sa_o_b=get(bk("self_attn.o.bias")),
                    norm3_w=get(bk("norm3.weight")),
                    norm3_b=get(bk("norm3.bias")),
                    ca_q_w=get(bk("cross_attn.q.weight")).t().contiguous(),
                    ca_q_b=get(bk("cross_attn.q.bias")),
                    ca_k_w=get(bk("cross_attn.k.weight")).t().contiguous(),
                    ca_k_b=get(bk("cross_attn.k.bias")),
                    ca_v_w=get(bk("cross_attn.v.weight")).t().contiguous(),
                    ca_v_b=get(bk("cross_attn.v.bias")),
                    ca_norm_q_w=(get(bk("cross_attn.norm_q.weight")).float() * INV_SQRT_HD).to(torch.bfloat16),
                    ca_norm_k_w=get(bk("cross_attn.norm_k.weight")),
                    ca_o_w=get(bk("cross_attn.o.weight")).t().contiguous(),
                    ca_o_b=get(bk("cross_attn.o.bias")),
                    ffn0_w=get(bk("ffn.0.weight")).t().contiguous(),
                    ffn0_b=get(bk("ffn.0.bias")),
                    ffn2_w=get(bk("ffn.2.weight")).t().contiguous(),
                    ffn2_b=get(bk("ffn.2.bias")),
                )
            )

    return FastWAMFoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap_dir,
        vae_dir=vae_dir,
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
