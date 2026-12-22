"""LingBot-VA checkpoint loader, exact algebraic folding, 8-bank bfp8 packing, & frozen Wan2.2 VAE/UMT5 helpers.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of the
file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` file mmap.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from . import config as C


def w_tiles(w_kn: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Kt, Nt, 32, 32]``."""
    k, n = w_kn.shape
    assert k % TILE == 0 and n % TILE == 0, (k, n)
    return w_kn.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3).contiguous()


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    """``[N]`` -> ``[Nt, 32, 32]`` (each row of tile j equals ``v[32j:32j+32]``)."""
    n = v.numel()
    assert n % TILE == 0, n
    return v.reshape(n // TILE, 1, TILE).expand(-1, TILE, TILE).contiguous()


def pack_kblock_regions(
    regions: Sequence[List[torch.Tensor]],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack direct per-item ``[PC, 32, 32]`` tile blocks across 8 Blackhole DRAM banks.

    Output shape: ``[8, T_per_bank, 32, 32]`` where item ``g`` in region ``r`` sits at
    ``bank = g % 8``, ``slot = g // 8`` inside region ``r``.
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


def _sinusoidal_timesteps_proj(
    timesteps: torch.Tensor,
    num_channels: int = C.FREQ_DIM,
) -> torch.Tensor:
    """Exact match to ``diffusers.models.embeddings.Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)``."""
    half_dim = num_channels // 2
    exponent = -math.log(10000.0) * torch.arange(0, half_dim, dtype=torch.float32) / float(half_dim)
    emb = torch.exp(exponent)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    # flip_sin_to_cos=True -> [cos, sin]
    emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    return emb


@dataclass
class WanLayerWeights:
    """Folded Wan2.2-5B DiT layer weights (kept as bf16 on host to save RAM; folded in fp32!)."""

    # Self-attention (attn1): Q & K columns permuted [even(64) | odd(64)] per head!
    w_q1: torch.Tensor  # [3072, 3072] bf16
    b_q1: torch.Tensor  # [3072] bf16
    w_k1: torch.Tensor  # [3072, 3072] bf16
    b_k1: torch.Tensor  # [3072] bf16
    w_v1: torch.Tensor  # [3072, 3072] bf16
    b_v1: torch.Tensor  # [3072] bf16
    w_norm_q1_scaled: torch.Tensor  # [3072] bf16 (permuted [even|odd], * 1/sqrt(128))
    w_norm_k1: torch.Tensor  # [3072] bf16 (permuted [even|odd])
    w_o1: torch.Tensor  # [3072, 3072] bf16
    b_o1: torch.Tensor  # [3072] bf16

    # Cross-attention (attn2): norm2 weight & bias folded into w_q2_folded & b_q2_folded!
    w_q2_folded: torch.Tensor  # [3072, 3072] bf16
    b_q2_folded: torch.Tensor  # [3072] bf16
    w_norm_q2_scaled: torch.Tensor  # [3072] bf16 (* 1/sqrt(128))
    w_o2: torch.Tensor  # [3072, 3072] bf16
    b_o2: torch.Tensor  # [3072] bf16

    # Cross-attention K/V projection (kept on host for once-per-prompt K_text / V_text precomputation!)
    w_k2: torch.Tensor  # [3072, 3072] bf16 (original [out, in] for F.linear)
    b_k2: torch.Tensor  # [3072] bf16
    w_norm_k2: torch.Tensor  # [3072] bf16
    w_v2: torch.Tensor  # [3072, 3072] bf16 (original [out, in] for F.linear)
    b_v2: torch.Tensor  # [3072] bf16

    # FFN (2-layer GELU-tanh MLP)
    w_ff1: torch.Tensor  # [3072, 14336] bf16
    b_ff1: torch.Tensor  # [14336] bf16
    w_ff2: torch.Tensor  # [14336, 3072] bf16
    b_ff2: torch.Tensor  # [3072] bf16

    # Per-layer AdaLN scale_shift_table [6, 3072] fp32
    scale_shift_table: torch.Tensor


@dataclass
class TimeEmbedderWeights:
    """Host-side condition_embedder (video or action) weights for instant MOD_TAB precomputation."""

    w_t1: torch.Tensor  # [3072, 256] bf16
    b_t1: torch.Tensor  # [3072] bf16
    w_t2: torch.Tensor  # [3072, 3072] bf16
    b_t2: torch.Tensor  # [3072] bf16
    w_tp: torch.Tensor  # [18432, 3072] bf16
    b_tp: torch.Tensor  # [18432] bf16

    @torch.no_grad()
    def forward(self, timesteps_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(temb [S, 3072] fp32, timestep_proj [S, 6, 3072] fp32)`` matching ``WanTimeTextImageEmbedding``."""
        tp = _sinusoidal_timesteps_proj(timesteps_1d, C.FREQ_DIM).to(torch.bfloat16)
        h = F.silu(F.linear(tp, self.w_t1, self.b_t1))
        temb = F.linear(h, self.w_t2, self.b_t2)  # bf16
        tproj = F.linear(F.silu(temb), self.w_tp, self.b_tp)  # bf16 [S, 18432]
        return temb.float(), tproj.float().reshape(-1, 6, C.HIDDEN_DIM)


@dataclass
class LingBotVAFoldedWeights:
    """All LingBot-VA weights loaded, cloned out of mmap, and algebraically folded."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    wan_pretrained_path: str
    image_hflip: bool
    used_action_channel_ids: Tuple[int, ...]
    # Input / output projections (all stored as [K, N] bf16)
    w_patch_emb: torch.Tensor  # [192, 3072]
    b_patch_emb: torch.Tensor  # [3072]
    w_action_emb: torch.Tensor  # [32, 3072] (unused channels zeroed)
    b_action_emb: torch.Tensor  # [3072]
    w_proj_out: torch.Tensor  # [3072, 192]
    b_proj_out: torch.Tensor  # [192]
    w_action_proj_out: torch.Tensor  # [3072, 32]
    b_action_proj_out: torch.Tensor  # [32]
    out_scale_shift_table: torch.Tensor  # [2, 3072] fp32
    # Text embedder (host-side, runs once per prompt!)
    w_txt1: torch.Tensor  # [3072, 4096] bf16
    b_txt1: torch.Tensor  # [3072] bf16
    w_txt2: torch.Tensor  # [3072, 3072] bf16
    b_txt2: torch.Tensor  # [3072] bf16
    # Time embedders (video & action)
    time_vid: TimeEmbedderWeights
    time_act: TimeEmbedderWeights
    # 30 Wan DiT layers
    layers: List[WanLayerWeights]
    # Postprocessor quantile stats
    action_q01: Optional[torch.Tensor] = None
    action_q99: Optional[torch.Tensor] = None

    @torch.no_grad()
    def precompute_mod_table_packed(
        self,
        timesteps_1d: torch.Tensor,
        *,
        action_mode: bool,
    ) -> torch.Tensor:
        """Build compact 1-tile-per-(step, layer, col_tile) modulation table ``[S, 31, 96, 32, 32]`` bf16.

        For each layer ``l in 0..29`` and col tile ``n in 0..95``, the single ``[32, 32]`` tile packs:
          - Rows ``0..5``: ``[shift_msa, 1+scale_msa, gate_msa, c_shift_msa, 1+c_scale_msa, c_gate_msa]`` at ``t = t_s``
          - Rows ``6..11``: the exact same 6 vectors at ``t = 0.0`` (for ``is_first_chunk`` frame-0 conditioning!)
        For final layer index ``30``:
          - Rows ``0..1``: ``[shift_out, 1+scale_out]`` at ``t = t_s``
          - Rows ``6..7``: ``[shift_out, 1+scale_out]`` at ``t = 0.0``
        """
        te = self.time_act if action_mode else self.time_vid
        s_cnt = int(timesteps_1d.numel())
        t_all = torch.cat([timesteps_1d.float().reshape(-1), torch.zeros(1, dtype=torch.float32)], dim=0)
        temb_all, tproj_all = te.forward(t_all)  # [S+1, 3072], [S+1, 6, 3072]
        temb_s, temb_0 = temb_all[:s_cnt], temb_all[s_cnt]  # [S, 3072], [3072]
        tp_s, tp_0 = tproj_all[:s_cnt], tproj_all[s_cnt]  # [S, 6, 3072], [6, 3072]

        out = torch.zeros(s_cnt, C.NUM_LAYERS + 1, C.D_T, TILE, TILE, dtype=torch.bfloat16)
        for l, lay in enumerate(self.layers):
            sst = lay.scale_shift_table  # [6, 3072] fp32
            m_s = sst[None, :, :] + tp_s  # [S, 6, 3072]
            m_s[:, 1, :] += 1.0  # 1 + scale_msa
            m_s[:, 4, :] += 1.0  # 1 + c_scale_msa
            m_0 = sst + tp_0  # [6, 3072]
            m_0[1, :] += 1.0
            m_0[4, :] += 1.0
            # Reshape [S, 6, 96, 32] -> [S, 96, 6, 32]
            out[:, l, :, 0:6, :] = m_s.reshape(s_cnt, 6, C.D_T, TILE).permute(0, 2, 1, 3).to(torch.bfloat16)
            out[:, l, :, 6:12, :] = m_0.reshape(6, C.D_T, TILE).permute(1, 0, 2)[None].to(torch.bfloat16)

        # Final output norm (layer index 30): [2, 3072] = [shift, scale]
        osst = self.out_scale_shift_table  # [2, 3072]
        o_s = osst[None, :, :] + temb_s[:, None, :]  # [S, 2, 3072]
        o_s[:, 1, :] += 1.0  # 1 + scale_out
        o_0 = osst + temb_0[None, :]  # [2, 3072]
        o_0[1, :] += 1.0
        out[:, C.NUM_LAYERS, :, 0:2, :] = o_s.reshape(s_cnt, 2, C.D_T, TILE).permute(0, 2, 1, 3).to(torch.bfloat16)
        out[:, C.NUM_LAYERS, :, 6:8, :] = o_0.reshape(2, C.D_T, TILE).permute(1, 0, 2)[None].to(torch.bfloat16)
        return out.contiguous()

    @torch.no_grad()
    def precompute_text_kv(
        self,
        prompt_emb: torch.Tensor,
        seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute exact pad-collapsed cross-attention ``(K_text, V_text, txt_mask)`` for ONE prompt stream.

        ``prompt_emb``: ``[1, 512, 4096]`` bf16 from UMT5-XXL with exact zeros at indices ``>= seq_len``.
        Returns:
          - ``K_text``: ``[30, 24, 64, 128]`` bf16 (head-first! ``TXT_KV_TILES=2`` tiles per head)
          - ``V_text``: ``[30, 24, 64, 128]`` bf16
          - ``txt_mask``: ``[32, 64]`` bf16 (``0.0`` on valid ``0..L-1``, ``log(512 - L)`` on slot ``L``, ``-1e4`` on rest)
        """
        l_valid = min(int(seq_len), C.TXT_KV_SLOTS - 1)  # up to 63 real tokens + 1 collapsed pad slot
        n_pad = max(0, C.MAX_TXT_LEN - l_valid)
        # Only need first l_valid tokens + 1 zero pad token (all n_pad tail tokens are identical!)
        if n_pad > 0:
            emb_small = torch.cat(
                [prompt_emb[0, :l_valid].to(torch.bfloat16), torch.zeros(1, C.TEXT_DIM, dtype=torch.bfloat16)], dim=0
            )
            n_keep = l_valid + 1
        else:
            emb_small = prompt_emb[0, : C.TXT_KV_SLOTS].to(torch.bfloat16)
            n_keep = C.TXT_KV_SLOTS

        # PixArtAlphaTextProjection: linear_1 -> gelu_tanh -> linear_2
        h = F.gelu(F.linear(emb_small, self.w_txt1, self.b_txt1), approximate="tanh")
        enc = F.linear(h, self.w_txt2, self.b_txt2)  # [n_keep, 3072] bf16

        k_all = torch.zeros(C.NUM_LAYERS, C.NUM_HEADS, C.TXT_KV_SLOTS, C.HEAD_DIM, dtype=torch.bfloat16)
        v_all = torch.zeros(C.NUM_LAYERS, C.NUM_HEADS, C.TXT_KV_SLOTS, C.HEAD_DIM, dtype=torch.bfloat16)

        for l, lay in enumerate(self.layers):
            k_raw = F.linear(enc, lay.w_k2, lay.b_k2)  # [n_keep, 3072] bf16
            # Full-width RMSNorm(3072, eps=1e-6)
            kf = k_raw.float()
            rstd = torch.rsqrt((kf * kf).mean(dim=-1, keepdim=True) + C.LN_EPS)
            k_norm = (kf * rstd * lay.w_norm_k2.float()).to(torch.bfloat16)
            v_raw = F.linear(enc, lay.w_v2, lay.b_v2)  # [n_keep, 3072] bf16

            k_all[l, :, :n_keep, :] = k_norm.reshape(n_keep, C.NUM_HEADS, C.HEAD_DIM).permute(1, 0, 2)
            v_all[l, :, :n_keep, :] = v_raw.reshape(n_keep, C.NUM_HEADS, C.HEAD_DIM).permute(1, 0, 2)

        mask = torch.full((TILE, C.TXT_KV_SLOTS), C.MASK_NEG, dtype=torch.float32)
        mask[:, :l_valid] = 0.0
        if n_pad > 0:
            mask[:, l_valid] = math.log(float(n_pad))
        return k_all.contiguous(), v_all.contiguous(), mask.to(torch.bfloat16).contiguous()


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_or_dir, local_files_only=True)
    except Exception:
        return snapshot_download(repo_or_dir)


def resolve_frozen_wan_path(wan_pretrained_path: str) -> str:
    """Resolve frozen Wan2.2 VAE/UMT5/tokenizer path, preferring local cached ``Wan-AI/Wan2.2-TI2V-5B-Diffusers``
    (bit-for-bit identical SHA256 to ``robbyant/lingbot-va-*`` frozen sub-folders) when already cached!
    """
    p = Path(wan_pretrained_path)
    if p.is_dir() and (p / "vae").is_dir() and (p / "text_encoder").is_dir():
        return str(p)
    from huggingface_hub import snapshot_download

    # Check if Wan-AI/Wan2.2-TI2V-5B-Diffusers frozen sub-folders are already cached locally (zero network download!)
    frozen_pats = ["vae/*", "text_encoder/*", "tokenizer/*"]
    try:
        local_wan = snapshot_download(
            C.WAN22_DIFFUSERS_REPO, allow_patterns=frozen_pats, local_files_only=True
        )
        lp = Path(local_wan)
        if (lp / "vae").is_dir() and (lp / "text_encoder").is_dir() and (lp / "tokenizer").is_dir():
            return local_wan
    except Exception:
        pass
    # Otherwise check if requested repo is cached locally or download frozen sub-folders
    try:
        return snapshot_download(
            wan_pretrained_path,
            allow_patterns=frozen_pats,
        )
    except Exception:
        return snapshot_download(
            C.WAN22_DIFFUSERS_REPO,
            allow_patterns=frozen_pats,
        )


def load_lingbot_va_weights(repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO) -> LingBotVAFoldedWeights:
    """Load, clone out of mmap, and algebraically fold all 30-layer LingBot-VA DiT weights."""
    snap = resolve_snapshot(repo_or_dir)
    snap_path = Path(snap)
    cfg = json.loads((snap_path / "config.json").read_text())

    # Postprocessor QUANTILES unnormalization stats
    action_q01 = action_q99 = None
    pp_file = snap_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if pp_file.exists():
        with safe_open(str(pp_file), framework="pt") as f:
            keys = set(f.keys())
            if "action.q01" in keys:
                action_q01 = f.get_tensor("action.q01").float().clone()
                action_q99 = f.get_tensor("action.q99").float().clone()

    used_ids = tuple(int(i) for i in cfg.get("used_action_channel_ids", list(C.USED_ACTION_CHANNEL_IDS)))
    image_hflip = bool(cfg.get("image_hflip", True))
    wan_path = str(cfg.get("wan_pretrained_path", C.WAN22_DIFFUSERS_REPO))
    perm = C.eo_head_perm(C.NUM_HEADS, C.HEAD_DIM)

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(f"transformer.{k}").to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(f"transformer.{k}").to(torch.bfloat16).clone()

        # Input / output embeddings
        w_patch_emb = get_bf16("patch_embedding_mlp.weight").t().contiguous()  # [192, 3072]
        b_patch_emb = get_bf16("patch_embedding_mlp.bias")  # [3072]

        w_act_raw = get_f32("action_embedder.weight").t()  # [30, 3072]
        w_action_emb = torch.zeros(C.ACTION_DIM_PAD, C.HIDDEN_DIM, dtype=torch.float32)
        w_action_emb[: C.ACTION_DIM, :] = w_act_raw
        # Zero unused action channels (exact match to action_mask!)
        unused = [i for i in range(C.ACTION_DIM_PAD) if i not in used_ids]
        w_action_emb[unused, :] = 0.0
        w_action_emb = w_action_emb.to(torch.bfloat16).contiguous()
        b_action_emb = get_bf16("action_embedder.bias")

        # Note: WanTransformer3DModel.proj_out outputs channels in (p_t=1, p_h=2, p_w=2, c=48) order,
        # whereas patch_embedding_mlp takes (c=48, p_t=1, p_h=2, p_w=2) order! Permute proj_out columns
        # at load time so v_pred has the EXACT same (48, 4) layout as x_cur for in-place Euler updates!
        proj_out_perm = torch.arange(C.PATCH_DIM).reshape(4, C.OUT_CHANNELS).t().reshape(-1)
        w_proj_out = get_bf16("proj_out.weight")[proj_out_perm, :].t().contiguous()  # [3072, 192]
        b_proj_out = get_bf16("proj_out.bias")[proj_out_perm].contiguous()  # [192]

        w_ao_raw = get_bf16("action_proj_out.weight").t()  # [3072, 30]
        w_action_proj_out = torch.zeros(C.HIDDEN_DIM, C.ACTION_DIM_PAD, dtype=torch.bfloat16)
        w_action_proj_out[:, : C.ACTION_DIM] = w_ao_raw
        b_ao_raw = get_bf16("action_proj_out.bias")
        b_action_proj_out = torch.zeros(C.ACTION_DIM_PAD, dtype=torch.bfloat16)
        b_action_proj_out[: C.ACTION_DIM] = b_ao_raw

        out_scale_shift_table = get_f32("scale_shift_table").squeeze(0).contiguous()  # [2, 3072]

        # Text embedder (shared condition_embedder.text_embedder)
        w_txt1 = get_bf16("condition_embedder.text_embedder.linear_1.weight")
        b_txt1 = get_bf16("condition_embedder.text_embedder.linear_1.bias")
        w_txt2 = get_bf16("condition_embedder.text_embedder.linear_2.weight")
        b_txt2 = get_bf16("condition_embedder.text_embedder.linear_2.bias")

        def load_time(prefix: str) -> TimeEmbedderWeights:
            return TimeEmbedderWeights(
                w_t1=get_bf16(f"{prefix}.time_embedder.linear_1.weight"),
                b_t1=get_bf16(f"{prefix}.time_embedder.linear_1.bias"),
                w_t2=get_bf16(f"{prefix}.time_embedder.linear_2.weight"),
                b_t2=get_bf16(f"{prefix}.time_embedder.linear_2.bias"),
                w_tp=get_bf16(f"{prefix}.time_proj.weight"),
                b_tp=get_bf16(f"{prefix}.time_proj.bias"),
            )

        time_vid = load_time("condition_embedder")
        time_act = load_time("condition_embedder_action")

        layers: List[WanLayerWeights] = []
        for l in range(C.NUM_LAYERS):
            bp = f"blocks.{l}"
            # Self-attention (attn1): permute Q & K output channels into [even(64) | odd(64)] per head!
            w_q1 = get_bf16(f"{bp}.attn1.to_q.weight")[perm, :].t().contiguous()
            b_q1 = get_bf16(f"{bp}.attn1.to_q.bias")[perm].contiguous()
            w_k1 = get_bf16(f"{bp}.attn1.to_k.weight")[perm, :].t().contiguous()
            b_k1 = get_bf16(f"{bp}.attn1.to_k.bias")[perm].contiguous()
            w_v1 = get_bf16(f"{bp}.attn1.to_v.weight").t().contiguous()
            b_v1 = get_bf16(f"{bp}.attn1.to_v.bias")
            w_norm_q1_scaled = (get_f32(f"{bp}.attn1.norm_q.weight")[perm] * C.ATTN_SCALE).to(torch.bfloat16).contiguous()
            w_norm_k1 = get_bf16(f"{bp}.attn1.norm_k.weight")[perm].contiguous()
            w_o1 = get_bf16(f"{bp}.attn1.to_out.0.weight").t().contiguous()
            b_o1 = get_bf16(f"{bp}.attn1.to_out.0.bias")

            # Cross-attention (attn2): fold norm2 affine (weight, bias) into to_q!
            g2 = get_f32(f"{bp}.norm2.weight")
            beta2 = get_f32(f"{bp}.norm2.bias")
            wq2_raw = get_f32(f"{bp}.attn2.to_q.weight").t()  # [3072, 3072]
            bq2_raw = get_f32(f"{bp}.attn2.to_q.bias")
            w_q2_folded = (wq2_raw * g2[:, None]).to(torch.bfloat16).contiguous()
            b_q2_folded = (bq2_raw + beta2 @ wq2_raw).to(torch.bfloat16).contiguous()
            w_norm_q2_scaled = (get_f32(f"{bp}.attn2.norm_q.weight") * C.ATTN_SCALE).to(torch.bfloat16).contiguous()
            w_o2 = get_bf16(f"{bp}.attn2.to_out.0.weight").t().contiguous()
            b_o2 = get_bf16(f"{bp}.attn2.to_out.0.bias")

            # Cross-attention K/V (host-side for once-per-prompt K_text, V_text)
            w_k2 = get_bf16(f"{bp}.attn2.to_k.weight")
            b_k2 = get_bf16(f"{bp}.attn2.to_k.bias")
            w_norm_k2 = get_bf16(f"{bp}.attn2.norm_k.weight")
            w_v2 = get_bf16(f"{bp}.attn2.to_v.weight")
            b_v2 = get_bf16(f"{bp}.attn2.to_v.bias")

            # FFN
            w_ff1 = get_bf16(f"{bp}.ffn.net.0.proj.weight").t().contiguous()
            b_ff1 = get_bf16(f"{bp}.ffn.net.0.proj.bias")
            w_ff2 = get_bf16(f"{bp}.ffn.net.2.weight").t().contiguous()
            b_ff2 = get_bf16(f"{bp}.ffn.net.2.bias")

            sst = get_f32(f"{bp}.scale_shift_table").squeeze(0).contiguous()  # [6, 3072]

            layers.append(
                WanLayerWeights(
                    w_q1=w_q1,
                    b_q1=b_q1,
                    w_k1=w_k1,
                    b_k1=b_k1,
                    w_v1=w_v1,
                    b_v1=b_v1,
                    w_norm_q1_scaled=w_norm_q1_scaled,
                    w_norm_k1=w_norm_k1,
                    w_o1=w_o1,
                    b_o1=b_o1,
                    w_q2_folded=w_q2_folded,
                    b_q2_folded=b_q2_folded,
                    w_norm_q2_scaled=w_norm_q2_scaled,
                    w_o2=w_o2,
                    b_o2=b_o2,
                    w_k2=w_k2,
                    b_k2=b_k2,
                    w_norm_k2=w_norm_k2,
                    w_v2=w_v2,
                    b_v2=b_v2,
                    w_ff1=w_ff1,
                    b_ff1=b_ff1,
                    w_ff2=w_ff2,
                    b_ff2=b_ff2,
                    scale_shift_table=sst,
                )
            )

    return LingBotVAFoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        wan_pretrained_path=wan_path,
        image_hflip=image_hflip,
        used_action_channel_ids=used_ids,
        w_patch_emb=w_patch_emb,
        b_patch_emb=b_patch_emb,
        w_action_emb=w_action_emb,
        b_action_emb=b_action_emb,
        w_proj_out=w_proj_out,
        b_proj_out=b_proj_out,
        w_action_proj_out=w_action_proj_out,
        b_action_proj_out=b_action_proj_out,
        out_scale_shift_table=out_scale_shift_table,
        w_txt1=w_txt1,
        b_txt1=b_txt1,
        w_txt2=w_txt2,
        b_txt2=b_txt2,
        time_vid=time_vid,
        time_act=time_act,
        layers=layers,
        action_q01=action_q01,
        action_q99=action_q99,
    )


def pack_layer_bfp8_arena(lay: WanLayerWeights) -> torch.Tensor:
    """Pack ONE Wan2.2 DiT layer into an 8-bank striped ``[8, 17664, 32, 32]`` bf16 tensor (uploaded as ``bfp8``).

    Regions (all items are ``K_BLOCK=16`` tiles = ``17,408 B`` in bfp8; every region item count divisible by 8!):
      1. ``QKV1``: ``6 * 3 * 96 = 1728`` items, ``item = (q * 3 + j) * 96 + n``
      2. ``O1``:   ``6 * 96 = 576`` items, ``item = q * 96 + n``
      3. ``Q2``:   ``6 * 96 = 576`` items, ``item = q * 96 + n``
      4. ``O2``:   ``6 * 96 = 576`` items, ``item = q * 96 + n``
      5. ``FF1``:  ``6 * 448 = 2688`` items, ``item = q * 448 + p``
      6. ``FF2``:  ``28 * 96 = 2688`` items, ``item = q * 96 + n``
    """
    pc = C.K_BLOCK

    def bank_stripe(items_t: torch.Tensor) -> torch.Tensor:
        # items_t: [N_items, pc, 32, 32], N_items % 8 == 0 -> [8, (N_items//8)*pc, 32, 32]
        n_items = items_t.shape[0]
        assert n_items % N_DRAM_BANKS == 0, n_items
        slots = n_items // N_DRAM_BANKS
        return items_t.reshape(slots, N_DRAM_BANKS, pc, TILE, TILE).permute(1, 0, 2, 3, 4).reshape(
            N_DRAM_BANKS, slots * pc, TILE, TILE
        )

    def split_kb(w_kn: torch.Tensor) -> torch.Tensor:
        wt = w_tiles(w_kn)  # [Kt, Nt, 32, 32]
        kt, nt = wt.shape[0], wt.shape[1]
        n_kb = kt // pc
        return bank_stripe(
            wt.reshape(n_kb, pc, nt, TILE, TILE).permute(0, 2, 1, 3, 4).reshape(n_kb * nt, pc, TILE, TILE)
        )

    # QKV1: item = (q * 3 + j) * 96 + n
    wt_q = w_tiles(lay.w_q1).reshape(C.N_KB_D, pc, C.D_T, TILE, TILE).permute(0, 2, 1, 3, 4)
    wt_k = w_tiles(lay.w_k1).reshape(C.N_KB_D, pc, C.D_T, TILE, TILE).permute(0, 2, 1, 3, 4)
    wt_v = w_tiles(lay.w_v1).reshape(C.N_KB_D, pc, C.D_T, TILE, TILE).permute(0, 2, 1, 3, 4)
    qkv_t = torch.stack([wt_q, wt_k, wt_v], dim=1).reshape(C.N_KB_D * 3 * C.D_T, pc, TILE, TILE)

    return torch.cat(
        [
            bank_stripe(qkv_t),
            split_kb(lay.w_o1),
            split_kb(lay.w_q2_folded),
            split_kb(lay.w_o2),
            split_kb(lay.w_ff1),
            split_kb(lay.w_ff2),
        ],
        dim=1,
    ).contiguous()


def pack_layer_vec_tiles(layers: Sequence[WanLayerWeights]) -> torch.Tensor:
    """Pack per-layer, per-owner-core ``15`` bf16 bias/norm row-broadcast tiles -> ``[30 * 96 * 15 * 32, 32]`` bf16.

    Tile index ``((l * 96 + n) * 15 + idx)``:
      0: ``b_q1``, 1: ``b_k1``, 2: ``b_v1``, 3: ``w_norm_q1_scaled``, 4: ``w_norm_k1``,
      5: ``b_o1``, 6: ``b_q2_folded``, 7: ``w_norm_q2_scaled``, 8: ``b_o2``, 9: ``b_ff2``,
      10..14: ``b_ff1[n + j*96]`` for ``j = 0..4`` (zero for ``j=4, n>=64``).
    """
    out = torch.zeros(len(layers), C.D_T, 15, TILE, TILE, dtype=torch.bfloat16)
    for l, lay in enumerate(layers):
        vecs = [
            lay.b_q1,
            lay.b_k1,
            lay.b_v1,
            lay.w_norm_q1_scaled,
            lay.w_norm_k1,
            lay.b_o1,
            lay.b_q2_folded,
            lay.w_norm_q2_scaled,
            lay.b_o2,
            lay.b_ff2,
        ]
        for idx, v in enumerate(vecs):
            out[l, :, idx] = row_bcast_tiles(v)
        bff1_t = row_bcast_tiles(lay.b_ff1)  # [448, 32, 32]
        for j in range(5):
            n_max = C.D_T if j < 4 else (C.F_T - 4 * C.D_T)  # 96 for j<4, 64 for j==4
            out[l, :n_max, 10 + j] = bff1_t[j * C.D_T : j * C.D_T + n_max]
    return out.reshape(-1, TILE).contiguous()
