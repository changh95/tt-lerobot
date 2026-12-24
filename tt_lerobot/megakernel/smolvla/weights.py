"""SmolVLA checkpoint weight loader, exact norm/scale folding, and 8-bank Blackhole arena packing.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of
the file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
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


def pad_k_n(w_kn: torch.Tensor, k_pad: int, n_pad: int) -> torch.Tensor:
    out = torch.zeros(k_pad, n_pad, dtype=w_kn.dtype)
    out[: w_kn.shape[0], : w_kn.shape[1]] = w_kn
    return out


def pad_vec(v: torch.Tensor, n_pad: int) -> torch.Tensor:
    out = torch.zeros(n_pad, dtype=v.dtype)
    out[: v.numel()] = v
    return out


@dataclass
class SigLIPLayerWeights:
    """Folded SigLIP-768 layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [768, 2304] (LN1 gamma folded; Q scaled by 1/8)
    b_qkv: torch.Tensor  # [2304] (LN1 beta @ W_qkv + b; Q scaled by 1/8)
    w_o: torch.Tensor  # [768, 768]
    b_o: torch.Tensor  # [768]
    w_fc1: torch.Tensor  # [768, 3072] (LN2 gamma folded)
    b_fc1: torch.Tensor  # [3072] (LN2 beta @ W_fc1 + b)
    w_fc2: torch.Tensor  # [3072, 768]
    b_fc2: torch.Tensor  # [768]


@dataclass
class VLMLayerWeights:
    """Folded SmolVLM2 Llama layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [960, 1600] (RMS1 w folded; Q scaled by 1/8; layout [Q(960)|K(320)|V(320)])
    w_o: torch.Tensor  # [960, 960]
    w_gu: torch.Tensor  # [960, 5120] (RMS2 w folded; layout [up(2560)|gate(2560)])
    w_down: torch.Tensor  # [2560, 960]
    # Odd layers only: Expert cross-attention K/V projections [320, 320]
    w_cross_k: Optional[torch.Tensor] = None
    w_cross_v: Optional[torch.Tensor] = None


@dataclass
class ExpertLayerWeights:
    """Folded Action Expert layer weights (``W`` stored as ``[K_pad, N_pad]`` fp32, hidden padded 720->736)."""

    is_cross: bool
    w_qkv: torch.Tensor  # even: [736, 1600] ([Q|K|V]); odd: [736, 960] ([Q])  (RMS1 folded, Q*1/8)
    w_o: torch.Tensor  # [960, 736] (cols 720..735 = 0)
    w_gu: torch.Tensor  # [736, 4096] ([up(2048)|gate(2048)], RMS2 folded)
    w_down: torch.Tensor  # [2048, 736] (cols 720..735 = 0)


@dataclass
class SmolVLAFoldedWeights:
    """All weights of SmolVLA loaded and norm-folded in anonymous host RAM."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    action_dim_raw: int
    state_dim_raw: int
    num_cameras: int
    # Vision
    w_patch: torch.Tensor  # [768, 768]
    pos_plus_b_patch: torch.Tensor  # [1024, 768]
    siglip_layers: List[SigLIPLayerWeights]
    w_conn: torch.Tensor  # [12288, 960] (PostLN gamma & sqrt(960) folded)
    b_conn: torch.Tensor  # [960] (PostLN beta & sqrt(960) folded)
    # Prefix
    embed_tokens: torch.Tensor  # [49280, 960] bf16
    w_state_2t: torch.Tensor  # [64, 960] ([W_state(32,960); b_state_row0(32,960)])
    vlm_layers: List[VLMLayerWeights]
    # Expert
    w_fused_in: torch.Tensor  # [32, 736] = (W_a @ W_action_in)^T padded
    b_in_base: torch.Tensor  # [720] = b_in @ W_a^T + b_mlp_in
    w_time_t: torch.Tensor  # [720, 720] = W_t^T (so time_emb @ w_time_t adds to b_in_base)
    w_mlp_out: torch.Tensor  # [736, 736] (cols 720..735 = 0)
    b_mlp_out: torch.Tensor  # [736] (cols 720..735 = 0)
    expert_layers: List[ExpertLayerWeights]
    w_action_out_folded: torch.Tensor  # [736, 32] (lm_expert.norm.weight folded!)
    b_action_out: torch.Tensor  # [32]
    # Normalization stats (optional; present in lerobot/smolvla_libero)
    state_mean: Optional[torch.Tensor] = None
    state_std: Optional[torch.Tensor] = None
    action_mean: Optional[torch.Tensor] = None
    action_std: Optional[torch.Tensor] = None

    def step_fused_biases(self, num_steps: int, dt: Optional[float] = None) -> torch.Tensor:
        """Compute per-step fused ``b_fused_in[s]`` of shape ``[num_steps, 736]`` fp32 for Euler schedule."""
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        out = torch.zeros(num_steps, C.E_HIDDEN_PAD, dtype=torch.float32)
        for s in range(num_steps):
            t_val = 1.0 + s * step_dt
            te = C.create_sinusoidal_time_embedding(t_val, C.E_HIDDEN_RAW)
            bf = self.b_in_base + te @ self.w_time_t
            out[s, : C.E_HIDDEN_RAW] = bf
        return out


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_or_dir)


def load_smolvla_weights(repo_or_dir: str = "lerobot/smolvla_libero") -> SmolVLAFoldedWeights:
    """Load, clone out of mmap, and algebraically fold all SmolVLA norms & projections."""
    snap = resolve_snapshot(repo_or_dir)
    cfg = json.loads((Path(snap) / "config.json").read_text())

    # Optional pre/postprocessor stats
    state_mean = state_std = action_mean = action_std = None
    pre_st_path = Path(snap) / "policy_preprocessor_step_5_normalizer_processor.safetensors"
    if pre_st_path.exists():
        with safe_open(str(pre_st_path), framework="pt") as f:
            keys = set(f.keys())
            if "observation.state.mean" in keys:
                state_mean = f.get_tensor("observation.state.mean").float().clone()
                state_std = f.get_tensor("observation.state.std").float().clone()
            if "action.mean" in keys:
                action_mean = f.get_tensor("action.mean").float().clone()
                action_std = f.get_tensor("action.std").float().clone()
    post_st_path = Path(snap) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if post_st_path.exists():
        with safe_open(str(post_st_path), framework="pt") as f:
            keys = set(f.keys())
            if "action.mean" in keys:
                action_mean = f.get_tensor("action.mean").float().clone()
                action_std = f.get_tensor("action.std").float().clone()

    q_scale = 1.0 / math.sqrt(64.0)  # 0.125

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: Vision (SigLIP-768, 12L)
        vp = "model.vlm_with_expert.vlm.model.vision_model"
        w_patch = get_f32(f"{vp}.embeddings.patch_embedding.weight").reshape(768, 768).t().contiguous()
        b_patch = get_f32(f"{vp}.embeddings.patch_embedding.bias")
        pos_emb = get_f32(f"{vp}.embeddings.position_embedding.weight")  # [1024, 768]
        pos_plus_b_patch = (pos_emb + b_patch[None, :]).contiguous()

        siglip_layers: List[SigLIPLayerWeights] = []
        for l in range(C.S_L):
            lp = f"{vp}.encoder.layers.{l}"
            g1 = get_f32(f"{lp}.layer_norm1.weight")
            b1 = get_f32(f"{lp}.layer_norm1.bias")
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale
            bq = get_f32(f"{lp}.self_attn.q_proj.bias") * q_scale
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
            bk = get_f32(f"{lp}.self_attn.k_proj.bias")
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
            bv = get_f32(f"{lp}.self_attn.v_proj.bias")
            w_qkv_raw = torch.cat([wq, wk, wv], dim=1)  # [768, 2304]
            b_qkv_raw = torch.cat([bq, bk, bv], dim=0)
            w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
            b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()

            w_o = get_f32(f"{lp}.self_attn.out_proj.weight").t().contiguous()
            b_o = get_f32(f"{lp}.self_attn.out_proj.bias")

            g2 = get_f32(f"{lp}.layer_norm2.weight")
            b2 = get_f32(f"{lp}.layer_norm2.bias")
            w_fc1_raw = get_f32(f"{lp}.mlp.fc1.weight").t()
            b_fc1_raw = get_f32(f"{lp}.mlp.fc1.bias")
            w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
            b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()

            w_fc2 = get_f32(f"{lp}.mlp.fc2.weight").t().contiguous()
            b_fc2 = get_f32(f"{lp}.mlp.fc2.bias")

            siglip_layers.append(SigLIPLayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

        g_post = get_f32(f"{vp}.post_layernorm.weight")
        b_post = get_f32(f"{vp}.post_layernorm.bias")
        g_post16 = g_post.repeat(C.SCALE_FACTOR * C.SCALE_FACTOR)  # [12288]
        b_post16 = b_post.repeat(C.SCALE_FACTOR * C.SCALE_FACTOR)  # [12288]
        w_conn_raw = get_f32("model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight").t()
        w_conn = (w_conn_raw * g_post16[:, None] * C.V_EMB_SCALE).contiguous()
        b_conn = ((b_post16 @ w_conn_raw) * C.V_EMB_SCALE).contiguous()

        # ---------------- Stage 2: Prefix (SmolVLM2 Llama, 16L)
        tp = "model.vlm_with_expert.vlm.model.text_model"
        ep = "model.vlm_with_expert.lm_expert"
        embed_tokens = get_bf16(f"{tp}.embed_tokens.weight")  # [49280, 960]
        w_st = get_f32("model.state_proj.weight").t()  # [32, 960]
        b_st = get_f32("model.state_proj.bias")  # [960]
        w_state_2t = torch.zeros(2 * TILE, C.V_HIDDEN, dtype=torch.float32)
        w_state_2t[:TILE, :] = w_st
        w_state_2t[TILE, :] = b_st  # row 0 of tile 1 multiplies col 32 (=1.0) of state_2t

        vlm_layers: List[VLMLayerWeights] = []
        for l in range(C.V_L):
            lp = f"{tp}.layers.{l}"
            g1 = get_f32(f"{lp}.input_layernorm.weight")
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g1[:, None]).contiguous()
            w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()
            g2 = get_f32(f"{lp}.post_attention_layernorm.weight")
            w_up = get_f32(f"{lp}.mlp.up_proj.weight").t() * g2[:, None]
            w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t() * g2[:, None]
            # Layout: [up (2560) | gate (2560)] so pair p computes (up_p, gate_p) -> silu(gate_p) * up_p
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
            w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
            w_ck = w_cv = None
            if l % 2 == 1:
                w_ck = get_f32(f"{ep}.layers.{l}.self_attn.k_proj.weight").t().contiguous()  # [320, 320]
                w_cv = get_f32(f"{ep}.layers.{l}.self_attn.v_proj.weight").t().contiguous()  # [320, 320]
            vlm_layers.append(VLMLayerWeights(w_qkv, w_o, w_gu, w_down, w_ck, w_cv))

        # ---------------- Stage 3: Action Expert (16L alternating self/cross-attn)
        w_in = get_f32("model.action_in_proj.weight")  # [720, 32]
        b_in = get_f32("model.action_in_proj.bias")  # [720]
        w_at_in = get_f32("model.action_time_mlp_in.weight")  # [720, 1440]
        b_at_in = get_f32("model.action_time_mlp_in.bias")  # [720]
        w_a = w_at_in[:, : C.E_HIDDEN_RAW]  # [720, 720]
        w_t = w_at_in[:, C.E_HIDDEN_RAW :]  # [720, 720]
        w_fused_raw = (w_a @ w_in).t().contiguous()  # [32, 720]
        w_fused_in = pad_k_n(w_fused_raw, TILE, C.E_HIDDEN_PAD)
        b_in_base = (b_in @ w_a.t() + b_at_in).contiguous()  # [720]
        w_time_t = w_t.t().contiguous()  # [720, 720]

        w_mlp_out = pad_k_n(get_f32("model.action_time_mlp_out.weight").t(), C.E_HIDDEN_PAD, C.E_HIDDEN_PAD)
        b_mlp_out = pad_vec(get_f32("model.action_time_mlp_out.bias"), C.E_HIDDEN_PAD)

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_L):
            lp = f"{ep}.layers.{l}"
            is_cross = (l % 2 == 1)
            g1 = pad_vec(get_f32(f"{lp}.input_layernorm.weight"), C.E_HIDDEN_PAD)
            wq = pad_k_n(get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale, C.E_HIDDEN_PAD, 960)
            if not is_cross:
                wk = pad_k_n(get_f32(f"{lp}.self_attn.k_proj.weight").t(), C.E_HIDDEN_PAD, 320)
                wv = pad_k_n(get_f32(f"{lp}.self_attn.v_proj.weight").t(), C.E_HIDDEN_PAD, 320)
                w_qkv = (torch.cat([wq, wk, wv], dim=1) * g1[:, None]).contiguous()
            else:
                w_qkv = (wq * g1[:, None]).contiguous()
            w_o = pad_k_n(get_f32(f"{lp}.self_attn.o_proj.weight").t(), 960, C.E_HIDDEN_PAD)
            g2 = pad_vec(get_f32(f"{lp}.post_attention_layernorm.weight"), C.E_HIDDEN_PAD)
            w_up = pad_k_n(get_f32(f"{lp}.mlp.up_proj.weight").t(), C.E_HIDDEN_PAD, 2048) * g2[:, None]
            w_gate = pad_k_n(get_f32(f"{lp}.mlp.gate_proj.weight").t(), C.E_HIDDEN_PAD, 2048) * g2[:, None]
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
            w_down = pad_k_n(get_f32(f"{lp}.mlp.down_proj.weight").t(), 2048, C.E_HIDDEN_PAD)
            expert_layers.append(ExpertLayerWeights(is_cross, w_qkv, w_o, w_gu, w_down))

        g_final = pad_vec(get_f32(f"{ep}.norm.weight"), C.E_HIDDEN_PAD)
        w_out_raw = pad_k_n(get_f32("model.action_out_proj.weight").t(), C.E_HIDDEN_PAD, TILE)
        w_action_out_folded = (w_out_raw * g_final[:, None]).contiguous()
        b_action_out = get_f32("model.action_out_proj.bias")  # [32]

    in_feats = cfg.get("input_features", {})
    num_cams = sum(1 for v in in_feats.values() if v.get("type") == "VISUAL") or 2
    st_shape = in_feats.get("observation.state", {}).get("shape", [8])
    act_shape = cfg.get("output_features", {}).get("action", {}).get("shape", [7])

    return SmolVLAFoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        chunk_size=int(cfg.get("chunk_size", 50)),
        n_action_steps=int(cfg.get("n_action_steps", 10)),
        action_dim_raw=int(act_shape[0]),
        state_dim_raw=int(st_shape[0]),
        num_cameras=int(num_cams),
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        siglip_layers=siglip_layers,
        w_conn=w_conn,
        b_conn=b_conn,
        embed_tokens=embed_tokens,
        w_state_2t=w_state_2t,
        vlm_layers=vlm_layers,
        w_fused_in=w_fused_in,
        b_in_base=b_in_base,
        w_time_t=w_time_t,
        w_mlp_out=w_mlp_out,
        b_mlp_out=b_mlp_out,
        expert_layers=expert_layers,
        w_action_out_folded=w_action_out_folded,
        b_action_out=b_action_out,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack a sequence of matmul ops into one 8-bank striped ``[8, T_per_bank, 32, 32]`` arena.

    Each entry in ``ops_spec`` is ``(w_kn [K, N], np_items, piece, col_fn)`` (default ``ct_dim=2``)
    or ``(w_kn, np_items, piece, col_fn, ct_dim)`` (``ct_dim`` in {1, 2}).
    For each op, global page ``g = p * nq + q`` holds ``ct_dim * piece`` tiles interleaved across
    ``ct_dim`` columns per ``k``. Pages are striped over the 8 DRAM banks: bank ``g % 8``, slot ``g // 8``.
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for spec in ops_spec:
        if len(spec) == 4:
            w_kn, np_items, piece, col_fn = spec
            ct_dim = 2
        else:
            w_kn, np_items, piece, col_fn, ct_dim = spec
        wt = w_tiles(w_kn.to(dtype))  # [Kt, Nt, 32, 32]
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_items * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = ct_dim * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=dtype)
        for p in range(np_items):
            cols = [col_fn(p, t) for t in range(ct_dim)]
            for q in range(nq):
                g = p * nq + q
                b = g % N_DRAM_BANKS
                s = g // N_DRAM_BANKS
                k0 = q * piece
                k1 = k0 + piece
                for t in range(ct_dim):
                    region[b, s, t::ct_dim] = wt[k0:k1, cols[t]]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
