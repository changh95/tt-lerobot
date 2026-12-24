"""EVO-1 checkpoint weight loader, exact norm/LayerScale folding, and 8-bank Blackhole arena packing.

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


def pad_heads_cols(w_k_e: torch.Tensor, n_heads: int = C.E_HEADS, hd_raw: int = C.E_HD_RAW, hd_pad: int = C.E_HD_PAD) -> torch.Tensor:
    """Pad per-head output columns from ``n_heads * hd_raw`` (896) to ``n_heads * hd_pad`` (1024)."""
    k = w_k_e.shape[0]
    out = torch.zeros(k, n_heads, hd_pad, dtype=w_k_e.dtype)
    out[:, :, :hd_raw] = w_k_e.reshape(k, n_heads, hd_raw)
    return out.reshape(k, n_heads * hd_pad).contiguous()


def pad_heads_vec(v_e: torch.Tensor, n_heads: int = C.E_HEADS, hd_raw: int = C.E_HD_RAW, hd_pad: int = C.E_HD_PAD) -> torch.Tensor:
    out = torch.zeros(n_heads, hd_pad, dtype=v_e.dtype)
    out[:, :hd_raw] = v_e.reshape(n_heads, hd_raw)
    return out.reshape(n_heads * hd_pad).contiguous()


def pad_heads_rows(w_e_n: torch.Tensor, n_heads: int = C.E_HEADS, hd_raw: int = C.E_HD_RAW, hd_pad: int = C.E_HD_PAD) -> torch.Tensor:
    """Pad per-head input rows from ``n_heads * hd_raw`` (896) to ``n_heads * hd_pad`` (1024)."""
    n = w_e_n.shape[1]
    out = torch.zeros(n_heads, hd_pad, n, dtype=w_e_n.dtype)
    out[:, :hd_raw, :] = w_e_n.reshape(n_heads, hd_raw, n)
    return out.reshape(n_heads * hd_pad, n).contiguous()


# ------------------------------------------------------------------ structured weight dataclasses
@dataclass
class VisionLayerWeights:
    """Folded InternViT-300M layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [1024, 3072] (LN1 gamma folded; Q scaled by 1/8)
    b_qkv: torch.Tensor  # [3072] (LN1 beta @ W_qkv + b; Q scaled by 1/8)
    w_o: torch.Tensor  # [1024, 1024] (lambda_1 folded!)
    b_o: torch.Tensor  # [1024] (lambda_1 folded!)
    w_fc1: torch.Tensor  # [1024, 4096] (LN2 gamma folded)
    b_fc1: torch.Tensor  # [4096] (LN2 beta @ W_fc1 + b)
    w_fc2: torch.Tensor  # [4096, 1024] (lambda_2 folded!)
    b_fc2: torch.Tensor  # [1024] (lambda_2 folded!)


@dataclass
class PrefixLayerWeights:
    """Folded Qwen2.5-0.5B layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [896, 1152] ([Q(896)|K(128)|V(128)], RMS1 folded, Q*1/8)
    b_qkv: torch.Tensor  # [1152] (Q*1/8)
    w_o: torch.Tensor  # [896, 896]
    w_gu: torch.Tensor  # [896, 9728] ([up(4864)|gate(4864)], RMS2 folded)
    w_down: torch.Tensor  # [4864, 896]


@dataclass
class ExpertLayerWeights:
    """Folded FlowmatchingActionHead DiT block weights (head_dim padded 112 -> 128, LN1 & LN2 folded)."""

    w_kv: torch.Tensor  # [896, 2048] ([K_pad(1024) | V_pad(1024)])
    b_kv: torch.Tensor  # [2048]
    w_q: torch.Tensor  # [896, 1024] (LN1 gamma folded, Q * 1/sqrt(112), head_dim padded 112->128)
    b_q: torch.Tensor  # [1024] (LN1 beta @ W_q + b_q, Q * 1/sqrt(112), head_dim padded)
    w_o: torch.Tensor  # [1024, 896] (rows padded 112->128 per head)
    b_o: torch.Tensor  # [896]
    w_ff1_folded: torch.Tensor  # [896, 3584] (LN2 gamma folded!)
    b_ff1_base: torch.Tensor  # [3584] (LN2 beta @ W_ff1_raw + b_ff1)
    w_ff1_raw: torch.Tensor  # [896, 3584] (kept on host for per-step time_emb @ W_ff1_raw folding!)
    w_ff2: torch.Tensor  # [3584, 896]
    b_ff2: torch.Tensor  # [896]


@dataclass
class Evo1FoldedWeights:
    """All EVO-1 weights loaded into anonymous RAM and algebraically folded."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    action_dim_raw: int
    state_dim_raw: int
    num_cameras: int
    max_views: int
    default_num_steps: int

    # Stage 1: Vision (InternViT-300M 24L + Projector)
    w_patch: torch.Tensor  # [640, 1024] (588 padded to 640)
    pos_plus_b_patch: torch.Tensor  # [1056, 1024] (rows 0..1023 patches+b_patch, row 1024 cls+pos0, 1025..1055 zero)
    vision_layers: List[VisionLayerWeights]
    w_proj1: torch.Tensor  # [4096, 896] (projector LN gamma folded)
    b_proj1: torch.Tensor  # [896] (projector LN beta @ W_proj1 + b_proj1)
    w_proj2: torch.Tensor  # [896, 896]
    b_proj2: torch.Tensor  # [896]

    # Stage 2: Prefix (Qwen2.5-0.5B 14L)
    embed_tokens: torch.Tensor  # [151674, 896] bf16
    prefix_layers: List[PrefixLayerWeights]
    lm_norm_w: torch.Tensor  # [896] fp32

    # Stage 3: Action Head (FlowmatchingActionHead 8L DiT)
    w_st1: torch.Tensor  # [32, 1024] (24 padded to 32)
    b_st1: torch.Tensor  # [1024]
    w_st2: torch.Tensor  # [1024, 896]
    b_st2: torch.Tensor  # [896]
    w_act1: torch.Tensor  # [32, 896] (24 padded to 32)
    b_act1: torch.Tensor  # [896]
    act_pos_enc: torch.Tensor  # [64, 896] (rows 0..49 = action_encoder.pos_encoding.pe[0], rows 50..63 = 0)
    w_act2: torch.Tensor  # [896, 896]
    b_act2: torch.Tensor  # [896]
    w_act3: torch.Tensor  # [896, 896]
    b_act3: torch.Tensor  # [896]
    time_pe: torch.Tensor  # [1000, 896]
    expert_layers: List[ExpertLayerWeights]
    norm_out_w: torch.Tensor  # [896]
    norm_out_b: torch.Tensor  # [896]
    w_pool: torch.Tensor  # [44800, 896] (50 * 896 -> 896)
    b_pool: torch.Tensor  # [896]
    w_mlp1: torch.Tensor  # [896, 1024]
    b_mlp1: torch.Tensor  # [1024]
    w_mlp2_steps: torch.Tensor  # [50, 1024, 32] (per horizon step h, cols action_dim_raw..31 masked to 0!)
    b_mlp2_steps: torch.Tensor  # [50, 32] (cols action_dim_raw..31 masked to 0!)

    # MIN_MAX normalization stats
    state_min: Optional[torch.Tensor] = None
    state_max: Optional[torch.Tensor] = None
    action_min: Optional[torch.Tensor] = None
    action_max: Optional[torch.Tensor] = None


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_or_dir, local_files_only=True)
    except Exception:
        return snapshot_download(repo_or_dir)


def load_evo1_weights(
    repo_or_dir: str = "zuoxingdong/evo1_libero",
    *,
    action_dim_override: Optional[int] = None,
) -> Evo1FoldedWeights:
    """Load, clone out of mmap, and algebraically fold all EVO-1 weights."""
    snap = resolve_snapshot(repo_or_dir)
    cfg = json.loads((Path(snap) / "config.json").read_text())

    in_feats = cfg.get("input_features", {})
    num_cams = sum(1 for v in in_feats.values() if v.get("type") == "VISUAL") or 2
    st_shape = in_feats.get("observation.state", {}).get("shape", [8])
    act_shape = cfg.get("output_features", {}).get("action", {}).get("shape", [7])
    action_dim_raw = int(action_dim_override if action_dim_override is not None else act_shape[0])

    # Load MIN_MAX normalizer stats
    state_min = state_max = action_min = action_max = None
    pre_st_path = Path(snap) / "policy_preprocessor_step_4_normalizer_processor.safetensors"
    if pre_st_path.exists():
        with safe_open(str(pre_st_path), framework="pt") as f:
            keys = set(f.keys())
            if "observation.state.min" in keys:
                state_min = f.get_tensor("observation.state.min").float().clone()
                state_max = f.get_tensor("observation.state.max").float().clone()
            if "action.min" in keys:
                action_min = f.get_tensor("action.min").float().clone()
                action_max = f.get_tensor("action.max").float().clone()
    post_st_path = Path(snap) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if post_st_path.exists():
        with safe_open(str(post_st_path), framework="pt") as f:
            keys = set(f.keys())
            if "action.min" in keys:
                action_min = f.get_tensor("action.min").float().clone()
                action_max = f.get_tensor("action.max").float().clone()

    q_scale_64 = 1.0 / math.sqrt(64.0)  # 0.125
    q_scale_112 = C.E_Q_SCALE

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: Vision (InternViT-300M 24L + MultiModalProjector)
        vp = "model.embedder.model.vision_tower"
        w_patch_raw = get_f32(f"{vp}.embeddings.patch_embeddings.projection.weight").reshape(1024, C.V_PATCH_K_RAW).t()
        w_patch = pad_k_n(w_patch_raw, C.V_PATCH_K_PAD, C.V_HIDDEN)
        b_patch = get_f32(f"{vp}.embeddings.patch_embeddings.projection.bias")  # [1024]
        cls_tok = get_f32(f"{vp}.embeddings.cls_token").reshape(1, C.V_HIDDEN)  # [1, 1024]
        pos_emb = get_f32(f"{vp}.embeddings.position_embeddings").reshape(C.CLS_PLUS_PATCHES, C.V_HIDDEN)  # [1025, 1024]

        # Place patches at rows 0..1023 (+ b_patch) and CLS token at row 1024 (+ pos_emb[0], NO b_patch!)
        pos_plus_b_patch = torch.zeros(C.V_M * TILE, C.V_HIDDEN, dtype=torch.float32)
        pos_plus_b_patch[: C.PATCHES_PER_CAM] = pos_emb[1:] + b_patch[None, :]
        pos_plus_b_patch[C.PATCHES_PER_CAM] = cls_tok[0] + pos_emb[0]

        vision_layers: List[VisionLayerWeights] = []
        for l in range(C.V_L):
            lp = f"{vp}.encoder.layer.{l}"
            g1 = get_f32(f"{lp}.layernorm_before.weight")
            b1 = get_f32(f"{lp}.layernorm_before.bias")
            wq = get_f32(f"{lp}.attention.q_proj.weight").t() * q_scale_64
            bq = get_f32(f"{lp}.attention.q_proj.bias") * q_scale_64
            wk = get_f32(f"{lp}.attention.k_proj.weight").t()
            bk = get_f32(f"{lp}.attention.k_proj.bias")
            wv = get_f32(f"{lp}.attention.v_proj.weight").t()
            bv = get_f32(f"{lp}.attention.v_proj.bias")
            w_qkv_raw = torch.cat([wq, wk, wv], dim=1)  # [1024, 3072]
            b_qkv_raw = torch.cat([bq, bk, bv], dim=0)
            w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
            b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()

            lam1 = get_f32(f"{lp}.lambda_1")
            w_o = (get_f32(f"{lp}.attention.projection_layer.weight").t() * lam1[None, :]).contiguous()
            b_o = (get_f32(f"{lp}.attention.projection_layer.bias") * lam1).contiguous()

            g2 = get_f32(f"{lp}.layernorm_after.weight")
            b2 = get_f32(f"{lp}.layernorm_after.bias")
            w_fc1_raw = get_f32(f"{lp}.mlp.fc1.weight").t()
            b_fc1_raw = get_f32(f"{lp}.mlp.fc1.bias")
            w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
            b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()

            lam2 = get_f32(f"{lp}.lambda_2")
            w_fc2 = (get_f32(f"{lp}.mlp.fc2.weight").t() * lam2[None, :]).contiguous()
            b_fc2 = (get_f32(f"{lp}.mlp.fc2.bias") * lam2).contiguous()

            vision_layers.append(VisionLayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

        mp = "model.embedder.model.multi_modal_projector"
        gp = get_f32(f"{mp}.layer_norm.weight")  # [4096]
        bp = get_f32(f"{mp}.layer_norm.bias")  # [4096]
        w_p1_raw = get_f32(f"{mp}.linear_1.weight").t()  # [4096, 896]
        b_p1_raw = get_f32(f"{mp}.linear_1.bias")  # [896]
        w_proj1 = (w_p1_raw * gp[:, None]).contiguous()
        b_proj1 = (b_p1_raw + bp @ w_p1_raw).contiguous()
        w_proj2 = get_f32(f"{mp}.linear_2.weight").t().contiguous()
        b_proj2 = get_f32(f"{mp}.linear_2.bias").contiguous()

        # ---------------- Stage 2: Prefix (Qwen2.5-0.5B 14L)
        tp = "model.embedder.model.language_model"
        embed_tokens = get_bf16(f"{tp}.embed_tokens.weight")  # [151674, 896]
        lm_norm_w = get_f32(f"{tp}.norm.weight")  # [896]

        prefix_layers: List[PrefixLayerWeights] = []
        for l in range(C.P_L):
            lp = f"{tp}.layers.{l}"
            g1 = get_f32(f"{lp}.input_layernorm.weight")
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale_64
            bq = get_f32(f"{lp}.self_attn.q_proj.bias") * q_scale_64
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
            bk = get_f32(f"{lp}.self_attn.k_proj.bias")
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
            bv = get_f32(f"{lp}.self_attn.v_proj.bias")
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g1[:, None]).contiguous()  # [896, 1152]
            b_qkv = torch.cat([bq, bk, bv], dim=0).contiguous()  # [1152]
            w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()

            g2 = get_f32(f"{lp}.post_attention_layernorm.weight")
            w_up = get_f32(f"{lp}.mlp.up_proj.weight").t() * g2[:, None]
            w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t() * g2[:, None]
            # Layout: [up (4864) | gate (4864)] -> pair p computes (up_p, gate_p) -> silu(gate_p) * up_p
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
            w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
            prefix_layers.append(PrefixLayerWeights(w_qkv, b_qkv, w_o, w_gu, w_down))

        # ---------------- Stage 3: Action Head (FlowmatchingActionHead 8L DiT)
        ap = "model.action_head"
        w_st1 = pad_k_n(get_f32(f"{ap}.state_encoder.fc1.linear.weight").t(), TILE, 1024)
        b_st1 = get_f32(f"{ap}.state_encoder.fc1.linear.bias")
        w_st2 = get_f32(f"{ap}.state_encoder.fc2.linear.weight").t().contiguous()
        b_st2 = get_f32(f"{ap}.state_encoder.fc2.linear.bias")

        w_act1 = pad_k_n(get_f32(f"{ap}.action_encoder.W1.linear.weight").t(), TILE, C.E_HIDDEN)
        b_act1 = get_f32(f"{ap}.action_encoder.W1.linear.bias")
        act_pe_raw = get_f32(f"{ap}.action_encoder.pos_encoding.pe").reshape(C.CHUNK_SIZE, C.E_HIDDEN)
        act_pos_enc = torch.zeros(2 * TILE, C.E_HIDDEN, dtype=torch.float32)
        act_pos_enc[: C.CHUNK_SIZE] = act_pe_raw
        w_act2 = get_f32(f"{ap}.action_encoder.W2.linear.weight").t().contiguous()
        b_act2 = get_f32(f"{ap}.action_encoder.W2.linear.bias")
        w_act3 = get_f32(f"{ap}.action_encoder.W3.linear.weight").t().contiguous()
        b_act3 = get_f32(f"{ap}.action_encoder.W3.linear.bias")

        time_pe = get_f32(f"{ap}.time_pos_enc.pe").reshape(1000, C.E_HIDDEN)

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_L):
            lp = f"{ap}.transformer_blocks.{l}"
            in_w = get_f32(f"{lp}.attn.in_proj_weight")  # [2688, 896] = [Q; K; V]
            in_b = get_f32(f"{lp}.attn.in_proj_bias")  # [2688]
            wq_raw = in_w[: C.E_HIDDEN].t() * q_scale_112  # [896, 896]
            bq_raw = in_b[: C.E_HIDDEN] * q_scale_112
            wk_raw = in_w[C.E_HIDDEN : 2 * C.E_HIDDEN].t()
            bk_raw = in_b[C.E_HIDDEN : 2 * C.E_HIDDEN]
            wv_raw = in_w[2 * C.E_HIDDEN :].t()
            bv_raw = in_b[2 * C.E_HIDDEN :]

            # Pad head_dim 112 -> 128 per head
            wk_pad = pad_heads_cols(wk_raw)  # [896, 1024]
            bk_pad = pad_heads_vec(bk_raw)  # [1024]
            wv_pad = pad_heads_cols(wv_raw)
            bv_pad = pad_heads_vec(bv_raw)
            w_kv = torch.cat([wk_pad, wv_pad], dim=1).contiguous()  # [896, 2048]
            b_kv = torch.cat([bk_pad, bv_pad], dim=0).contiguous()  # [2048]

            # Fold norm1 into W_q / b_q
            g1 = get_f32(f"{lp}.norm1.weight")
            b1 = get_f32(f"{lp}.norm1.bias")
            wq_pad = pad_heads_cols(wq_raw)  # [896, 1024]
            bq_pad = pad_heads_vec(bq_raw)  # [1024]
            w_q = (wq_pad * g1[:, None]).contiguous()
            b_q = (bq_pad + b1 @ wq_pad).contiguous()

            w_o_raw = get_f32(f"{lp}.attn.out_proj.weight").t()  # [896, 896]
            w_o = pad_heads_rows(w_o_raw)  # [1024, 896]
            b_o = get_f32(f"{lp}.attn.out_proj.bias")

            ln2_w = get_f32(f"{lp}.norm2.weight")
            ln2_b = get_f32(f"{lp}.norm2.bias")
            w_ff1_raw = get_f32(f"{lp}.ff.0.weight").t().contiguous()  # [896, 3584]
            b_ff1_raw = get_f32(f"{lp}.ff.0.bias")
            w_ff1_folded = (w_ff1_raw * ln2_w[:, None]).contiguous()
            b_ff1_base = (b_ff1_raw + ln2_b @ w_ff1_raw).contiguous()
            w_ff2 = get_f32(f"{lp}.ff.2.weight").t().contiguous()  # [3584, 896]
            b_ff2 = get_f32(f"{lp}.ff.2.bias")

            expert_layers.append(
                ExpertLayerWeights(
                    w_kv, b_kv, w_q, b_q, w_o, b_o, w_ff1_folded, b_ff1_base, w_ff1_raw, w_ff2, b_ff2
                )
            )

        norm_out_w = get_f32(f"{ap}.norm_out.weight")
        norm_out_b = get_f32(f"{ap}.norm_out.bias")
        w_pool_raw = get_f32(f"{ap}.seq_pool_proj.weight").t().contiguous()  # [44800, 896]
        b_pool_raw = get_f32(f"{ap}.seq_pool_proj.bias")
        # Algebraically fold norm_out into seq_pool_proj!
        nout_w_rep = norm_out_w.repeat(C.CHUNK_SIZE)
        nout_b_rep = norm_out_b.repeat(C.CHUNK_SIZE)
        w_pool = (w_pool_raw * nout_w_rep[:, None]).contiguous()
        b_pool = (b_pool_raw + nout_b_rep @ w_pool_raw).contiguous()
        w_mlp1 = get_f32(f"{ap}.mlp_head.fc1.linear.weight").t().contiguous()  # [896, 1024]
        b_mlp1 = get_f32(f"{ap}.mlp_head.fc1.linear.bias")

        # fc2: [1200, 1024] -> [50, 24, 1024] -> per horizon step [50, 1024, 32] with cols action_dim_raw..31 masked 0!
        w_mlp2_raw = get_f32(f"{ap}.mlp_head.fc2.linear.weight").reshape(C.CHUNK_SIZE, C.MAX_ACTION_DIM, 1024)
        b_mlp2_raw = get_f32(f"{ap}.mlp_head.fc2.linear.bias").reshape(C.CHUNK_SIZE, C.MAX_ACTION_DIM)
        w_mlp2_steps = torch.zeros(C.CHUNK_SIZE, 1024, TILE, dtype=torch.float32)
        b_mlp2_steps = torch.zeros(C.CHUNK_SIZE, TILE, dtype=torch.float32)
        w_mlp2_steps[:, :, :action_dim_raw] = w_mlp2_raw[:, :action_dim_raw, :].permute(0, 2, 1)
        b_mlp2_steps[:, :action_dim_raw] = b_mlp2_raw[:, :action_dim_raw]

    return Evo1FoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        chunk_size=int(cfg.get("chunk_size", C.CHUNK_SIZE)),
        n_action_steps=int(cfg.get("n_action_steps", C.CHUNK_SIZE)),
        action_dim_raw=action_dim_raw,
        state_dim_raw=int(st_shape[0]),
        num_cameras=int(num_cams),
        max_views=int(cfg.get("max_views", C.MAX_VIEWS)),
        default_num_steps=int(cfg.get("num_inference_timesteps", C.DEFAULT_NUM_STEPS)),
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        vision_layers=vision_layers,
        w_proj1=w_proj1,
        b_proj1=b_proj1,
        w_proj2=w_proj2,
        b_proj2=b_proj2,
        embed_tokens=embed_tokens,
        prefix_layers=prefix_layers,
        lm_norm_w=lm_norm_w,
        w_st1=w_st1,
        b_st1=b_st1,
        w_st2=w_st2,
        b_st2=b_st2,
        w_act1=w_act1,
        b_act1=b_act1,
        act_pos_enc=act_pos_enc,
        w_act2=w_act2,
        b_act2=b_act2,
        w_act3=w_act3,
        b_act3=b_act3,
        time_pe=time_pe,
        expert_layers=expert_layers,
        norm_out_w=norm_out_w,
        norm_out_b=norm_out_b,
        w_pool=w_pool,
        b_pool=b_pool,
        w_mlp1=w_mlp1,
        b_mlp1=b_mlp1,
        w_mlp2_steps=w_mlp2_steps,
        b_mlp2_steps=b_mlp2_steps,
        state_min=state_min,
        state_max=state_max,
        action_min=action_min,
        action_max=action_max,
    )


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, Any]],
) -> torch.Tensor:
    """Pack a sequence of matmul ops into one 8-bank striped ``[8, T_per_bank, 32, 32]`` fp32 arena.

    Each entry is ``(w_kn [K, N], np_pairs, piece, pair_col_fn)``.
    Global page ``g = p * nq + q`` holds ``2 * piece`` tiles interleaved ``[c0, c1]`` per K-tile
    and is striped onto bank ``g % 8``, slot ``g // 8``.
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_pairs, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn.to(torch.float32))  # [Kt, Nt, 32, 32]
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_pairs * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        if col_fn is None:
            # Single-column (ct_dim=1) packing: each page holds `piece` tiles of column `p`
            region = torch.zeros(N_DRAM_BANKS, pages_per_bank, piece, TILE, TILE, dtype=torch.float32)
            for p in range(np_pairs):
                for q in range(nq):
                    g = p * nq + q
                    k0 = q * piece
                    region[g % N_DRAM_BANKS, g // N_DRAM_BANKS] = wt[k0 : k0 + piece, p]
        else:
            pt = 2 * piece
            region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=torch.float32)
            for p in range(np_pairs):
                c0 = col_fn(p, 0)
                c1 = col_fn(p, 1)
                for q in range(nq):
                    g = p * nq + q
                    b = g % N_DRAM_BANKS
                    s = g // N_DRAM_BANKS
                    k0 = q * piece
                    k1 = k0 + piece
                    region[b, s, 0::2] = wt[k0:k1, c0]
                    region[b, s, 1::2] = wt[k0:k1, c1]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def pack_direct_regions(regions: Sequence[List[torch.Tensor]]) -> torch.Tensor:
    """Pack a list of item regions into one ``[8, T_per_bank, 32, 32]`` fp32 bank-striped arena."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for items in regions:
        n_items = len(items)
        t_item = items[0].shape[0]
        slots = (n_items + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        buf = torch.zeros(N_DRAM_BANKS, slots, t_item, TILE, TILE, dtype=torch.float32)
        for g, ten in enumerate(items):
            buf[g % N_DRAM_BANKS, g // N_DRAM_BANKS] = ten.to(torch.float32)
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(buf[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
