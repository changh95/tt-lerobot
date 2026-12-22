"""MolmoAct2 checkpoint weight loader, algebraic norm folding, modulation precomputer, & 8-bank packers.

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
    """``[N]`` -> ``[Nt, 32, 32]`` (every row of tile j equals ``v[32j:32j+32]``)."""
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


def pad_heads_cols(
    w_k_e: torch.Tensor,
    n_heads: int = C.S_HEADS,
    hd_raw: int = C.S_HD_RAW,
    hd_pad: int = C.S_HD_PAD,
) -> torch.Tensor:
    k = w_k_e.shape[0]
    out = torch.zeros(k, n_heads, hd_pad, dtype=w_k_e.dtype)
    out[:, :, :hd_raw] = w_k_e.reshape(k, n_heads, hd_raw)
    return out.reshape(k, n_heads * hd_pad).contiguous()


def pad_heads_vec(
    v_e: torch.Tensor,
    n_heads: int = C.S_HEADS,
    hd_raw: int = C.S_HD_RAW,
    hd_pad: int = C.S_HD_PAD,
) -> torch.Tensor:
    out = torch.zeros(n_heads, hd_pad, dtype=v_e.dtype)
    out[:, :hd_raw] = v_e.reshape(n_heads, hd_raw)
    return out.reshape(n_heads * hd_pad).contiguous()


def pad_heads_rows(
    w_e_n: torch.Tensor,
    n_heads: int = C.S_HEADS,
    hd_raw: int = C.S_HD_RAW,
    hd_pad: int = C.S_HD_PAD,
) -> torch.Tensor:
    n = w_e_n.shape[1]
    out = torch.zeros(n_heads, hd_pad, n, dtype=w_e_n.dtype)
    out[:, :hd_raw, :] = w_e_n.reshape(n_heads, hd_raw, n)
    return out.reshape(n_heads * hd_pad, n).contiguous()


# ------------------------------------------------------------------ structured weight dataclasses
@dataclass
class SiglipLayerWeights:
    """Folded SigLIP-1152 layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [1152, 4608] (LN1 gamma folded; Q scaled 1/sqrt(72); HD padded 72->96)
    b_qkv: torch.Tensor  # [4608] (LN1 beta @ W_qkv + b)
    w_o: torch.Tensor  # [1536, 1152] (rows padded 72->96 per head)
    b_o: torch.Tensor  # [1152]
    w_fc1: torch.Tensor  # [1152, 4352] (LN2 gamma folded; 4304->4352)
    b_fc1: torch.Tensor  # [4352] (LN2 beta @ W_fc1 + b)
    w_fc2: torch.Tensor  # [4352, 1152] (4304->4352)
    b_fc2: torch.Tensor  # [1152]


@dataclass
class PrefixLayerWeights:
    """Folded Qwen3-4B layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [2560, 6144] ([Q(4096)|K(1024)|V(1024)], attn_norm folded!)
    q_norm_w_scaled: torch.Tensor  # [128] (q_norm.weight * 1/sqrt(128))
    k_norm_w: torch.Tensor  # [128]
    w_o: Optional[torch.Tensor]  # [4096, 2560] (None on layer 35)
    w_gu: Optional[torch.Tensor]  # [2560, 19456] ([up(9728)|gate(9728)], ff_norm folded; None on layer 35)
    w_down: Optional[torch.Tensor]  # [9728, 2560] (None on layer 35)


@dataclass
class ExpertLayerWeights:
    """MolmoAct2 ActionExpertBlock weights (``W`` stored as ``[K, N]`` fp32; head_dim=96 exact!)."""

    w_sqkv: torch.Tensor  # [768, 2304] ([Q(768)|K(768)|V(768)])
    b_sqkv: torch.Tensor  # [2304]
    w_so: torch.Tensor  # [768, 768]
    b_so: torch.Tensor  # [768]
    w_cq: torch.Tensor  # [768, 768]
    b_cq: torch.Tensor  # [768]
    w_co: torch.Tensor  # [768, 768]
    b_co: torch.Tensor  # [768]
    w_gu: torch.Tensor  # [768, 6144] ([up(3072)|gate(3072)])
    b_up: torch.Tensor  # [3072]
    b_gate: torch.Tensor  # [3072]
    w_down: torch.Tensor  # [3072, 768]
    b_down: torch.Tensor  # [768]
    # Kept on host for zero-overhead per-num_steps modulation precomputation:
    mod_w: torch.Tensor  # [6912, 768] (nn.Linear weight)
    mod_b: torch.Tensor  # [6912]


@dataclass
class MolmoAct2FoldedWeights:
    """All MolmoAct2 weights loaded into anonymous RAM and algebraically folded."""

    repo_id: str
    snapshot_dir: str
    tokenizer_dir: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    action_dim_raw: int
    state_dim_raw: int
    num_cameras: int
    default_num_steps: int

    # Stage 1: Vision (25L SigLIP-1152 + Pool2D + SwiGLU Projector)
    w_patch: torch.Tensor  # [608, 1152]
    pos_plus_b_patch: torch.Tensor  # [768, 1152]
    siglip_layers: List[SiglipLayerWeights]
    w_pq: torch.Tensor  # [2304, 1536] (Q pre-scaled 1/sqrt(72), HD padded 72->96)
    b_pq: torch.Tensor  # [1536]
    w_pkv: torch.Tensor  # [2304, 3072] ([K_pad(1536)|V_pad(1536)])
    b_pkv: torch.Tensor  # [3072]
    w_po: torch.Tensor  # [1536, 1152] (rows padded 72->96 per head)
    b_po: torch.Tensor  # [1152]
    w_proj_gu: torch.Tensor  # [1152, 19456] ([w3(9728)|w1(9728)])
    w_proj_w2: torch.Tensor  # [9728, 2560]
    b_proj_w2: torch.Tensor  # [2560] = wte[IMAGE_PATCH_ID] folded as additive output bias!

    # Stage 2: Prefix (36L Qwen3-4B)
    embed_tokens: torch.Tensor  # [154752, 2560] bf16 (cat([wte.embedding, wte.new_embedding]))
    prefix_layers: List[PrefixLayerWeights]

    # Stage 3: Action Expert (36L Flow-Matching AdaLN)
    w_ctx_k: torch.Tensor  # [1024, 768]
    w_ctx_v: torch.Tensor  # [1024, 768]
    w_act_in: torch.Tensor  # [32, 768]
    b_act_in: torch.Tensor  # [768]
    expert_layers: List[ExpertLayerWeights]
    w_act_out: torch.Tensor  # [768, 32]
    b_act_out: torch.Tensor  # [32]
    # Host modulation weights (time_embed + final_layer.modulation):
    time_w1: torch.Tensor  # [768, 256]
    time_b1: torch.Tensor  # [768]
    time_w3: torch.Tensor  # [768, 768]
    time_b3: torch.Tensor  # [768]
    fin_mod_w: torch.Tensor  # [1536, 768]
    fin_mod_b: torch.Tensor  # [1536]

    # Masked quantile normalizer stats
    state_q01: Optional[torch.Tensor] = None
    state_q99: Optional[torch.Tensor] = None
    state_mask: Optional[torch.Tensor] = None
    action_q01: Optional[torch.Tensor] = None
    action_q99: Optional[torch.Tensor] = None
    action_mask: Optional[torch.Tensor] = None

    def precompute_step_mod_table(self, num_steps: int) -> torch.Tensor:
        """Precompute exact AdaLN modulation table ``[num_steps, 326, 768]`` fp32 for runtime ``num_steps``.

        Per step ``idx in 0..num_steps-1``, ``t = idx / num_steps``:
          - Layer ``l in 0..35`` (9 vectors starting at ``9 * l``):
              ``[1+scale_msa, shift_msa, gate_msa, 1+scale_mca, shift_mca, gate_mca, 1+scale_mlp, shift_mlp, gate_mlp]``
          - Final layer (2 vectors at ``324, 325``):
              ``[1+scale_f, shift_f]``
        """
        n = int(num_steps)
        half = C.E_TIMESTEP_DIM // 2  # 128
        freq = torch.exp(
            torch.arange(half, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1))
        )
        t_vals = torch.tensor([float(i) / float(n) for i in range(n)], dtype=torch.float32)
        args = t_vals[:, None] * freq[None, :]
        sin_emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [N, 256]

        # time_embed: Linear(256->768) -> SiLU -> Linear(768->768)
        cond = F.linear(F.silu(F.linear(sin_emb, self.time_w1, self.time_b1)), self.time_w3, self.time_b3)  # [N, 768]
        cond_act = F.silu(cond)  # ActionExpertModulation applies SiLU before linear!

        out = torch.empty((n, C.E_MOD_VECS_PER_STEP, C.E_HIDDEN), dtype=torch.float32)
        for l, lay in enumerate(self.expert_layers):
            m = F.linear(cond_act, lay.mod_w, lay.mod_b).reshape(n, 9, C.E_HIDDEN)
            # Original chunk order: (shift_msa, scale_msa, gate_msa, shift_mca, scale_mca, gate_mca, shift_mlp, scale_mlp, gate_mlp)
            # Store as (1+scale, shift, gate) for each of msa, mca, mlp!
            base = 9 * l
            for sub in range(3):
                shift = m[:, 3 * sub + 0, :]
                scale = m[:, 3 * sub + 1, :]
                gate = m[:, 3 * sub + 2, :]
                out[:, base + 3 * sub + 0, :] = 1.0 + scale
                out[:, base + 3 * sub + 1, :] = shift
                out[:, base + 3 * sub + 2, :] = gate

        mf = F.linear(cond_act, self.fin_mod_w, self.fin_mod_b).reshape(n, 2, C.E_HIDDEN)
        # Original chunk order: (shift_f, scale_f) -> store as (1+scale_f, shift_f)
        out[:, C.E_L * 9 + 0, :] = 1.0 + mf[:, 1, :]
        out[:, C.E_L * 9 + 1, :] = mf[:, 0, :]
        return out


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_or_dir, local_files_only=True)
    except Exception:
        return snapshot_download(repo_or_dir)


def resolve_tokenizer_dir(checkpoint_path: str) -> str:
    """Resolve local directory containing MolmoAct2 tokenizer & config JSONs (without downloading weights!)."""
    p = Path(checkpoint_path)
    if p.is_dir() and (p / "tokenizer.json").exists():
        return str(p)
    from huggingface_hub import hf_hub_download

    needed = ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
    last = ""
    for fn in needed:
        try:
            last = hf_hub_download(checkpoint_path, fn, local_files_only=True)
        except Exception:
            last = hf_hub_download(checkpoint_path, fn)
    return str(Path(last).parent)


def load_molmoact2_weights(
    repo_or_dir: str = "allenai/MolmoAct2-LIBERO-LeRobot",
    *,
    action_dim_override: Optional[int] = None,
) -> MolmoAct2FoldedWeights:
    """Load, clone out of mmap, and algebraically fold all MolmoAct2 weights."""
    snap = resolve_snapshot(repo_or_dir)
    cfg = json.loads((Path(snap) / "config.json").read_text())
    tok_dir = resolve_tokenizer_dir(str(cfg.get("checkpoint_path", "allenai/MolmoAct2-LIBERO")))

    in_feats = cfg.get("input_features", {})
    num_cams = sum(1 for v in in_feats.values() if v.get("type") == "VISUAL") or 2
    st_shape = in_feats.get("observation.state", {}).get("shape", [8])
    act_shape = cfg.get("output_features", {}).get("action", {}).get("shape", [7])
    action_dim_raw = int(action_dim_override if action_dim_override is not None else act_shape[0])

    # Load masked quantile normalizer / unnormalizer stats
    state_q01 = state_q99 = state_mask = None
    action_q01 = action_q99 = action_mask = None
    pre_st = Path(snap) / "policy_preprocessor_step_2_molmoact2_masked_normalizer.safetensors"
    if pre_st.exists():
        with safe_open(str(pre_st), framework="pt") as sf:
            keys = set(sf.keys())
            if "observation.state.q01" in keys:
                state_q01 = sf.get_tensor("observation.state.q01").float().clone()
                state_q99 = sf.get_tensor("observation.state.q99").float().clone()
            if "observation.state.mask" in keys:
                state_mask = sf.get_tensor("observation.state.mask").bool().clone()
            if "action.q01" in keys:
                action_q01 = sf.get_tensor("action.q01").float().clone()
                action_q99 = sf.get_tensor("action.q99").float().clone()
            if "action.mask" in keys:
                action_mask = sf.get_tensor("action.mask").bool().clone()
    post_st = Path(snap) / "policy_postprocessor_step_1_molmoact2_masked_unnormalizer.safetensors"
    if post_st.exists():
        with safe_open(str(post_st), framework="pt") as sf:
            keys = set(sf.keys())
            if "action.q01" in keys:
                action_q01 = sf.get_tensor("action.q01").float().clone()
                action_q99 = sf.get_tensor("action.q99").float().clone()
            if "action.mask" in keys:
                action_mask = sf.get_tensor("action.mask").bool().clone()

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: Vision (25L SigLIP-1152 + Pool2D + SwiGLU Projector)
        vp = "model.model.vision_backbone"
        w_patch = pad_k_n(get_f32(f"{vp}.image_vit.patch_embedding.weight").t(), C.S_KP * TILE, C.S_HIDDEN)
        b_patch = get_f32(f"{vp}.image_vit.patch_embedding.bias")  # [1152]
        pos_emb = get_f32(f"{vp}.image_vit.positional_embedding")  # [729, 1152]
        pos_plus_b_patch = torch.zeros(C.S_M * TILE, C.S_HIDDEN, dtype=torch.float32)
        pos_plus_b_patch[: C.PATCHES_PER_CAM] = pos_emb + b_patch[None, :]

        siglip_layers: List[SiglipLayerWeights] = []
        for l in range(C.S_L):
            lp = f"{vp}.image_vit.transformer.resblocks.{l}"
            g1 = get_f32(f"{lp}.attention_norm.weight")
            b1 = get_f32(f"{lp}.attention_norm.bias")
            wq = pad_heads_cols(get_f32(f"{lp}.attention.wq.weight").t() * C.S_Q_SCALE)
            bq = pad_heads_vec(get_f32(f"{lp}.attention.wq.bias") * C.S_Q_SCALE)
            wk = pad_heads_cols(get_f32(f"{lp}.attention.wk.weight").t())
            bk = pad_heads_vec(get_f32(f"{lp}.attention.wk.bias"))
            wv = pad_heads_cols(get_f32(f"{lp}.attention.wv.weight").t())
            bv = pad_heads_vec(get_f32(f"{lp}.attention.wv.bias"))
            w_qkv_raw = torch.cat([wq, wk, wv], dim=1)  # [1152, 4608]
            b_qkv_raw = torch.cat([bq, bk, bv], dim=0)  # [4608]
            w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
            b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()

            w_o = pad_heads_rows(get_f32(f"{lp}.attention.wo.weight").t())  # [1536, 1152]
            b_o = get_f32(f"{lp}.attention.wo.bias")

            g2 = get_f32(f"{lp}.ffn_norm.weight")
            b2 = get_f32(f"{lp}.ffn_norm.bias")
            w_fc1_raw = pad_k_n(get_f32(f"{lp}.feed_forward.w1.weight").t(), C.S_HIDDEN, C.S_I_PAD)
            b_fc1_raw = pad_vec(get_f32(f"{lp}.feed_forward.w1.bias"), C.S_I_PAD)
            w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
            b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()

            w_fc2 = pad_k_n(get_f32(f"{lp}.feed_forward.w2.weight").t(), C.S_I_PAD, C.S_HIDDEN)
            b_fc2 = get_f32(f"{lp}.feed_forward.w2.bias")
            siglip_layers.append(SiglipLayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

        # Pool2D (input_dim=2304 -> 16 heads x 72 -> 1152)
        pp = f"{vp}.image_pooling_2d"
        w_pq = pad_heads_cols(get_f32(f"{pp}.wq.weight").t() * C.S_Q_SCALE)  # [2304, 1536]
        b_pq = pad_heads_vec(get_f32(f"{pp}.wq.bias") * C.S_Q_SCALE)
        w_pk = pad_heads_cols(get_f32(f"{pp}.wk.weight").t())
        b_pk = pad_heads_vec(get_f32(f"{pp}.wk.bias"))
        w_pv = pad_heads_cols(get_f32(f"{pp}.wv.weight").t())
        b_pv = pad_heads_vec(get_f32(f"{pp}.wv.bias"))
        w_pkv = torch.cat([w_pk, w_pv], dim=1).contiguous()  # [2304, 3072]
        b_pkv = torch.cat([b_pk, b_pv], dim=0).contiguous()
        w_po = pad_heads_rows(get_f32(f"{pp}.wo.weight").t())  # [1536, 1152]
        b_po = get_f32(f"{pp}.wo.bias")

        # SwiGLU ImageProjectorMLP: w2(silu(w1(x)) * w3(x)) -> pack [w3 (up) | w1 (gate)]
        ip = f"{vp}.image_projector"
        w_p_w1 = get_f32(f"{ip}.w1.weight").t()  # [1152, 9728] (gate)
        w_p_w3 = get_f32(f"{ip}.w3.weight").t()  # [1152, 9728] (up)
        w_proj_gu = torch.cat([w_p_w3, w_p_w1], dim=1).contiguous()  # [1152, 19456]
        w_proj_w2 = get_f32(f"{ip}.w2.weight").t().contiguous()  # [9728, 2560]

        # ---------------- Stage 2: Prefix (36L Qwen3-4B)
        tp = "model.model.transformer"
        emb_base = get_bf16(f"{tp}.wte.embedding")  # [154624, 2560]
        emb_new = get_bf16(f"{tp}.wte.new_embedding")  # [128, 2560]
        embed_tokens = torch.cat([emb_base, emb_new], dim=0).contiguous()  # [154752, 2560]
        # Fold wte[IMAGE_PATCH_ID] additive embedding directly into image_projector.w2 output bias!
        b_proj_w2 = embed_tokens[C.IMAGE_PATCH_ID].to(torch.float32).clone()

        prefix_layers: List[PrefixLayerWeights] = []
        for l in range(C.V_L):
            lp = f"{tp}.blocks.{l}"
            g1 = get_f32(f"{lp}.attn_norm.weight")
            w_qkv = (get_f32(f"{lp}.self_attn.att_proj.weight").t() * g1[:, None]).contiguous()  # [2560, 6144]
            q_norm_w_scaled = (get_f32(f"{lp}.self_attn.q_norm.weight") * C.V_Q_SCALE).contiguous()  # [128]
            k_norm_w = get_f32(f"{lp}.self_attn.k_norm.weight").contiguous()  # [128]
            if l < C.V_L - 1:
                w_o = get_f32(f"{lp}.self_attn.attn_out.weight").t().contiguous()  # [4096, 2560]
                g2 = get_f32(f"{lp}.ff_norm.weight")
                # ff_proj already outputs [up (9728) | gate (9728)]!
                w_gu = (get_f32(f"{lp}.mlp.ff_proj.weight").t() * g2[:, None]).contiguous()  # [2560, 19456]
                w_down = get_f32(f"{lp}.mlp.ff_out.weight").t().contiguous()  # [9728, 2560]
            else:
                w_o = w_gu = w_down = None
            prefix_layers.append(PrefixLayerWeights(w_qkv, q_norm_w_scaled, k_norm_w, w_o, w_gu, w_down))

        # ---------------- Stage 3: Action Expert (36L Flow-Matching AdaLN)
        ap = "model.model.action_expert"
        w_ctx_k = get_f32(f"{ap}.context_k_proj.weight").t().contiguous()  # [1024, 768]
        w_ctx_v = get_f32(f"{ap}.context_v_proj.weight").t().contiguous()  # [1024, 768]
        w_act_in = get_f32(f"{ap}.action_embed.weight").t().contiguous()  # [32, 768]
        b_act_in = get_f32(f"{ap}.action_embed.bias").contiguous()  # [768]
        w_act_out = get_f32(f"{ap}.final_layer.linear.weight").t().contiguous()  # [768, 32]
        b_act_out = get_f32(f"{ap}.final_layer.linear.bias").contiguous()  # [32]

        time_w1 = get_f32(f"{ap}.time_embed.1.weight")
        time_b1 = get_f32(f"{ap}.time_embed.1.bias")
        time_w3 = get_f32(f"{ap}.time_embed.3.weight")
        time_b3 = get_f32(f"{ap}.time_embed.3.bias")
        fin_mod_w = get_f32(f"{ap}.final_layer.modulation.linear.weight")
        fin_mod_b = get_f32(f"{ap}.final_layer.modulation.linear.bias")

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_L):
            lp = f"{ap}.blocks.{l}"
            w_sqkv = get_f32(f"{lp}.self_attn.qkv.weight").t().contiguous()  # [768, 2304]
            b_sqkv = get_f32(f"{lp}.self_attn.qkv.bias").contiguous()
            w_so = get_f32(f"{lp}.self_attn.out_proj.weight").t().contiguous()  # [768, 768]
            b_so = get_f32(f"{lp}.self_attn.out_proj.bias").contiguous()
            w_cq = get_f32(f"{lp}.cross_attn.q_proj.weight").t().contiguous()  # [768, 768]
            b_cq = get_f32(f"{lp}.cross_attn.q_proj.bias").contiguous()
            w_co = get_f32(f"{lp}.cross_attn.out_proj.weight").t().contiguous()  # [768, 768]
            b_co = get_f32(f"{lp}.cross_attn.out_proj.bias").contiguous()
            w_up = get_f32(f"{lp}.mlp.up_proj.weight").t()  # [768, 3072]
            b_up = get_f32(f"{lp}.mlp.up_proj.bias").contiguous()
            w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t()  # [768, 3072]
            b_gate = get_f32(f"{lp}.mlp.gate_proj.bias").contiguous()
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()  # [768, 6144]
            w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()  # [3072, 768]
            b_down = get_f32(f"{lp}.mlp.down_proj.bias").contiguous()
            mod_w = get_f32(f"{lp}.modulation.linear.weight")
            mod_b = get_f32(f"{lp}.modulation.linear.bias")
            expert_layers.append(
                ExpertLayerWeights(
                    w_sqkv, b_sqkv, w_so, b_so, w_cq, b_cq, w_co, b_co,
                    w_gu, b_up, b_gate, w_down, b_down, mod_w, mod_b,
                )
            )

    return MolmoAct2FoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        tokenizer_dir=tok_dir,
        config_json=cfg,
        chunk_size=int(cfg.get("chunk_size", C.CHUNK_SIZE)),
        n_action_steps=int(cfg.get("n_action_steps", C.N_ACTION_STEPS)),
        action_dim_raw=action_dim_raw,
        state_dim_raw=int(st_shape[0]),
        num_cameras=int(num_cams),
        default_num_steps=int(cfg.get("num_inference_steps") or C.DEFAULT_NUM_STEPS),
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        siglip_layers=siglip_layers,
        w_pq=w_pq,
        b_pq=b_pq,
        w_pkv=w_pkv,
        b_pkv=b_pkv,
        w_po=w_po,
        b_po=b_po,
        w_proj_gu=w_proj_gu,
        w_proj_w2=w_proj_w2,
        b_proj_w2=b_proj_w2,
        embed_tokens=embed_tokens,
        prefix_layers=prefix_layers,
        w_ctx_k=w_ctx_k,
        w_ctx_v=w_ctx_v,
        w_act_in=w_act_in,
        b_act_in=b_act_in,
        expert_layers=expert_layers,
        w_act_out=w_act_out,
        b_act_out=b_act_out,
        time_w1=time_w1,
        time_b1=time_b1,
        time_w3=time_w3,
        time_b3=time_b3,
        fin_mod_w=fin_mod_w,
        fin_mod_b=fin_mod_b,
        state_q01=state_q01,
        state_q99=state_q99,
        state_mask=state_mask,
        action_q01=action_q01,
        action_q99=action_q99,
        action_mask=action_mask,
    )


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, Any]],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack a sequence of matmul ops into one 8-bank striped ``[8, T_per_bank, 32, 32]`` arena."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_pairs, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn.to(dtype))
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_pairs * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = 2 * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=dtype)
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


def pack_direct_regions(
    regions: Sequence[List[torch.Tensor]],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack a list of item regions into one ``[8, T_per_bank, 32, 32]`` bank-striped arena."""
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
