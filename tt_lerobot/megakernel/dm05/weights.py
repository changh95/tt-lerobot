"""DM0.5 checkpoint weight loader, exact algebraic folding, and 8-bank Blackhole arena packing.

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
    """``[N]`` -> ``[Nt, 32, 32]`` (each row of tile j equals ``v[32j:32j+32]``)."""
    n = v.numel()
    assert n % TILE == 0, n
    return v.reshape(n // TILE, 1, TILE).expand(-1, TILE, TILE).contiguous()


def _pad_heads_out(w: torch.Tensor, heads: int, dh: int, dhp: int) -> torch.Tensor:
    """Pad head dim of ``[heads*dh, K]`` weight to ``[heads*dhp, K]``."""
    k = w.shape[1]
    out = torch.zeros(heads, dhp, k, dtype=w.dtype)
    out[:, :dh, :] = w.reshape(heads, dh, k)
    return out.reshape(heads * dhp, k)


def _pad_heads_vec(b: torch.Tensor, heads: int, dh: int, dhp: int) -> torch.Tensor:
    out = torch.zeros(heads, dhp, dtype=b.dtype)
    out[:, :dh] = b.reshape(heads, dh)
    return out.reshape(-1)


@dataclass
class SigLIPLayerWeights:
    """Folded SigLIP-1152 layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [1152, 4608] (LN1 gamma folded; Q scaled by 1/sqrt(72); HD 72->96)
    b_qkv: torch.Tensor  # [4608]
    w_o: torch.Tensor  # [1536, 1152] (HD 72->96)
    b_o: torch.Tensor  # [1152]
    w_fc1: torch.Tensor  # [1152, 4352] (LN2 gamma folded; 4304->4352)
    b_fc1: torch.Tensor  # [4352]
    w_fc2: torch.Tensor  # [4352, 1152]
    b_fc2: torch.Tensor  # [1152]


@dataclass
class VLMLayerWeights:
    """Folded Gemma3-4B VLM layer weights (``W`` stored as ``[K, N]`` fp32)."""

    is_full_attn: bool
    w_qkv: torch.Tensor  # [2560, 4096] (input_layernorm (1+w) folded; [Q(2048)|K(1024)|V(1024)])
    q_norm_w_scaled: torch.Tensor  # [256] = (1 + q_norm.weight) * 0.0625
    k_norm_w: torch.Tensor  # [256] = (1 + k_norm.weight)
    w_o: torch.Tensor  # [2048, 2560]
    post_attn_ln_w: torch.Tensor  # [2560] = (1 + post_attention_layernorm.weight)
    w_gu: torch.Tensor  # [2560, 20480] (pre_feedforward_layernorm (1+w) folded; [up(10240)|gate(10240)])
    w_down: torch.Tensor  # [10240, 2560]
    post_mlp_ln_w: torch.Tensor  # [2560] = (1 + post_feedforward_layernorm.weight)


@dataclass
class ExpertLayerWeights:
    """Gemma3-1B AdaRMSNorm Action Expert layer weights (``W`` stored as ``[K, N]`` fp32)."""

    is_full_attn: bool
    w_qkv: torch.Tensor  # [1024, 4096] ([Q(2048)|K(1024)|V(1024)])
    q_norm_w_scaled: torch.Tensor  # [256] = (1 + q_norm.weight) * 0.0625
    k_norm_w: torch.Tensor  # [256] = (1 + k_norm.weight)
    w_o: torch.Tensor  # [2048, 1024]
    post_attn_ln_w: torch.Tensor  # [1024] = (1 + post_attention_layernorm.weight)
    w_gu: torch.Tensor  # [1024, 8192] ([up(4096)|gate(4096)])
    w_down: torch.Tensor  # [4096, 1024]
    post_mlp_ln_w: torch.Tensor  # [1024] = (1 + post_feedforward_layernorm.weight)
    # Time modulators (kept on host to precompute MOD_TAB per Euler schedule!)
    w_in_mod: torch.Tensor  # [3072, 1024]
    b_in_mod: torch.Tensor  # [3072]
    w_mlp_mod: torch.Tensor  # [3072, 1024]
    b_mlp_mod: torch.Tensor  # [3072]


@dataclass
class DM05FoldedWeights:
    """All weights of DM0.5 loaded and algebraically folded in anonymous host RAM."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    action_dim_raw: int
    state_dim_raw: int
    num_cameras: int
    image_keys: List[str]
    add_state: bool
    # Stage 1: Vision (SigLIP-1152 27L + PostLN + AvgPool2x2 + mm_soft_emb_norm + mm_input_projection)
    w_patch: torch.Tensor  # [608, 1152]
    pos_plus_b_patch: torch.Tensor  # [1024, 1152]
    siglip_layers: List[SigLIPLayerWeights]
    post_ln_w: torch.Tensor  # [1152] (applied right after PostLN before 2x2 AvgPool!)
    post_ln_b: torch.Tensor  # [1152]
    w_proj_folded: torch.Tensor  # [1152, 2560] = (1 + mm_soft_emb_norm.weight)[:, None] * mm_input_projection_weight
    # Stage 2: Prefix (Gemma3-4B 34L)
    embed_tokens: torch.Tensor  # [262208, 2560] bf16
    vlm_layers: List[VLMLayerWeights]
    # Stage 3: Action Expert (Gemma3-1B 34L + AdaRMSNorm modulators)
    w_action_in_masked: torch.Tensor  # [32, 1024] (rows action_dim_raw..31 zeroed for exact action_dim_mask!)
    b_action_in: torch.Tensor  # [1024]
    w_action_out: torch.Tensor  # [1024, 32]
    b_action_out: torch.Tensor  # [32]
    w_time_in: torch.Tensor  # [1024, 1024]
    b_time_in: torch.Tensor  # [1024]
    w_time_out: torch.Tensor  # [1024, 1024]
    b_time_out: torch.Tensor  # [1024]
    w_final_mod: torch.Tensor  # [3072, 1024]
    b_final_mod: torch.Tensor  # [3072]
    expert_layers: List[ExpertLayerWeights]
    # Quantile normalization stats (from policy_preprocessor / postprocessor safetensors)
    state_q01: Optional[torch.Tensor] = None
    state_q99: Optional[torch.Tensor] = None
    action_q01: Optional[torch.Tensor] = None
    action_q99: Optional[torch.Tensor] = None

    def precompute_step_mod_table(self, num_steps: int, dt: Optional[float] = None) -> torch.Tensor:
        """Precompute AdaRMSNorm modulation vectors for all ``num_steps`` Euler steps.

        Returns tensor of shape ``[num_steps, 34 * 6 + 2, 1024]`` fp32:
          For each layer ``l in 0..33`` (stride 6 starting at ``6*l``):
            +0: ``s1_in  = 1.0 + scale_in``
            +1: ``sh_in  = shift_in``
            +2: ``gw_att = (1.0 + post_attn_ln_w) * gate_in``
            +3: ``s1_mlp = 1.0 + scale_mlp``
            +4: ``sh_mlp = shift_mlp``
            +5: ``gw_mlp = (1.0 + post_mlp_ln_w) * gate_mlp``
          Final norm (indices ``204, 205``):
            204: ``s1_fin = 1.0 + scale_fin``
            205: ``sh_fin = shift_fin``
        """
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        n_vecs = C.E_L * 6 + 2  # 206 vectors of length 1024 per step
        tab = torch.zeros(num_steps, n_vecs, C.E_HIDDEN, dtype=torch.float32)

        # Match PyTorch bf16 precision inside time_mlp & modulators
        w_ti = self.w_time_in.to(torch.bfloat16)
        b_ti = self.b_time_in.to(torch.bfloat16)
        w_to = self.w_time_out.to(torch.bfloat16)
        b_to = self.b_time_out.to(torch.bfloat16)

        for s in range(num_steps):
            # Exact match to core/modeling.py: time_tensor is bf16 scalar t_val
            t_val = float(torch.tensor(1.0 + s * step_dt, dtype=torch.bfloat16).item())
            te = C.posemb_sincos(t_val, C.E_HIDDEN, C.MIN_PERIOD, C.MAX_PERIOD).to(torch.bfloat16)
            cond = F.silu(F.linear(te, w_ti, b_ti))
            cond = F.silu(F.linear(cond, w_to, b_to))

            for l, lay in enumerate(self.expert_layers):
                m_in = F.linear(cond, lay.w_in_mod.to(torch.bfloat16), lay.b_in_mod.to(torch.bfloat16)).float()
                sc_in, sh_in, gt_in = torch.chunk(m_in, 3, dim=-1)
                m_mlp = F.linear(cond, lay.w_mlp_mod.to(torch.bfloat16), lay.b_mlp_mod.to(torch.bfloat16)).float()
                sc_mlp, sh_mlp, gt_mlp = torch.chunk(m_mlp, 3, dim=-1)

                base = 6 * l
                tab[s, base + 0] = 1.0 + sc_in
                tab[s, base + 1] = sh_in
                tab[s, base + 2] = lay.post_attn_ln_w * gt_in
                tab[s, base + 3] = 1.0 + sc_mlp
                tab[s, base + 4] = sh_mlp
                tab[s, base + 5] = lay.post_mlp_ln_w * gt_mlp

            m_fin = F.linear(cond, self.w_final_mod.to(torch.bfloat16), self.b_final_mod.to(torch.bfloat16)).float()
            sc_fin, sh_fin, _ = torch.chunk(m_fin, 3, dim=-1)
            tab[s, C.E_L * 6 + 0] = 1.0 + sc_fin
            tab[s, C.E_L * 6 + 1] = sh_fin

        return tab


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_or_dir)


def load_dm05_weights(repo_or_dir: str = "lerobot/dm05_libero") -> DM05FoldedWeights:
    """Load, clone out of mmap, and algebraically fold all DM0.5 weights."""
    snap = resolve_snapshot(repo_or_dir)
    snap_path = Path(snap)
    cfg = json.loads((snap_path / "config.json").read_text())

    # Load quantile normalization statistics
    state_q01 = state_q99 = action_q01 = action_q99 = None
    for st_name in (
        "policy_preprocessor_step_4_normalizer_processor.safetensors",
        "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    ):
        p = snap_path / st_name
        if p.exists():
            with safe_open(str(p), framework="pt") as f:
                keys = set(f.keys())
                if "observation.state.q01" in keys:
                    state_q01 = f.get_tensor("observation.state.q01").float().clone()
                    state_q99 = f.get_tensor("observation.state.q99").float().clone()
                if "action.q01" in keys:
                    action_q01 = f.get_tensor("action.q01").float().clone()
                    action_q99 = f.get_tensor("action.q99").float().clone()

    in_feats = cfg.get("input_features", {})
    image_keys = list(cfg.get("image_keys") or sorted(k for k, v in in_feats.items() if v.get("type") == "VISUAL"))
    if not image_keys:
        image_keys = ["observation.images.front", "observation.images.wrist"]
    num_cams = len(image_keys)
    st_shape = in_feats.get("observation.state", {}).get("shape", [8])
    act_shape = cfg.get("output_features", {}).get("action", {}).get("shape", [7])
    action_dim_raw = int(act_shape[0])
    state_dim_raw = int(st_shape[0])
    chunk_size = int(cfg.get("chunk_size", 10))
    n_action_steps = int(cfg.get("n_action_steps", chunk_size))
    add_state = bool(cfg.get("add_state", False))

    sig_scale = 1.0 / math.sqrt(float(C.S_HD_RAW))

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:
        all_keys = set(f.keys())

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: Vision (SigLIP-1152, 27L)
        vp = "model.model.vlm.model.vision_tower.vision_model"
        conv = get_f32(f"{vp}.embeddings.patch_embedding.weight")  # [1152, 3, 14, 14]
        pw = conv.reshape(C.S_HIDDEN, -1).t().contiguous()  # [588, 1152]
        w_patch = torch.zeros(C.S_KP * TILE, C.S_HIDDEN, dtype=torch.float32)
        w_patch[: pw.shape[0], :] = pw
        b_patch = get_f32(f"{vp}.embeddings.patch_embedding.bias")
        pos_emb = get_f32(f"{vp}.embeddings.position_embedding.weight")  # [1024, 1152]
        pos_plus_b_patch = (pos_emb + b_patch[None, :]).contiguous()

        siglip_layers: List[SigLIPLayerWeights] = []
        for l in range(C.S_L):
            lp = f"{vp}.encoder.layers.{l}"
            g1 = get_f32(f"{lp}.layer_norm1.weight")
            b1 = get_f32(f"{lp}.layer_norm1.bias")
            wq = _pad_heads_out(get_f32(f"{lp}.self_attn.q_proj.weight"), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD) * sig_scale
            wk = _pad_heads_out(get_f32(f"{lp}.self_attn.k_proj.weight"), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD)
            wv = _pad_heads_out(get_f32(f"{lp}.self_attn.v_proj.weight"), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD)
            bq = _pad_heads_vec(get_f32(f"{lp}.self_attn.q_proj.bias"), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD) * sig_scale
            bk = _pad_heads_vec(get_f32(f"{lp}.self_attn.k_proj.bias"), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD)
            bv = _pad_heads_vec(get_f32(f"{lp}.self_attn.v_proj.bias"), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD)
            w_qkv_raw = torch.cat([wq, wk, wv], dim=0).t().contiguous()  # [1152, 4608]
            b_qkv_raw = torch.cat([bq, bk, bv], dim=0)
            w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
            b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()

            wo_raw = get_f32(f"{lp}.self_attn.out_proj.weight")  # [1152, 1152]
            w_o = _pad_heads_out(wo_raw.t().contiguous(), C.S_HEADS, C.S_HD_RAW, C.S_HD_PAD)  # [1536, 1152]
            b_o = get_f32(f"{lp}.self_attn.out_proj.bias")

            g2 = get_f32(f"{lp}.layer_norm2.weight")
            b2 = get_f32(f"{lp}.layer_norm2.bias")
            fc1_raw = get_f32(f"{lp}.mlp.fc1.weight").t()  # [1152, 4304]
            w_fc1_raw = torch.zeros(C.S_HIDDEN, C.S_I_PAD, dtype=torch.float32)
            w_fc1_raw[:, : C.S_I_RAW] = fc1_raw
            b_fc1_raw = torch.zeros(C.S_I_PAD, dtype=torch.float32)
            b_fc1_raw[: C.S_I_RAW] = get_f32(f"{lp}.mlp.fc1.bias")
            w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
            b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()

            fc2_raw = get_f32(f"{lp}.mlp.fc2.weight").t()  # [4304, 1152]
            w_fc2 = torch.zeros(C.S_I_PAD, C.S_HIDDEN, dtype=torch.float32)
            w_fc2[: C.S_I_RAW, :] = fc2_raw
            b_fc2 = get_f32(f"{lp}.mlp.fc2.bias")

            siglip_layers.append(SigLIPLayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

        post_ln_w = get_f32(f"{vp}.post_layernorm.weight")
        post_ln_b = get_f32(f"{vp}.post_layernorm.bias")

        mp = "model.model.vlm.model.multi_modal_projector"
        mm_norm_w = 1.0 + get_f32(f"{mp}.mm_soft_emb_norm.weight")  # [1152]
        mm_proj_w = get_f32(f"{mp}.mm_input_projection_weight")  # [1152, 2560]
        w_proj_folded = (mm_norm_w[:, None] * mm_proj_w).contiguous()

        # ---------------- Stage 2: Prefix (Gemma3-4B, 34L)
        # Note: DM05 drops tied embed_tokens on save; weight is stored at model.model.vlm.lm_head.weight
        emb_key = (
            "model.model.vlm.model.language_model.embed_tokens.weight"
            if "model.model.vlm.model.language_model.embed_tokens.weight" in all_keys
            else "model.model.vlm.lm_head.weight"
        )
        embed_tokens = get_bf16(emb_key)  # [262208, 2560]

        lm_p = "model.model.vlm.model.language_model"
        vlm_layers: List[VLMLayerWeights] = []
        for l in range(C.V_L):
            lp = f"{lm_p}.layers.{l}"
            g_in = 1.0 + get_f32(f"{lp}.input_layernorm.weight")
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t()  # [2560, 2048]
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()  # [2560, 1024]
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()  # [2560, 1024]
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g_in[:, None]).contiguous()
            q_norm_w_scaled = (1.0 + get_f32(f"{lp}.self_attn.q_norm.weight")) * C.V_ATTN_SCALE
            k_norm_w = 1.0 + get_f32(f"{lp}.self_attn.k_norm.weight")
            w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()
            post_attn_ln_w = 1.0 + get_f32(f"{lp}.post_attention_layernorm.weight")

            g_pre_mlp = 1.0 + get_f32(f"{lp}.pre_feedforward_layernorm.weight")
            w_up = get_f32(f"{lp}.mlp.up_proj.weight").t() * g_pre_mlp[:, None]
            w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t() * g_pre_mlp[:, None]
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()  # [2560, 20480] = [up | gate]
            w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
            post_mlp_ln_w = 1.0 + get_f32(f"{lp}.post_feedforward_layernorm.weight")

            vlm_layers.append(
                VLMLayerWeights(
                    is_full_attn=C.LAYER_IS_FULL[l],
                    w_qkv=w_qkv,
                    q_norm_w_scaled=q_norm_w_scaled,
                    k_norm_w=k_norm_w,
                    w_o=w_o,
                    post_attn_ln_w=post_attn_ln_w,
                    w_gu=w_gu,
                    w_down=w_down,
                    post_mlp_ln_w=post_mlp_ln_w,
                )
            )

        # ---------------- Stage 3: Action Expert (Gemma3-1B AdaRMSNorm, 34L)
        ae_p = "model.model.action_expert"
        w_in_raw = get_f32("model.model.action_in_proj.weight").t().contiguous()  # [32, 1024]
        # Exact action_dim_mask: zero rows action_dim_raw..31 so x_t * mask @ W_in == x_t @ W_in_masked!
        w_action_in_masked = w_in_raw.clone()
        w_action_in_masked[action_dim_raw:, :] = 0.0
        b_action_in = get_f32("model.model.action_in_proj.bias")  # [1024]
        w_action_out = get_f32("model.model.action_out_proj.weight").t().contiguous()  # [1024, 32]
        b_action_out = get_f32("model.model.action_out_proj.bias")  # [32]

        w_time_in = get_f32("model.model.time_mlp_in.weight")
        b_time_in = get_f32("model.model.time_mlp_in.bias")
        w_time_out = get_f32("model.model.time_mlp_out.weight")
        b_time_out = get_f32("model.model.time_mlp_out.bias")
        w_final_mod = get_f32(f"{ae_p}.final_time_modulator.weight")
        b_final_mod = get_f32(f"{ae_p}.final_time_modulator.bias")

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_L):
            lp = f"{ae_p}.layers.{l}"
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t()  # [1024, 2048]
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()  # [1024, 1024]
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()  # [1024, 1024]
            w_qkv = torch.cat([wq, wk, wv], dim=1).contiguous()
            q_norm_w_scaled = (1.0 + get_f32(f"{lp}.self_attn.q_norm.weight")) * C.E_ATTN_SCALE
            k_norm_w = 1.0 + get_f32(f"{lp}.self_attn.k_norm.weight")
            w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()
            post_attn_ln_w = 1.0 + get_f32(f"{lp}.post_attention_layernorm.weight")

            w_up = get_f32(f"{lp}.mlp.up_proj.weight").t()
            w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t()
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()  # [1024, 8192] = [up | gate]
            w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
            post_mlp_ln_w = 1.0 + get_f32(f"{lp}.post_feedforward_layernorm.weight")

            w_in_mod = get_f32(f"{ae_p}.input_time_modulators.{l}.weight")
            b_in_mod = get_f32(f"{ae_p}.input_time_modulators.{l}.bias")
            w_mlp_mod = get_f32(f"{ae_p}.mlp_time_modulators.{l}.weight")
            b_mlp_mod = get_f32(f"{ae_p}.mlp_time_modulators.{l}.bias")

            expert_layers.append(
                ExpertLayerWeights(
                    is_full_attn=C.LAYER_IS_FULL[l],
                    w_qkv=w_qkv,
                    q_norm_w_scaled=q_norm_w_scaled,
                    k_norm_w=k_norm_w,
                    w_o=w_o,
                    post_attn_ln_w=post_attn_ln_w,
                    w_gu=w_gu,
                    w_down=w_down,
                    post_mlp_ln_w=post_mlp_ln_w,
                    w_in_mod=w_in_mod,
                    b_in_mod=b_in_mod,
                    w_mlp_mod=w_mlp_mod,
                    b_mlp_mod=b_mlp_mod,
                )
            )

    return DM05FoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        action_dim_raw=action_dim_raw,
        state_dim_raw=state_dim_raw,
        num_cameras=num_cams,
        image_keys=image_keys,
        add_state=add_state,
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        siglip_layers=siglip_layers,
        post_ln_w=post_ln_w,
        post_ln_b=post_ln_b,
        w_proj_folded=w_proj_folded,
        embed_tokens=embed_tokens,
        vlm_layers=vlm_layers,
        w_action_in_masked=w_action_in_masked,
        b_action_in=b_action_in,
        w_action_out=w_action_out,
        b_action_out=b_action_out,
        w_time_in=w_time_in,
        b_time_in=b_time_in,
        w_time_out=w_time_out,
        b_time_out=b_time_out,
        w_final_mod=w_final_mod,
        b_final_mod=b_final_mod,
        expert_layers=expert_layers,
        state_q01=state_q01,
        state_q99=state_q99,
        action_q01=action_q01,
        action_q99=action_q99,
    )


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, Any]],
) -> torch.Tensor:
    """Pack a sequence of matmul ops into one 8-bank striped ``[8, T_per_bank, 32, 32]`` bf16 arena.

    Each entry is ``(w_kn [K, N], np_pairs, piece, pair_col_fn)``.
    Global page ``g = p * nq + q`` (``p in 0..np-1``, ``q in 0..nq-1``) holds ``2 * piece`` tiles:
    for ``k in 0..piece-1``, ``[W(q*piece+k, col(p,0)), W(q*piece+k, col(p,1))]``.
    Bank striping: page ``g`` -> bank ``g % 8``, slot ``g // 8`` within the op's bank-aligned region.
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_pairs, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn.to(torch.bfloat16))  # [Kt, Nt, 32, 32]
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_pairs * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = 2 * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=torch.bfloat16)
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


def pack_general_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, int, Any]],
) -> torch.Tensor:
    """Pack matmul ops with arbitrary ``ct in {1, 2, 4}`` into 8-bank striped ``[8, T_per_bank, 32, 32]`` fp32 arena."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_blocks, ct, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn)
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_blocks * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = ct * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=torch.float32)
        for p in range(np_blocks):
            cols = [col_fn(p, t) for t in range(ct)]
            for q in range(nq):
                g = p * nq + q
                b = g % N_DRAM_BANKS
                s = g // N_DRAM_BANKS
                k0 = q * piece
                k1 = k0 + piece
                for t in range(ct):
                    region[b, s, t::ct] = wt[k0:k1, cols[t]]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def pack_direct_regions(regions: Sequence[List[torch.Tensor]], *, dtype=torch.bfloat16) -> torch.Tensor:
    """Pack direct per-item tile blocks across 8 DRAM banks (Stage 3 ``DM05_EXPERT``)."""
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
