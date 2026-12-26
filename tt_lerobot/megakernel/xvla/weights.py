"""X-VLA checkpoint weight loader, exact algebraic norm/scale folding, and tile packing.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of
the file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
Supports both vendored (Microsoft remote-code Florence-2, used by ``lerobot/xvla-libero`` &
``lerobot/xvla-base``) and native ``transformers`` Florence-2 safetensors key layouts.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

from tt_lerobot.megakernel.common import TILE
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


# ----------------------------------------------------------------------------- Stage 1: DaViT
@dataclass
class DaViTSpatialBlockWeights:
    """One DaViT SpatialBlock: dwconv1 -> LN1 -> WindowAttn -> dwconv2 -> LN2(folded) -> FFN."""

    dw1_w: torch.Tensor  # [C, 3, 3] with +1.0 folded into center tap [:, 1, 1]
    dw1_b: torch.Tensor  # [C]
    ln1_g: torch.Tensor  # [C] (applied explicitly BEFORE 0-padding into 12x12 windows!)
    ln1_b: torch.Tensor  # [C]
    w_qkv: torch.Tensor  # [C, 3*C] (Q scaled by 1/sqrt(32); layout [Q | K | V])
    b_qkv: torch.Tensor  # [3*C]    (Q bias scaled by 1/sqrt(32))
    w_proj: torch.Tensor  # [C, C]
    b_proj: torch.Tensor  # [C]
    dw2_w: torch.Tensor  # [C, 3, 3] with +1.0 folded into center tap
    dw2_b: torch.Tensor  # [C]
    w_fc1: torch.Tensor  # [C, 4*C] (LN2 gamma folded!)
    b_fc1: torch.Tensor  # [4*C]    (LN2 beta @ W_fc1 + b_fc1 folded!)
    w_fc2: torch.Tensor  # [4*C, C]
    b_fc2: torch.Tensor  # [C]


@dataclass
class DaViTChannelBlockWeights:
    """One DaViT ChannelBlock: dwconv1 -> LN1(folded) -> ChannelAttn -> dwconv2 -> LN2(folded) -> FFN."""

    dw1_w: torch.Tensor  # [C, 3, 3] with +1.0 folded into center tap
    dw1_b: torch.Tensor  # [C]
    w_qkv: torch.Tensor  # [C, 3*C] (LN1 gamma folded; Q scaled by 1/sqrt(H*W))
    b_qkv: torch.Tensor  # [3*C]    (LN1 beta folded; Q scaled by 1/sqrt(H*W))
    w_proj: torch.Tensor  # [C, C]
    b_proj: torch.Tensor  # [C]
    dw2_w: torch.Tensor  # [C, 3, 3] with +1.0 folded into center tap
    dw2_b: torch.Tensor  # [C]
    w_fc1: torch.Tensor  # [C, 4*C] (LN2 gamma folded!)
    b_fc1: torch.Tensor  # [4*C]    (LN2 beta folded!)
    w_fc2: torch.Tensor  # [4*C, C]
    b_fc2: torch.Tensor  # [C]


@dataclass
class DaViTStageWeights:
    stage_idx: int
    h: int
    w: int
    dim: int
    num_heads: int
    conv_w: torch.Tensor  # stage 0: [160, 256] linear; stages 1..3: [Cout, Cin, 3, 3]
    conv_b: torch.Tensor  # [Cout]
    conv_norm_g: torch.Tensor  # stage 0: post-LN [256]; stages 1..3: pre-LN [Cin]
    conv_norm_b: torch.Tensor
    blocks: List[Tuple[DaViTSpatialBlockWeights, DaViTChannelBlockWeights]]


# ----------------------------------------------------------------------------- Stage 2: BART Encoder
@dataclass
class BARTLayerWeights:
    """One Post-LN Florence-2 BART Encoder layer (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [1024, 3072] (Q scaled by 1/8; layout [Q | K | V])
    b_qkv: torch.Tensor  # [3072]
    w_o: torch.Tensor  # [1024, 1024]
    b_o: torch.Tensor  # [1024]
    sa_ln_g: torch.Tensor  # [1024]
    sa_ln_b: torch.Tensor  # [1024]
    w_fc1: torch.Tensor  # [1024, 4096]
    b_fc1: torch.Tensor  # [4096]
    w_fc2: torch.Tensor  # [4096, 1024]
    b_fc2: torch.Tensor  # [1024]
    fin_ln_g: torch.Tensor  # [1024]
    fin_ln_b: torch.Tensor  # [1024]


# ----------------------------------------------------------------------------- Stage 3: SoftPromptedTransformer
@dataclass
class SPTLayerWeights:
    """One Pre-LN SoftPromptedTransformer block (LN1 & LN2 gamma/beta folded!)."""

    w_qkv: torch.Tensor  # [1024, 3072] (LN1 gamma folded; Q scaled by 1/8; layout [Q | K | V])
    b_qkv: torch.Tensor  # [3072]       (LN1 beta folded; Q scaled by 1/8)
    w_o: torch.Tensor  # [1024, 1024]
    b_o: torch.Tensor  # [1024]
    w_fc1: torch.Tensor  # [1024, 4096] (LN2 gamma folded)
    b_fc1: torch.Tensor  # [4096]       (LN2 beta folded)
    w_fc2: torch.Tensor  # [4096, 1024]
    b_fc2: torch.Tensor  # [1024]


@dataclass
class XVLAFoldedWeights:
    """All weights of X-VLA loaded in anonymous host RAM with exact algebraic folding."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    preprocessor_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    default_domain_id: int
    default_prompt_len: int
    num_cameras: int
    num_views: int

    # Stage 1: DaViT + MultiModalProjector
    davit_stages: List[DaViTStageWeights]
    mmp_pos_plus_temp: torch.Tensor  # [7, 7, 2048] (image_pos_embed(7,7) + visual_temporal_embed[0])
    mmp_proj_w: torch.Tensor  # [2048, 1024]
    mmp_norm_g: torch.Tensor  # [1024]
    mmp_norm_b: torch.Tensor  # [1024]

    # Stage 2: BART Encoder + VLM/Aux Projections
    embed_tokens: torch.Tensor  # [51289, 1024] float32 (kept on host for cached text lookup)
    bart_embed_positions: torch.Tensor  # [4098, 1024] float32 (offset = 2!)
    bart_ln_emb_g: torch.Tensor  # [1024]
    bart_ln_emb_b: torch.Tensor  # [1024]
    bart_layers: List[BARTLayerWeights]
    vlm_proj_w: torch.Tensor  # [1024, 1024]
    vlm_proj_b: torch.Tensor  # [1024]
    aux_proj_w: torch.Tensor  # [1024, 1024]
    aux_proj_b: torch.Tensor  # [1024]

    # Stage 3: SoftPromptedTransformer (all 30 domains preserved for runtime domain switching!)
    spt_pos_emb: torch.Tensor  # [512, 1024]
    soft_prompt_hub: torch.Tensor  # [30, 32, 1024]
    action_enc_w: torch.Tensor  # [30, 72, 1024] ([act(20), proprio(20), time(32)] -> 1024)
    action_enc_b: torch.Tensor  # [30, 1024]
    action_dec_w_folded: torch.Tensor  # [30, 1024, 32] (final norm gamma folded, padded 20->32!)
    action_dec_b_folded: torch.Tensor  # [30, 32]       (final norm beta folded, padded 20->32!)
    spt_layers: List[SPTLayerWeights]

    def domain_action_weights(self, domain_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(w_act_32, w_prop_32, w_time_32, b_enc)`` for ``domain_id`` with gripper rows (9,19) zeroed."""
        d = int(domain_id)
        w_full = self.action_enc_w[d]  # [72, 1024]
        w_act = torch.zeros(TILE, C.SPT_D, dtype=torch.float32)
        w_act[: C.DIM_ACTION, :] = w_full[: C.DIM_ACTION, :]
        # Algebraic EE6D preprocess: zero rows 9 & 19 so x_t @ w_act automatically masks gripper channels!
        for gi in C.EE6D_GRIPPER_IDX:
            w_act[gi, :] = 0.0

        w_prop = torch.zeros(TILE, C.SPT_D, dtype=torch.float32)
        w_prop[: C.DIM_PROPRIO, :] = w_full[C.DIM_ACTION : C.DIM_ACTION + C.DIM_PROPRIO, :]
        for gi in C.EE6D_GRIPPER_IDX:
            w_prop[gi, :] = 0.0

        w_time = w_full[C.DIM_ACTION + C.DIM_PROPRIO :, :].contiguous()  # [32, 1024]
        b_enc = self.action_enc_b[d].contiguous()  # [1024]
        return w_act, w_prop, w_time, b_enc

    def step_biases(self, domain_id: int, num_steps: int) -> torch.Tensor:
        """Compute ``[num_steps, 1024]`` per-step ``time_emb(t_s) @ W_time + b_enc`` for ``s = 0..num_steps-1``."""
        _, _, w_time, b_enc = self.domain_action_weights(domain_id)
        out = torch.zeros(num_steps, C.SPT_D, dtype=torch.float32)
        for s in range(num_steps):
            t_val = float(num_steps - s) / float(num_steps)
            te = C.timestep_embedding(t_val, C.DIM_TIME)
            out[s] = te @ w_time + b_enc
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


def load_xvla_weights(repo_or_dir: str = "lerobot/xvla-libero") -> XVLAFoldedWeights:
    """Load, clone out of mmap, and algebraically fold all X-VLA weights."""
    snap = resolve_snapshot(repo_or_dir)
    cfg = json.loads((Path(snap) / "config.json").read_text())
    pre_path = Path(snap) / "policy_preprocessor.json"
    pre_cfg = json.loads(pre_path.read_text()) if pre_path.exists() else {}

    # Detect default domain_id & prompt length from policy_preprocessor.json
    default_domain_id = 0
    default_prompt_len = 50
    for st in pre_cfg.get("steps", []):
        if st.get("registry_name") == "xvla_add_domain_id":
            default_domain_id = int(st.get("config", {}).get("domain_id", 0))
        elif st.get("registry_name") == "tokenizer_processor":
            default_prompt_len = int(st.get("config", {}).get("max_length", 50))

    in_feats = cfg.get("input_features", {})
    vis_keys = [k for k, v in in_feats.items() if v.get("type") == "VISUAL"]
    real_vis_keys = [k for k in vis_keys if "empty_camera" not in k]
    num_cameras = len(real_vis_keys) or 2
    # Exact match to XVLAConfig.validate_features():
    empty_cams = int(cfg.get("empty_cameras", 0))
    cfg_views = cfg.get("num_image_views")
    num_views = len(vis_keys) + empty_cams
    if cfg_views is not None:
        num_views = max(int(cfg_views), num_views)

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:
        all_keys = set(f.keys())
        vendored = ("model.vlm.image_projection" in all_keys) or any(
            k.startswith("model.vlm.language_model.model.") for k in all_keys
        )

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def pick(vend_k: str, nat_k: str) -> torch.Tensor:
            return get_f32(vend_k if vendored else nat_k)

        # ---------------- Stage 1: DaViT
        davit_stages: List[DaViTStageWeights] = []
        win_q_scale = 1.0 / math.sqrt(32.0)  # head_dim = 32 across all 4 stages!

        for s_idx in range(4):
            dim = C.DAVIT_DIMS[s_idx]
            h = w = C.DAVIT_HW[s_idx]
            nh = C.DAVIT_HEADS[s_idx]
            chan_q_scale = 1.0 / math.sqrt(float(h * w))

            cw = pick(
                f"model.vlm.vision_tower.convs.{s_idx}.proj.weight",
                f"model.vlm.vision_tower.convs.{s_idx}.conv.weight",
            )
            cb = pick(
                f"model.vlm.vision_tower.convs.{s_idx}.proj.bias",
                f"model.vlm.vision_tower.convs.{s_idx}.conv.bias",
            )
            cng = get_f32(f"model.vlm.vision_tower.convs.{s_idx}.norm.weight")
            cnb = get_f32(f"model.vlm.vision_tower.convs.{s_idx}.norm.bias")
            if s_idx == 0:
                # [256, 3, 7, 7] -> [147, 256] padded to [160, 256]
                cw = pad_k_n(cw.reshape(dim, -1).t().contiguous(), 160, dim)

            stage_blocks: List[Tuple[DaViTSpatialBlockWeights, DaViTChannelBlockWeights]] = []
            for b_idx in range(C.DAVIT_DEPTHS[s_idx]):
                # --- SpatialBlock
                sp = f"model.vlm.vision_tower.blocks.{s_idx}.{b_idx}.spatial_block"
                dw1_w = pick(f"{sp}.conv1.fn.dw.weight", f"{sp}.conv1.weight").squeeze(1).contiguous()
                dw1_w[:, 1, 1] += 1.0  # fold residual +x!
                dw1_b = pick(f"{sp}.conv1.fn.dw.bias", f"{sp}.conv1.bias")

                ln1_g = pick(f"{sp}.window_attn.norm.weight", f"{sp}.norm1.weight")
                ln1_b = pick(f"{sp}.window_attn.norm.bias", f"{sp}.norm1.bias")
                wqkv = pick(f"{sp}.window_attn.fn.qkv.weight", f"{sp}.window_attn.qkv.weight").t().contiguous()
                bqkv = pick(f"{sp}.window_attn.fn.qkv.bias", f"{sp}.window_attn.qkv.bias")
                # Scale Q slice [0:dim] by 1/sqrt(32)!
                wqkv[:, :dim] *= win_q_scale
                bqkv[:dim] *= win_q_scale

                wproj = pick(f"{sp}.window_attn.fn.proj.weight", f"{sp}.window_attn.proj.weight").t().contiguous()
                bproj = pick(f"{sp}.window_attn.fn.proj.bias", f"{sp}.window_attn.proj.bias")

                dw2_w = pick(f"{sp}.conv2.fn.dw.weight", f"{sp}.conv2.weight").squeeze(1).contiguous()
                dw2_w[:, 1, 1] += 1.0
                dw2_b = pick(f"{sp}.conv2.fn.dw.bias", f"{sp}.conv2.bias")

                ln2_g = pick(f"{sp}.ffn.norm.weight", f"{sp}.norm2.weight")
                ln2_b = pick(f"{sp}.ffn.norm.bias", f"{sp}.norm2.bias")
                wfc1_raw = pick(f"{sp}.ffn.fn.net.fc1.weight", f"{sp}.ffn.fc1.weight").t()
                bfc1_raw = pick(f"{sp}.ffn.fn.net.fc1.bias", f"{sp}.ffn.fc1.bias")
                wfc1 = (wfc1_raw * ln2_g[:, None]).contiguous()
                bfc1 = (bfc1_raw + ln2_b @ wfc1_raw).contiguous()
                wfc2 = pick(f"{sp}.ffn.fn.net.fc2.weight", f"{sp}.ffn.fc2.weight").t().contiguous()
                bfc2 = pick(f"{sp}.ffn.fn.net.fc2.bias", f"{sp}.ffn.fc2.bias")

                sb = DaViTSpatialBlockWeights(
                    dw1_w=dw1_w, dw1_b=dw1_b, ln1_g=ln1_g, ln1_b=ln1_b,
                    w_qkv=wqkv, b_qkv=bqkv, w_proj=wproj, b_proj=bproj,
                    dw2_w=dw2_w, dw2_b=dw2_b, w_fc1=wfc1, b_fc1=bfc1, w_fc2=wfc2, b_fc2=bfc2,
                )

                # --- ChannelBlock
                cp = f"model.vlm.vision_tower.blocks.{s_idx}.{b_idx}.channel_block"
                cdw1_w = pick(f"{cp}.conv1.fn.dw.weight", f"{cp}.conv1.weight").squeeze(1).contiguous()
                cdw1_w[:, 1, 1] += 1.0
                cdw1_b = pick(f"{cp}.conv1.fn.dw.bias", f"{cp}.conv1.bias")

                cln1_g = pick(f"{cp}.channel_attn.norm.weight", f"{cp}.norm1.weight")
                cln1_b = pick(f"{cp}.channel_attn.norm.bias", f"{cp}.norm1.bias")
                cwqkv_raw = pick(f"{cp}.channel_attn.fn.qkv.weight", f"{cp}.channel_attn.qkv.weight").t()
                cbqkv_raw = pick(f"{cp}.channel_attn.fn.qkv.bias", f"{cp}.channel_attn.qkv.bias")
                cwqkv = (cwqkv_raw * cln1_g[:, None]).contiguous()
                cbqkv = (cbqkv_raw + cln1_b @ cwqkv_raw).contiguous()
                cwqkv[:, :dim] *= chan_q_scale
                cbqkv[:dim] *= chan_q_scale

                cwproj = pick(f"{cp}.channel_attn.fn.proj.weight", f"{cp}.channel_attn.proj.weight").t().contiguous()
                cbproj = pick(f"{cp}.channel_attn.fn.proj.bias", f"{cp}.channel_attn.proj.bias")

                cdw2_w = pick(f"{cp}.conv2.fn.dw.weight", f"{cp}.conv2.weight").squeeze(1).contiguous()
                cdw2_w[:, 1, 1] += 1.0
                cdw2_b = pick(f"{cp}.conv2.fn.dw.bias", f"{cp}.conv2.bias")

                cln2_g = pick(f"{cp}.ffn.norm.weight", f"{cp}.norm2.weight")
                cln2_b = pick(f"{cp}.ffn.norm.bias", f"{cp}.norm2.bias")
                cwfc1_raw = pick(f"{cp}.ffn.fn.net.fc1.weight", f"{cp}.ffn.fc1.weight").t()
                cbfc1_raw = pick(f"{cp}.ffn.fn.net.fc1.bias", f"{cp}.ffn.fc1.bias")
                cwfc1 = (cwfc1_raw * cln2_g[:, None]).contiguous()
                cbfc1 = (cbfc1_raw + cln2_b @ cwfc1_raw).contiguous()
                cwfc2 = pick(f"{cp}.ffn.fn.net.fc2.weight", f"{cp}.ffn.fc2.weight").t().contiguous()
                cbfc2 = pick(f"{cp}.ffn.fn.net.fc2.bias", f"{cp}.ffn.fc2.bias")

                cb_w = DaViTChannelBlockWeights(
                    dw1_w=cdw1_w, dw1_b=cdw1_b, w_qkv=cwqkv, b_qkv=cbqkv,
                    w_proj=cwproj, b_proj=cbproj, dw2_w=cdw2_w, dw2_b=cdw2_b,
                    w_fc1=cwfc1, b_fc1=cbfc1, w_fc2=cwfc2, b_fc2=cbfc2,
                )
                stage_blocks.append((sb, cb_w))

            davit_stages.append(
                DaViTStageWeights(
                    stage_idx=s_idx, h=h, w=w, dim=dim, num_heads=nh,
                    conv_w=cw, conv_b=cb, conv_norm_g=cng, conv_norm_b=cnb,
                    blocks=stage_blocks,
                )
            )

        # MultiModalProjector
        row_emb = pick(
            "model.vlm.image_pos_embed.row_embeddings.weight",
            "model.vlm.multi_modal_projector.image_position_embed.row_embeddings.weight",
        )  # [50, 1024]
        col_emb = pick(
            "model.vlm.image_pos_embed.column_embeddings.weight",
            "model.vlm.multi_modal_projector.image_position_embed.column_embeddings.weight",
        )  # [50, 1024]
        # Exact Florence2VisionLearnedAbsolutePositionEmbedding2D: cat([x_emb, y_emb]) -> [H=7, W=7, 2048]
        x_emb = col_emb[:7].unsqueeze(0).expand(7, 7, -1)
        y_emb = row_emb[:7].unsqueeze(1).expand(7, 7, -1)
        pos_2d = torch.cat([x_emb, y_emb], dim=-1)  # [7, 7, 2048]
        temp_emb0 = pick(
            "model.vlm.visual_temporal_embed.pos_idx_to_embed",
            "model.vlm.multi_modal_projector.visual_temporal_embed.pos_idx_to_embed",
        )[0]  # [2048]
        mmp_pos_plus_temp = (pos_2d + temp_emb0.view(1, 1, -1)).contiguous()

        if vendored:
            # vendored nn.Parameter [2048, 1024] used as x @ p
            mmp_proj_w = get_f32("model.vlm.image_projection").contiguous()
        else:
            mmp_proj_w = get_f32("model.vlm.multi_modal_projector.image_projection.weight").t().contiguous()
        mmp_norm_g = pick("model.vlm.image_proj_norm.weight", "model.vlm.multi_modal_projector.image_proj_norm.weight")
        mmp_norm_b = pick("model.vlm.image_proj_norm.bias", "model.vlm.multi_modal_projector.image_proj_norm.bias")

        # ---------------- Stage 2: BART Encoder
        lm_pre = "model.vlm.language_model.model" if vendored else "model.vlm.language_model"
        embed_key = f"{lm_pre}.encoder.embed_tokens.weight"
        shared_key = f"{lm_pre}.shared.weight"
        embed_tokens = get_f32(embed_key if embed_key in all_keys else shared_key)
        bart_embed_positions = get_f32(f"{lm_pre}.encoder.embed_positions.weight")
        bart_ln_emb_g = get_f32(f"{lm_pre}.encoder.layernorm_embedding.weight")
        bart_ln_emb_b = get_f32(f"{lm_pre}.encoder.layernorm_embedding.bias")

        q_scale_64 = 1.0 / math.sqrt(64.0)  # 0.125
        bart_layers: List[BARTLayerWeights] = []
        for l in range(C.BART_L):
            lp = f"{lm_pre}.encoder.layers.{l}"
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale_64
            bq = get_f32(f"{lp}.self_attn.q_proj.bias") * q_scale_64
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
            bk = get_f32(f"{lp}.self_attn.k_proj.bias")
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
            bv = get_f32(f"{lp}.self_attn.v_proj.bias")
            bart_layers.append(
                BARTLayerWeights(
                    w_qkv=torch.cat([wq, wk, wv], dim=1).contiguous(),
                    b_qkv=torch.cat([bq, bk, bv], dim=0).contiguous(),
                    w_o=get_f32(f"{lp}.self_attn.out_proj.weight").t().contiguous(),
                    b_o=get_f32(f"{lp}.self_attn.out_proj.bias"),
                    sa_ln_g=get_f32(f"{lp}.self_attn_layer_norm.weight"),
                    sa_ln_b=get_f32(f"{lp}.self_attn_layer_norm.bias"),
                    w_fc1=get_f32(f"{lp}.fc1.weight").t().contiguous(),
                    b_fc1=get_f32(f"{lp}.fc1.bias"),
                    w_fc2=get_f32(f"{lp}.fc2.weight").t().contiguous(),
                    b_fc2=get_f32(f"{lp}.fc2.bias"),
                    fin_ln_g=get_f32(f"{lp}.final_layer_norm.weight"),
                    fin_ln_b=get_f32(f"{lp}.final_layer_norm.bias"),
                )
            )

        vlm_proj_w = get_f32("model.transformer.vlm_proj.weight").t().contiguous()
        vlm_proj_b = get_f32("model.transformer.vlm_proj.bias")
        aux_proj_w = get_f32("model.transformer.aux_visual_proj.weight").t().contiguous()
        aux_proj_b = get_f32("model.transformer.aux_visual_proj.bias")

        # ---------------- Stage 3: SoftPromptedTransformer (24 blocks)
        spt_pos_emb = get_f32("model.transformer.pos_emb")[0].contiguous()  # [512, 1024]
        soft_prompt_hub = get_f32("model.transformer.soft_prompt_hub.weight").reshape(
            C.NUM_DOMAINS, C.LEN_SOFT_PROMPTS, C.SPT_D
        ).contiguous()
        # DomainAwareLinear stores [num_domains, input_size * output_size] viewed as [B, input_size, output_size]
        action_enc_w = get_f32("model.transformer.action_encoder.fc.weight").reshape(
            C.NUM_DOMAINS, C.DIM_ACTION + C.DIM_PROPRIO + C.DIM_TIME, C.SPT_D
        ).contiguous()
        action_enc_b = get_f32("model.transformer.action_encoder.bias.weight").contiguous()  # [30, 1024]

        fin_g = get_f32("model.transformer.norm.weight")  # [1024]
        fin_b = get_f32("model.transformer.norm.bias")  # [1024]
        dec_w_raw = get_f32("model.transformer.action_decoder.fc.weight").reshape(
            C.NUM_DOMAINS, C.SPT_D, C.DIM_ACTION
        )
        dec_b_raw = get_f32("model.transformer.action_decoder.bias.weight")  # [30, 20]
        action_dec_w_folded = torch.zeros(C.NUM_DOMAINS, C.SPT_D, TILE, dtype=torch.float32)
        action_dec_b_folded = torch.zeros(C.NUM_DOMAINS, TILE, dtype=torch.float32)
        for d in range(C.NUM_DOMAINS):
            action_dec_w_folded[d, :, : C.DIM_ACTION] = dec_w_raw[d] * fin_g[:, None]
            action_dec_b_folded[d, : C.DIM_ACTION] = dec_b_raw[d] + fin_b @ dec_w_raw[d]

        spt_layers: List[SPTLayerWeights] = []
        for l in range(C.SPT_L):
            lp = f"model.transformer.blocks.{l}"
            g1 = get_f32(f"{lp}.norm1.weight")
            b1 = get_f32(f"{lp}.norm1.bias")
            wqkv_raw = get_f32(f"{lp}.attn.qkv.weight").t()  # [1024, 3072]
            bqkv_raw = get_f32(f"{lp}.attn.qkv.bias")  # [3072]
            wqkv = (wqkv_raw * g1[:, None]).contiguous()
            bqkv = (bqkv_raw + b1 @ wqkv_raw).contiguous()
            wqkv[:, : C.SPT_D] *= q_scale_64
            bqkv[: C.SPT_D] *= q_scale_64

            wo = get_f32(f"{lp}.attn.proj.weight").t().contiguous()
            bo = get_f32(f"{lp}.attn.proj.bias")

            g2 = get_f32(f"{lp}.norm2.weight")
            b2 = get_f32(f"{lp}.norm2.bias")
            wfc1_raw = get_f32(f"{lp}.mlp.fc1.weight").t()
            bfc1_raw = get_f32(f"{lp}.mlp.fc1.bias")
            wfc1 = (wfc1_raw * g2[:, None]).contiguous()
            bfc1 = (bfc1_raw + b2 @ wfc1_raw).contiguous()

            wfc2 = get_f32(f"{lp}.mlp.fc2.weight").t().contiguous()
            bfc2 = get_f32(f"{lp}.mlp.fc2.bias")

            spt_layers.append(SPTLayerWeights(wqkv, bqkv, wo, bo, wfc1, bfc1, wfc2, bfc2))

    return XVLAFoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        preprocessor_json=pre_cfg,
        chunk_size=int(cfg.get("chunk_size", C.CHUNK_SIZE)),
        n_action_steps=int(cfg.get("n_action_steps", C.CHUNK_SIZE)),
        default_domain_id=default_domain_id,
        default_prompt_len=default_prompt_len,
        num_cameras=num_cameras,
        num_views=num_views,
        davit_stages=davit_stages,
        mmp_pos_plus_temp=mmp_pos_plus_temp,
        mmp_proj_w=mmp_proj_w,
        mmp_norm_g=mmp_norm_g,
        mmp_norm_b=mmp_norm_b,
        embed_tokens=embed_tokens,
        bart_embed_positions=bart_embed_positions,
        bart_ln_emb_g=bart_ln_emb_g,
        bart_ln_emb_b=bart_ln_emb_b,
        bart_layers=bart_layers,
        vlm_proj_w=vlm_proj_w,
        vlm_proj_b=vlm_proj_b,
        aux_proj_w=aux_proj_w,
        aux_proj_b=aux_proj_b,
        spt_pos_emb=spt_pos_emb,
        soft_prompt_hub=soft_prompt_hub,
        action_enc_w=action_enc_w,
        action_enc_b=action_enc_b,
        action_dec_w_folded=action_dec_w_folded,
        action_dec_b_folded=action_dec_b_folded,
        spt_layers=spt_layers,
    )
