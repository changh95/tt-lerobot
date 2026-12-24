# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host weights, norm folding, bank-striped arenas, and inputs for pi0_fast VISION & PREFIX."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

from . import pe_geometry as P

T = 32
MASK_NEG = -30000.0


@dataclass
class SigLayer:
    wqkv: torch.Tensor
    bqkv: torch.Tensor
    wo: torch.Tensor
    bo: torch.Tensor
    ln1w: torch.Tensor
    ln1b: torch.Tensor
    ln2w: torch.Tensor
    ln2b: torch.Tensor
    wfc1: torch.Tensor
    bfc1: torch.Tensor
    wfc2: torch.Tensor
    bfc2: torch.Tensor


@dataclass
class VlmLayer:
    wqkv: torch.Tensor  # [2048, 2560] [q | k | v]
    wo: torch.Tensor  # [2048, 2048]
    wug: torch.Tensor  # [2048, 32768] [up | gate]
    wd: torch.Tensor  # [16384, 2048]
    g1: torch.Tensor  # 1 + input_layernorm.weight
    g2: torch.Tensor  # 1 + post_attention_layernorm.weight


@dataclass
class PI0FastWeights:
    patch_w: torch.Tensor  # [608, 1152]
    pos_b: torch.Tensor  # [256, 1152]
    sig: List[SigLayer]
    post_w: torch.Tensor
    post_b: torch.Tensor
    proj_w: torch.Tensor  # [1152, 2048]
    proj_b: torch.Tensor
    vlm: List[VlmLayer]
    final_g: torch.Tensor  # [2048] = 1 + model.language_model.norm.weight
    embed_tokens: torch.Tensor  # [257152, 2048] bf16 (cloned anonymous RAM!)
    lm_head: torch.Tensor  # [257152, 2048] bf16 (cloned anonymous RAM!)
    eps_s: float = 1e-6
    eps_v: float = 1e-6


def _pad_heads_out(w: torch.Tensor, heads: int, dh: int, dhp: int) -> torch.Tensor:
    k = w.shape[1]
    out = torch.zeros(heads, dhp, k, dtype=w.dtype)
    out[:, :dh] = w.reshape(heads, dh, k)
    return out.reshape(heads * dhp, k)


def _pad_heads_vec(b: torch.Tensor, heads: int, dh: int, dhp: int) -> torch.Tensor:
    out = torch.zeros(heads, dhp, dtype=b.dtype)
    out[:, :dh] = b.reshape(heads, dh)
    return out.reshape(-1)


def resolve_safetensors_path(weights_repo_or_dir: str | Path) -> Path:
    p = Path(weights_repo_or_dir)
    if p.is_file():
        return p
    if p.is_dir() and (p / "model.safetensors").exists():
        return p / "model.safetensors"
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(str(weights_repo_or_dir), "model.safetensors"))


def load_pi0_fast_weights(weights_repo_or_dir: str | Path, *, fold: bool = True) -> PI0FastWeights:
    """Load ``lerobot/pi0fast-libero`` or ``lerobot/pi0fast-base`` safetensors into folded ``PI0FastWeights``.

    Clones large mmap tensors into anonymous RAM to avoid Linux 7.0 + TT-KMD 2.9.0 RO-pin livelock.
    """
    st_path = resolve_safetensors_path(weights_repo_or_dir)
    heads, dh, dhp = 16, 72, 96
    scale = 1.0 / math.sqrt(dh)

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        # Determine prefix: "model.paligemma_with_expert.paligemma." or "paligemma_with_expert.paligemma."
        if "model.paligemma_with_expert.paligemma.lm_head.weight" in keys:
            pfx = "model.paligemma_with_expert.paligemma."
        elif "paligemma_with_expert.paligemma.lm_head.weight" in keys:
            pfx = "paligemma_with_expert.paligemma."
        else:
            raise KeyError(f"Unrecognized pi0_fast safetensors key prefix (sample: {sorted(keys)[:5]})")

        def gf(rel: str) -> torch.Tensor:
            return sf.get_tensor(pfx + rel).float().clone()

        vis_pfx = "model.vision_tower.vision_model."
        conv = gf(vis_pfx + "embeddings.patch_embedding.weight")  # [1152, 3, 14, 14]
        pw = conv.permute(0, 2, 3, 1).reshape(conv.shape[0], -1).T  # [588, 1152]
        patch_w = torch.zeros(P.S_KP * T, pw.shape[1])
        patch_w[: pw.shape[0]] = pw
        pos_b = gf(vis_pfx + "embeddings.position_embedding.weight") + gf(
            vis_pfx + "embeddings.patch_embedding.bias"
        )

        sig: List[SigLayer] = []
        for i in range(P.S_L):
            lp = f"{vis_pfx}encoder.layers.{i}."
            wq = _pad_heads_out(gf(lp + "self_attn.q_proj.weight"), heads, dh, dhp) * scale
            wk = _pad_heads_out(gf(lp + "self_attn.k_proj.weight"), heads, dh, dhp)
            wv = _pad_heads_out(gf(lp + "self_attn.v_proj.weight"), heads, dh, dhp)
            bq = _pad_heads_vec(gf(lp + "self_attn.q_proj.bias"), heads, dh, dhp) * scale
            bk = _pad_heads_vec(gf(lp + "self_attn.k_proj.bias"), heads, dh, dhp)
            bv = _pad_heads_vec(gf(lp + "self_attn.v_proj.bias"), heads, dh, dhp)
            wo = gf(lp + "self_attn.out_proj.weight")
            wo_p = _pad_heads_out(wo.T.contiguous(), heads, dh, dhp)
            fc1 = gf(lp + "mlp.fc1.weight").T
            wfc1 = torch.zeros(fc1.shape[0], P.S_I * T)
            wfc1[:, : fc1.shape[1]] = fc1
            bfc1 = torch.zeros(P.S_I * T)
            bfc1[: fc1.shape[1]] = gf(lp + "mlp.fc1.bias")
            fc2 = gf(lp + "mlp.fc2.weight").T
            wfc2 = torch.zeros(P.S_I * T, fc2.shape[1])
            wfc2[: fc2.shape[0]] = fc2
            sig.append(
                SigLayer(
                    wqkv=torch.cat([wq, wk, wv], 0).T.contiguous(),
                    bqkv=torch.cat([bq, bk, bv]),
                    wo=wo_p,
                    bo=gf(lp + "self_attn.out_proj.bias"),
                    ln1w=gf(lp + "layer_norm1.weight"),
                    ln1b=gf(lp + "layer_norm1.bias"),
                    ln2w=gf(lp + "layer_norm2.weight"),
                    ln2b=gf(lp + "layer_norm2.bias"),
                    wfc1=wfc1,
                    bfc1=bfc1,
                    wfc2=wfc2,
                    bfc2=gf(lp + "mlp.fc2.bias"),
                )
            )

        lm_pfx = "model.language_model."
        vlm: List[VlmLayer] = []
        for i in range(P.V_L):
            lp = f"{lm_pfx}layers.{i}."
            vlm.append(
                VlmLayer(
                    wqkv=torch.cat(
                        [
                            gf(lp + "self_attn.q_proj.weight"),
                            gf(lp + "self_attn.k_proj.weight"),
                            gf(lp + "self_attn.v_proj.weight"),
                        ],
                        0,
                    ).T.contiguous(),
                    wo=gf(lp + "self_attn.o_proj.weight").T.contiguous(),
                    wug=torch.cat(
                        [gf(lp + "mlp.up_proj.weight"), gf(lp + "mlp.gate_proj.weight")], 0
                    ).T.contiguous(),
                    wd=gf(lp + "mlp.down_proj.weight").T.contiguous(),
                    g1=1.0 + gf(lp + "input_layernorm.weight"),
                    g2=1.0 + gf(lp + "post_attention_layernorm.weight"),
                )
            )

        post_w = gf(vis_pfx + "post_layernorm.weight")
        post_b = gf(vis_pfx + "post_layernorm.bias")
        proj_w = gf("model.multi_modal_projector.linear.weight").T.contiguous()
        proj_b = gf("model.multi_modal_projector.linear.bias")
        final_g = 1.0 + gf(lm_pfx + "norm.weight")

        # Keep embed_tokens and lm_head distinct (cloned into anonymous RAM!)
        lm_head_key = pfx + "lm_head.weight"
        emb_key = pfx + lm_pfx + "embed_tokens.weight"
        lm_head = sf.get_tensor(lm_head_key).to(torch.bfloat16).contiguous().clone()
        if emb_key in keys:
            embed_tokens = sf.get_tensor(emb_key).to(torch.bfloat16).contiguous().clone()
        else:
            embed_tokens = lm_head.clone()

    pp = PI0FastWeights(
        patch_w=patch_w,
        pos_b=pos_b,
        sig=sig,
        post_w=post_w,
        post_b=post_b,
        proj_w=proj_w,
        proj_b=proj_b,
        vlm=vlm,
        final_g=final_g,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
    )
    return fold_norms(pp) if fold else pp


def fold_norms(pp: PI0FastWeights) -> PI0FastWeights:
    one = lambda v: torch.ones_like(v)
    zero = lambda v: torch.zeros_like(v)
    sig = [
        SigLayer(
            wqkv=s.ln1w[:, None] * s.wqkv,
            bqkv=s.bqkv + s.ln1b @ s.wqkv,
            wo=s.wo,
            bo=s.bo,
            ln1w=one(s.ln1w),
            ln1b=zero(s.ln1b),
            ln2w=one(s.ln2w),
            ln2b=zero(s.ln2b),
            wfc1=s.ln2w[:, None] * s.wfc1,
            bfc1=s.bfc1 + s.ln2b @ s.wfc1,
            wfc2=s.wfc2,
            bfc2=s.bfc2,
        )
        for s in pp.sig
    ]
    vlm = [
        VlmLayer(
            wqkv=v.g1[:, None] * v.wqkv,
            wo=v.wo,
            wug=v.g2[:, None] * v.wug,
            wd=v.wd,
            g1=one(v.g1),
            g2=one(v.g2),
        )
        for v in pp.vlm
    ]
    return PI0FastWeights(
        patch_w=pp.patch_w,
        pos_b=pp.pos_b,
        sig=sig,
        post_w=one(pp.post_w),
        post_b=zero(pp.post_b),
        proj_w=pp.post_w[:, None] * pp.proj_w,
        proj_b=pp.proj_b + pp.post_b @ pp.proj_w,
        vlm=vlm,
        final_g=pp.final_g,
        embed_tokens=pp.embed_tokens,
        lm_head=pp.lm_head,
        eps_s=pp.eps_s,
        eps_v=pp.eps_v,
    )


# ---------------------------------------------------------------------------- arenas
def op_pages(o: P.Op, w: torch.Tensor, ncol: int = P.NCOL) -> List[torch.Tensor]:
    nq, pc = P.mm_nq(o), o.piece
    wt = w.reshape(w.shape[0] // T, T, w.shape[1] // T, T).permute(0, 2, 1, 3)
    pages = []
    for x in range(ncol):
        p0, npr = P.mm_pair0(o, x, ncol), P.mm_pairs(o, x, ncol)
        cols = [(P.pair_col(o, p, 0), P.pair_col(o, p, 1)) for p in range(p0, p0 + npr)]
        if o.mode == P.MM_R:
            order = [(c, q) for c in cols for q in range(nq)]
        else:
            grp = P.mm_s_grp(o.rpb)
            order = [(c, q0 + dq) for q0 in range(0, nq, grp) for c in cols for dq in range(grp)]
        for (c0, c1), q in order:
            ks = slice(q * pc, (q + 1) * pc)
            pg = torch.stack([wt[ks, c0], wt[ks, c1]], dim=1)
            pages.append(pg.reshape(2 * pc, T, T))
    assert len(pages) == P.op_pages_total(o)
    return pages


def stripe(ops_w: Sequence[Tuple[P.Op, torch.Tensor]], ps: P.PShape, tile_bytes: int) -> torch.Tensor:
    o_last = ops_w[-1][0]
    bank_bytes = P.mm_arena_off(o_last, ps) + P.op_bank_bytes(o_last)
    assert bank_bytes % tile_bytes == 0
    arena = torch.zeros(P.N_BANKS, bank_bytes // tile_bytes, T, T)
    for o, w in ops_w:
        off = P.mm_arena_off(o, ps)
        pb = P.mm_page_bytes(o)
        assert off % tile_bytes == 0 and pb % tile_bytes == 0 and P.mm_wtile(o) == tile_bytes
        for g, pg in enumerate(op_pages(o, w, ps.ncol)):
            t0 = (off + (g // P.N_BANKS) * pb) // tile_bytes
            arena[g % P.N_BANKS, t0 : t0 + pg.shape[0]] = pg
    return arena


def sig_layer_arena(sp: SigLayer, layer: int, ps: P.PShape) -> torch.Tensor:
    base = P.OP_S0 + layer * P.OPS_PER_LAYER
    ops = [
        (P.describe(base + 1, ps), sp.wqkv),
        (P.describe(base + 3, ps), sp.wo),
        (P.describe(base + 5, ps), sp.wfc1),
        (P.describe(base + 6, ps), sp.wfc2),
    ]
    return stripe(ops, ps, P.T8)


def vlm_layer_arena(vp: VlmLayer, layer: int, ps: P.PShape) -> torch.Tensor:
    base = P.OP_V0 + layer * P.OPS_PER_LAYER
    ops = [
        (P.describe(base + 3, ps), vp.wo),
        (P.describe(base + 5, ps), vp.wug),
        (P.describe(base + 6, ps), vp.wd),
    ]
    return stripe(ops, ps, P.T8)


def vlm_qkv_arena(vp: VlmLayer, layer: int, ps: P.PShape) -> torch.Tensor:
    return stripe([(P.describe(P.OP_V0 + layer * P.OPS_PER_LAYER + 1, ps), vp.wqkv)], ps, P.T16)


def patch_arena(pp: PI0FastWeights, ps: P.PShape) -> torch.Tensor:
    return stripe([(P.describe(0, ps), pp.patch_w)], ps, P.T16)


def proj_arena(pp: PI0FastWeights, ps: P.PShape) -> torch.Tensor:
    return stripe([(P.describe(P.OP_PROJ, ps), pp.proj_w)], ps, P.T8)


# ---------------------------------------------------------------------------- vectors / tables / inputs
def rowb(v: torch.Tensor) -> torch.Tensor:
    return v.reshape(1, -1).expand(T, -1).contiguous()


def svec(pp: PI0FastWeights) -> torch.Tensor:
    rows = []
    for s in pp.sig:
        v = torch.cat([s.ln1w, s.ln1b, s.bqkv, s.bo, s.ln2w, s.ln2b, s.bfc1, s.bfc2])
        assert v.numel() == P.SV_N * T
        rows.append(v)
    return rowb(torch.cat(rows))


def vvec(pp: PI0FastWeights) -> torch.Tensor:
    return rowb(torch.cat([torch.cat([v.g1, v.g2]) for v in pp.vlm]))


def gvec(pp: PI0FastWeights) -> torch.Tensor:
    v = torch.cat([pp.post_w, pp.post_b, pp.proj_b])
    assert v.numel() == P.GV_N * T
    return rowb(v)


def consts() -> torch.Tensor:
    ones = torch.ones(T, T)
    return torch.cat([ones, ones / 2048.0, ones / 1152.0, torch.eye(T), torch.zeros(T, T)], dim=1)


def rope_tables(
    ps: P.PShape, head_dim: int = 256, base: float = 10000.0, bf16_inv_freq: bool = True
) -> Dict[str, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if bf16_inv_freq:
        # Matches LeRobot PI0FastPaliGemma.to_bfloat16_for_selected_params() which casts rotary_emb.inv_freq to bf16
        inv = inv.to(torch.bfloat16).float()
    ang = torch.outer(torch.arange(ps.mt * T, dtype=torch.float32), inv)
    c, s = torch.cos(ang), torch.sin(ang)
    cos = torch.cat([c, c], 1)
    sin = torch.cat([-s, s], 1)
    return {"cosq": cos / 16.0, "sinq": sin / 16.0, "cosk": cos, "sink": sin}


def vlm_key_mask(valid: torch.Tensor, ps: P.PShape) -> torch.Tensor:
    v = valid.reshape(-1).bool()
    assert v.numel() == ps.ptv * T
    return rowb(torch.where(v, 0.0, MASK_NEG).float())


def im2col_patches(images: torch.Tensor, patch: int = 14, pad_to: int = 608) -> torch.Tensor:
    """``[B, C, H, W]`` -> ``[B, 256, 608]`` bf16-ready patch rows."""
    b, c, h, w = images.shape
    ph, pw = h // patch, w // patch
    x = images.reshape(b, c, ph, patch, pw, patch).permute(0, 2, 4, 3, 5, 1).reshape(b, ph * pw, patch * patch * c)
    if pad_to > x.shape[-1]:
        x = torch.nn.functional.pad(x, (0, pad_to - x.shape[-1]))
    return x.contiguous()
