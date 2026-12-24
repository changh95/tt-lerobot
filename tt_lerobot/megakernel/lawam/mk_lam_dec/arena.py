# SPDX-License-Identifier: Apache-2.0
"""LAM_DECODER megakernel host packing (VLMToLAMQFormer + 12L AdaLN LAMDecoderV2 + last_ln)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..config import LAM_DEC_DIM, LAM_DEC_HEAD_DIM, LAM_DEC_LAYERS, MASK_NEG
from ..reference import fixed_2d_pos_embed
from . import geometry as G

TILE = 32
ATT_SCALE = LAM_DEC_HEAD_DIM ** -0.5  # 1/8 exact


def tilize(blocks: torch.Tensor) -> torch.Tensor:
    n = blocks.shape[0]
    return blocks.reshape(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(n, 1024)


def untilize(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[0]
    return t.reshape(n, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(n, 32, 32)


def tile_grid(wt: torch.Tensor) -> torch.Tensor:
    k, n = wt.shape
    return wt.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3)


def _ext(row0: torch.Tensor, row1: Optional[torch.Tensor] = None) -> torch.Tensor:
    e = torch.zeros(TILE, row0.numel(), dtype=torch.float32)
    e[0] = row0.float()
    if row1 is not None:
        e[1] = row1.float()
    return e


def _ln_fold_2048(wt: torch.Tensor, b: torch.Tensor, g: torch.Tensor, beta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    wf = (g[:, None] * wt).to(torch.bfloat16)
    bias = beta @ wt + b
    return wf, _ext(wf.float().sum(0), bias)


def _row_bcast_tile(vec32: torch.Tensor) -> torch.Tensor:
    return vec32.float().reshape(1, TILE).expand(TILE, TILE).contiguous()


def _row0_tile(vec32: torch.Tensor) -> torch.Tensor:
    t = torch.zeros(TILE, TILE, dtype=torch.float32)
    t[0] = vec32.float()
    return t


def pack_qformer_tiles(rd: Callable[[str], torch.Tensor]) -> torch.Tensor:
    """Pack all 229 bf16 tiles of VLMToLAMQFormer + action_in_proj in exact ld_trisc.cpp consumption order."""
    PQ = "model.policy_backend.vlm_to_lam."
    PD = "model.policy_backend.lam.decoder."
    fq = lambda k: rd(PQ + k).float()
    fd = lambda k: rd(PD + k).float()

    in_b = fq("cross_attns.0.in_proj_bias")
    bq, bk, bv = in_b[:32], in_b[32:64], in_b[64:96]

    # Fold norm_kvs into k_proj and v_proj
    g_kv, b_kv = fq("norm_kvs.0.weight"), fq("norm_kvs.0.bias")
    wk_bf, xk = _ln_fold_2048(fq("cross_attns.0.k_proj_weight").t(), bk, g_kv, b_kv)
    wv_bf, xv = _ln_fold_2048(fq("cross_attns.0.v_proj_weight").t(), bv, g_kv, b_kv)

    tiles: List[torch.Tensor] = []
    # 0..63: W_k', 64: X_k
    for k in range(64):
        tiles.append(wk_bf[k * TILE:(k + 1) * TILE, :].float())
    tiles.append(xk)
    # 65..128: W_v', 129: X_v
    for k in range(64):
        tiles.append(wv_bf[k * TILE:(k + 1) * TILE, :].float())
    tiles.append(xv)

    # Precompute constant q = (LN(query) @ W_q + b_q) * 0.5
    q0 = fq("query").reshape(32)
    qn = F.layer_norm(q0, (32,), fq("norm_qs.0.weight"), fq("norm_qs.0.bias"), 1e-5)
    q_proj = (F.linear(qn, fq("cross_attns.0.q_proj_weight"), bq) * 0.5).reshape(32)

    # 130..137: Q_MASK[0..7] (row 0 cols 4h..4h+3 = q_proj[4h..4h+3])
    for h in range(8):
        t = torch.zeros(TILE, TILE, dtype=torch.float32)
        t[0, 4 * h:4 * h + 4] = q_proj[4 * h:4 * h + 4]
        tiles.append(t)
    # 138..145: M_HEAD[0..7] (diag 1 at 4h..4h+3)
    for h in range(8):
        t = torch.zeros(TILE, TILE, dtype=torch.float32)
        for d in range(4):
            t[4 * h + d, 4 * h + d] = 1.0
        tiles.append(t)

    # 146: W_out, 147: query + b_out (row 0)
    tiles.append(fq("cross_attns.0.out_proj.weight").t())
    tiles.append(_row0_tile(q0 + fq("cross_attns.0.out_proj.bias")))
    # 148: gamma_ffn (row-bcast), 149: beta_ffn (row-bcast)
    tiles.append(_row_bcast_tile(fq("ffns.0.0.weight")))
    tiles.append(_row_bcast_tile(fq("ffns.0.0.bias")))
    # 150..153: W_ff1 [32, 128] (4 tiles), 154..157: b_ff1 (4 tiles, row 0)
    w_ff1 = fq("ffns.0.1.weight").t()  # [32, 128]
    b_ff1 = fq("ffns.0.1.bias")        # [128]
    for k in range(4):
        tiles.append(w_ff1[:, k * TILE:(k + 1) * TILE])
    for k in range(4):
        tiles.append(_row0_tile(b_ff1[k * TILE:(k + 1) * TILE]))
    # 158..161: W_ff2 [128, 32] (4 tiles)
    w_ff2 = fq("ffns.0.4.weight").t()  # [128, 32]
    for k in range(4):
        tiles.append(w_ff2[k * TILE:(k + 1) * TILE, :])
    # 162: b_ff2 (row 0)
    tiles.append(_row0_tile(fq("ffns.0.4.bias")))
    # 163: gamma_fin (row-bcast), 164: beta_fin (row-bcast)
    tiles.append(_row_bcast_tile(fq("final_norm.weight")))
    tiles.append(_row_bcast_tile(fq("final_norm.bias")))
    # 165..228: interleaved (W_act_in[j], b_act_in[j]) for j = 0..31!
    w_act = fd("action_in_proj.weight").t()  # [32, 1024]
    b_act = fd("action_in_proj.bias")        # [1024]
    for j in range(32):
        tiles.append(w_act[:, j * TILE:(j + 1) * TILE])
        tiles.append(_row0_tile(b_act[j * TILE:(j + 1) * TILE]))

    assert len(tiles) == G.QF_NTILES, (len(tiles), G.QF_NTILES)
    return torch.stack(tiles, dim=0)  # [229, 32, 32]


def fold_lam_decoder(rd: Callable[[str], torch.Tensor], wdtype=torch.bfloat16) -> Dict:
    PD = "model.policy_backend.lam.decoder."
    fd = lambda k: rd(PD + k).float()

    out: Dict = {}
    out["qf_tiles"] = pack_qformer_tiles(rd)
    out["pos"] = fixed_2d_pos_embed(LAM_DEC_DIM, 16, 16)  # [256, 1024] fp32
    out["proj_in"] = fd("project_input.weight").t().to(wdtype)
    out["proj_in_x"] = _ext(fd("project_input.bias"))
    out["proj_out"] = fd("project_output.weight").t().to(wdtype)
    out["proj_out_x"] = _ext(fd("project_output.bias"))

    # last_ln gamma(0..23) | beta(24..47) row-broadcast fp32 tiles
    g_last = fd("last_ln.weight").reshape(G.IN_T, 1, TILE).expand(G.IN_T, TILE, TILE)
    b_last = fd("last_ln.bias").reshape(G.IN_T, 1, TILE).expand(G.IN_T, TILE, TILE)
    out["last_ln"] = torch.cat([g_last, b_last], dim=0).contiguous()  # [48, 32, 32]

    qscale = torch.ones(3 * LAM_DEC_DIM, dtype=torch.float32)
    qscale[:LAM_DEC_DIM] = ATT_SCALE

    blocks = []
    for i in range(LAM_DEC_LAYERS):
        p = f"dec_layers.{i}."
        # adaLN_modulation: [6144, 1024] -> split into 6 chunks of [1024, 1024]; add +1.0 to scale_msa (1) and scale_mlp (4)!
        mw = fd(p + "adaLN_modulation.1.weight").reshape(6, LAM_DEC_DIM, LAM_DEC_DIM)
        mb = fd(p + "adaLN_modulation.1.bias").reshape(6, LAM_DEC_DIM).clone()
        mb[1] += 1.0  # 1 + scale_msa
        mb[4] += 1.0  # 1 + scale_mlp
        mods = [(mw[m].t().to(wdtype), _ext(mb[m])) for m in range(6)]

        # QKV (scale q by 1/8)
        qw = fd(p + "attn.in_proj_weight").t() * qscale[None, :]
        qb = fd(p + "attn.in_proj_bias") * qscale

        blocks.append({
            "mods": mods,
            "qkv": qw.to(wdtype), "qkv_x": _ext(qb),
            "proj": fd(p + "attn.out_proj.weight").t().to(wdtype), "proj_x": _ext(fd(p + "attn.out_proj.bias")),
            "fc1": fd(p + "ffn.0.weight").t().to(wdtype), "fc1_x": _ext(fd(p + "ffn.0.bias")),
            "fc2": fd(p + "ffn.3.weight").t().to(wdtype), "fc2_x": _ext(fd(p + "ffn.3.bias")),
        })
    out["blocks"] = blocks
    return out


def _tg(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return tile_grid(torch.cat([w.float(), x.float()], 0).to(torch.bfloat16))


def _pad(parts: List[torch.Tensor], tiles: int) -> torch.Tensor:
    x = torch.cat([p.reshape(-1, TILE, TILE) for p in parts])
    assert x.shape[0] == tiles, (x.shape, tiles)
    pad = -(-tiles // G.PAGE_TILES) * G.PAGE_TILES - tiles
    if pad:
        x = torch.cat([x, torch.zeros(pad, TILE, TILE, dtype=x.dtype)])
    return x


def arena(streams: Sequence[torch.Tensor]) -> torch.Tensor:
    """Return ``[8, T_bank, 32, 32]`` page-striped across all 8 DRAM banks (page ``p`` -> bank ``p & 7``, offset ``p >> 3``)."""
    tiles = torch.cat(list(streams), dim=0)
    n_pages = tiles.shape[0] // G.PAGE_TILES
    assert tiles.shape[0] == n_pages * G.PAGE_TILES
    pb = -(-n_pages // 8)
    pad_pages = pb * 8 - n_pages
    if pad_pages:
        tiles = torch.cat([tiles, torch.zeros(pad_pages * G.PAGE_TILES, TILE, TILE, dtype=tiles.dtype)], dim=0)
    return (
        tiles.reshape(pb, 8, G.PAGE_TILES, TILE, TILE)
        .permute(1, 0, 2, 3, 4)
        .contiguous()
        .reshape(8, pb * G.PAGE_TILES, TILE, TILE)
    )


def proj_in_arena(w: Dict, g: G.Geometry) -> torch.Tensor:
    t = _tg(w["proj_in"], w["proj_in_x"])
    return arena([_pad([t[:, c.n0:c.n0 + c.nx]], c.proj_in_tiles) for c in g.cols])


def proj_out_arena(w: Dict, g: G.Geometry) -> torch.Tensor:
    t = _tg(w["proj_out"], w["proj_out_x"])
    return arena([_pad([t[:, c.y0:c.y0 + c.ny]], c.proj_out_tiles) for c in g.cols])


def mod_arena(b: Dict, g: G.Geometry) -> torch.Tensor:
    mods = [_tg(mw, mx) for mw, mx in b["mods"]]
    streams = []
    for col in g.cols:
        for p in range(6):
            streams.append(_pad([mods[p][:, col.n0:col.n0 + col.nx]], col.mod_tiles))
    return arena(streams)


def block_arena(b: Dict, g: G.Geometry) -> torch.Tensor:
    q = _tg(b["qkv"], b["qkv_x"])
    pr = _tg(b["proj"], b["proj_x"])
    f1 = _tg(b["fc1"], b["fc1_x"])
    f2 = _tg(b["fc2"], b["fc2_x"])
    streams = []
    for col in g.cols:
        parts = [q[:, u * G.HD_T:(u + 1) * G.HD_T] for u in range(col.h0, col.h0 + col.nh)]
        parts.append(pr[:, col.n0:col.n0 + col.nx])
        for fb in range(col.f0, col.f0 + col.nf, G.FB):
            parts.append(f1[:, fb:min(fb + G.FB, col.f0 + col.nf)])
        parts.append(f2[:, col.n0:col.n0 + col.nx])
        streams.append(_pad(parts, col.block_tiles))
    return arena(streams)


def const_tiles() -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    t[G.C_E0][:, 0] = 1.0
    t[G.C_L0][:, 0:8] = 1.0
    t[G.C_L1][:, 8:16] = 1.0
    t[G.C_B0_1024][0, :] = 1.0 / 1024.0
    t[G.C_B1_1024][8, :] = 1.0 / 1024.0
    t[G.C_B0_768][0, :] = 1.0 / 768.0
    t[G.C_B1_768][8, :] = 1.0 / 768.0
    t[G.C_DM][0, 0] = -1.0
    t[G.C_DS][0, 1] = 1.0
    t[G.C_MASK_QF][:, 8:] = MASK_NEG  # 8 valid act_placeholder tokens (cols 0..7)
    return tilize(t.to(torch.bfloat16))
