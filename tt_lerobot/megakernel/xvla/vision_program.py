"""Stage 1 (``XVLA_VISION``) host driver: 100% On-Device 4-Stage Florence-2 DaViT + MultiModalProjector."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import XVLAFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
XV_KERNELS = {r: str(KDIR / f"xv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match xv_defs.hpp
PAGE_TILES = 8
W8_PAGES = 12
W16_PAGES = 4
ARENA_BYTES = 819_200
OPD_WORDS = 16
OPD_BYTES = 64
PLAN_WORDS = 16
PLAN_BYTES = 64
SYNC_BYTES = 2048
T8, T16, T32 = 1088, 2048, 4096

OP_DONE, OP_LINEAR, OP_LN, OP_DWCONV, OP_DOWN_IM2COL, OP_SEL_XFORM, OP_WIN_ATTN, OP_CHAN_ATTN = range(8)

FL_GELU    = 1 << 0
FL_RES     = 1 << 1
FL_MASK    = 1 << 2
FL_MCAST_X = 1 << 3
FL_HAS_GB  = 1 << 4
FL_ADD_POS = 1 << 5

BUF_IN, BUF_A, BUF_B, BUF_C, BUF_D, BUF_OUT = range(6)

C_ONES, C_IDENT, C_ZERO, C_E0 = 0, 1, 2, 3
C_SHIFT_L1, C_SHIFT_R1, C_SEAM_DN, C_SEAM_UP = 4, 5, 6, 7
C_MASK_W0, C_MASK_W1, C_MASK_W2, C_MASK_W3, C_MASK_MMP = 8, 9, 10, 11, 12
C_D0_T0, C_D0_T1, C_DP1_T0, C_DP1_T1, C_DM1_T0, C_DM1_T1 = 13, 14, 15, 16, 17, 18
C_WIN_MSK = 19
N_CONST = 20

CB_W8, CB_W16, CB_CONST, CB_OPD, CB_SYNC, CB_ARENA = 0, 1, 2, 3, 4, 5
CB_ACC, CB_XMC, CB_AUX, CB_OUT16, CB_TMP16, CB_TMP32, CB_M = 6, 7, 8, 9, 10, 11, 12


def _make_vision_constants(device):
    import ttnn

    tiles = [torch.zeros(TILE, TILE, dtype=torch.float32) for _ in range(N_CONST)]
    tiles[C_ONES].fill_(1.0)
    tiles[C_IDENT] = torch.eye(TILE, dtype=torch.float32)
    tiles[C_E0][:, 0] = 1.0
    for i in range(1, TILE):
        tiles[C_SHIFT_L1][i, i - 1] = 1.0
    for i in range(TILE - 1):
        tiles[C_SHIFT_R1][i, i + 1] = 1.0
    tiles[C_SEAM_DN][0, 31] = 1.0
    tiles[C_SEAM_UP][31, 0] = 1.0
    for idx, valid in ((C_MASK_W0, 24), (C_MASK_W1, 28), (C_MASK_W2, 14), (C_MASK_W3, 7), (C_MASK_MMP, 18)):
        tiles[idx][:valid, :] = 1.0
    for ox in range(TILE):
        for dx, i0, i1 in ((0, C_D0_T0, C_D0_T1), (1, C_DP1_T0, C_DP1_T1), (-1, C_DM1_T0, C_DM1_T1)):
            ix = 2 * ox + dx
            if 0 <= ix < TILE:
                tiles[i0][ox, ix] = 1.0
            elif TILE <= ix < 2 * TILE:
                tiles[i1][ox, ix - TILE] = 1.0
    tiles[C_WIN_MSK][:, 16:] = C.MASK_NEG
    t = torch.stack(tiles, dim=0).reshape(N_CONST * TILE, TILE).to(torch.bfloat16).contiguous()
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _build_win_part_plan(h: int, w: int, ws: int = C.DAVIT_WIN_SIZE) -> Tuple[int, List[List[Tuple[int, torch.Tensor]]]]:
    wt = (w + TILE - 1) // TILE
    nwh, nww = (h + ws - 1) // ws, (w + ws - 1) // ws
    plan = []
    for wy in range(nwh):
        for wx in range(nww):
            for out_t in range(C.DAVIT_WIN_T):
                per_src: Dict[int, torch.Tensor] = {}
                for r in range(TILE):
                    tok = out_t * TILE + r
                    if tok >= ws * ws:
                        continue
                    iy, ix = wy * ws + (tok // ws), wx * ws + (tok % ws)
                    if iy < h and ix < w:
                        src_rt = iy * wt + (ix // TILE)
                        if src_rt not in per_src:
                            per_src[src_rt] = torch.zeros(TILE, TILE, dtype=torch.float32)
                        per_src[src_rt][r, ix % TILE] = 1.0
                plan.append(list(per_src.items()))
    return nwh * nww, plan


def _build_win_rev_plan(h: int, w: int, ws: int = C.DAVIT_WIN_SIZE) -> List[List[Tuple[int, torch.Tensor]]]:
    wt = (w + TILE - 1) // TILE
    nww = (w + ws - 1) // ws
    plan = []
    for iy in range(h):
        for wti in range(wt):
            per_src: Dict[int, torch.Tensor] = {}
            for r in range(TILE):
                ix = wti * TILE + r
                if ix >= w:
                    continue
                wy, ly, wx, lx = iy // ws, iy % ws, ix // ws, ix % ws
                tok = ly * ws + lx
                src_rt = (wy * nww + wx) * C.DAVIT_WIN_T + (tok // TILE)
                if src_rt not in per_src:
                    per_src[src_rt] = torch.zeros(TILE, TILE, dtype=torch.float32)
                per_src[src_rt][r, tok % TILE] = 1.0
            plan.append(list(per_src.items()))
    return plan


def _build_mmp_plan() -> List[List[Tuple[int, torch.Tensor]]]:
    plan = []
    for out_t in range(2):
        per_src: Dict[int, torch.Tensor] = {}
        for y in range(7):
            m = torch.zeros(TILE, TILE, dtype=torch.float32)
            used = False
            if out_t == 0:
                m[0, :7] = 1.0 / 49.0
                used = True
            for x in range(7):
                tok = 1 + y * 7 + x
                if tok // TILE == out_t:
                    m[tok % TILE, x] = 1.0
                    used = True
            if used:
                per_src[y] = m
        plan.append(list(per_src.items()))
    return plan


def _to_i32(u: int) -> int:
    return u if u < (1 << 31) else (u - (1 << 32))


def _pad_pages(tiles_t: torch.Tensor) -> torch.Tensor:
    rem = tiles_t.shape[0] % PAGE_TILES
    if rem == 0:
        return tiles_t
    return torch.cat([tiles_t, torch.zeros(PAGE_TILES - rem, TILE, TILE, dtype=tiles_t.dtype)], dim=0)


def compile_vision_plan(weights: XVLAFoldedWeights, num_cameras: int = 2) -> Dict[str, Any]:
    """Pure-CPU compiler producing the op table, 8-bank weight streams, param16, and sel tables."""
    B = int(num_cameras)
    ops: List[List[int]] = []
    param16_chunks: List[torch.Tensor] = []
    param16_n = 0

    uniq_sel: List[torch.Tensor] = []
    sel_plan_rows: List[List[int]] = []

    def intern_sel(m: torch.Tensor) -> int:
        for i, u in enumerate(uniq_sel):
            if torch.equal(m, u):
                return i
        uniq_sel.append(m.clone())
        return len(uniq_sel) - 1

    def add_sel_plan(plan: List[List[Tuple[int, torch.Tensor]]]) -> int:
        off = len(sel_plan_rows)
        for pairs in plan:
            assert len(pairs) <= 7, f"Expected <=7 pairs, got {len(pairs)}"
            row = [0] * PLAN_WORDS
            row[0] = len(pairs)
            for k, (src_rt, smat) in enumerate(pairs):
                row[1 + 2 * k] = int(src_rt)
                row[1 + 2 * k + 1] = intern_sel(smat)
            sel_plan_rows.append(row)
        return off

    def add_ln_param(g: torch.Tensor, b: torch.Tensor) -> int:
        nonlocal param16_n
        off = param16_n
        param16_chunks.append(row_bcast_tiles(g))
        param16_chunks.append(row_bcast_tiles(b))
        param16_n += 2 * (g.numel() // TILE)
        return off

    def add_dw_param(dw_w: torch.Tensor, dw_b: torch.Tensor) -> int:
        nonlocal param16_n
        off = param16_n
        ct = dw_b.numel() // TILE
        # Per channel tile c: 10 tiles [w(0,0)..w(2,2), b]
        chunks = []
        for c in range(ct):
            for dy in range(3):
                for dx in range(3):
                    v = dw_w[c * TILE : (c + 1) * TILE, dy, dx]
                    chunks.append(v.reshape(1, 1, TILE).expand(1, TILE, TILE).contiguous())
            vb = dw_b[c * TILE : (c + 1) * TILE]
            chunks.append(vb.reshape(1, 1, TILE).expand(1, TILE, TILE).contiguous())
        param16_chunks.append(torch.cat(chunks, dim=0))
        param16_n += ct * 10
        return off

    # Per-core weight & bias streams for the 64 compute cores (x=0..7, y=0..7)!
    core_w8: Dict[Tuple[int, int], List[torch.Tensor]] = {(x, y): [] for y in range(8) for x in range(8)}
    core_w16: Dict[Tuple[int, int], List[torch.Tensor]] = {(x, y): [] for y in range(8) for x in range(8)}
    core_w16_pos: Dict[Tuple[int, int], int] = {(x, y): 0 for y in range(8) for x in range(8)}
    z1 = torch.zeros(1, TILE, TILE, dtype=torch.float32)

    def emit_linear(
        in_b: int, out_b: int, w_kn: torch.Tensor, b_n: torch.Tensor, M_t: int,
        *, rg: int, cg: int, mcast_x: bool, res_b: int = 0xFF, gelu: bool = False,
        mask_idx: Optional[int] = None, W_t: int = 1, r_stripe_override: Optional[int] = None,
    ) -> None:
        K_t = w_kn.shape[0] // TILE
        N_t = w_kn.shape[1] // TILE
        assert N_t % cg == 0 and (rg * cg) % 8 == 0 and rg * cg <= 64
        ct = N_t // cg
        assert ct in (1, 2, 3, 4), f"Unsupported ct={ct}"
        gy = (rg * cg) // 8
        assert gy in (4, 6, 8) if mcast_x else (1 <= gy <= 8)
        k_step = 8 if ct == 1 else 4
        max_rstr = (28 if res_b != 0xFF else 40) if ct == 1 else (80 // ct)
        r_stripe = max_rstr if r_stripe_override is None else min(r_stripe_override, max_rstr)
        if mcast_x:
            assert rg in (1, 2) and M_t % rg == 0 and (M_t // rg) <= r_stripe
            assert gy == 8 if rg == 2 else (gy in (4, 6, 8))
        # Dynamic xmc_off = m_max_core * ct * T32! Require K_t % k_chunk == 0 so xtiles NEVER shrinks on tail!
        m_max_core = min(r_stripe, (M_t + rg - 1) // rg)
        xmc_off = m_max_core * ct * T32
        xmc_lim = (ARENA_BYTES - 16_384) if res_b != 0xFF else ARENA_BYTES
        max_k_tiles = (xmc_lim - xmc_off) // (max(1, m_max_core) * T16)
        # Also cap n_pages per (k0, p) <= 4 (32 tiles << 96-tile CB_W8 ring!)
        max_k_ring = 4 * k_step
        if K_t <= k_step:
            k_chunk = K_t
        else:
            cand = min(K_t, max_k_ring, (max_k_tiles // k_step) * k_step)
            while cand > k_step and (K_t % cand) != 0:
                cand -= k_step
            k_chunk = max(k_step, cand)
            assert K_t % k_chunk == 0, f"K_t={K_t} not divisible by k_chunk={k_chunk}"
        assert xmc_off + m_max_core * k_chunk * T16 <= xmc_lim, "CB_XMC overflow!"

        fl = 0
        if gelu: fl |= FL_GELU
        if res_b != 0xFF: fl |= FL_RES
        if mask_idx is not None: fl |= FL_MASK
        if mcast_x: fl |= FL_MCAST_X

        wt_4d = w_tiles(w_kn)
        bt_3d = row_bcast_tiles(b_n)

        for y in range(gy):
            for x in range(8):
                lid = y * 8 + x
                row_g = lid // cg
                col_g = lid % cg
                r0_c = (row_g * M_t) // rg
                r1_c = ((row_g + 1) * M_t) // rg
                n_stripes = (r1_c - r0_c + r_stripe - 1) // r_stripe
                c0 = col_g * ct
                for _ in range(n_stripes):
                    # Pack bias contiguous inside one 8-tile page (mirror BiasStream::get_contig!)
                    pos = core_w16_pos[(x, y)]
                    if pos != 0 and pos + ct > PAGE_TILES:
                        pad = PAGE_TILES - pos
                        core_w16[(x, y)].append(torch.zeros(pad, TILE, TILE, dtype=torch.float32))
                        pos = 0
                    core_w16[(x, y)].append(bt_3d[c0 : c0 + ct])
                    pos += ct
                    if pos >= PAGE_TILES:
                        pos = 0
                    core_w16_pos[(x, y)] = pos

                    # Pack W in exact [k0, p, kb (step k_step), k_in_step, c_in_p] order -> r0 runs ONCE per k_chunk!
                    for k0 in range(0, K_t, k_chunk):
                        nk = min(k_chunk, K_t - k0)
                        for p in range(0, ct, 2):
                            cs = min(2, ct - p)
                            for kb in range(0, nk, k_step):
                                kn = min(k_step, nk - kb)
                                pg = torch.zeros(PAGE_TILES, TILE, TILE, dtype=torch.float32)
                                for kk in range(kn):
                                    for ci in range(cs):
                                        pg[kk * cs + ci] = wt_4d[k0 + kb + kk, c0 + p + ci]
                                core_w8[(x, y)].append(pg)

        ops.append([
            OP_LINEAR, in_b, out_b, res_b,
            M_t, K_t, N_t, rg, cg, ct, k_chunk, r_stripe,
            0 if mask_idx is None else mask_idx, W_t, gy, fl,
        ])

    def emit_ln(
        in_b: int, out_b: int, M_t: int, C_t: int,
        g: Optional[torch.Tensor] = None, b: Optional[torch.Tensor] = None,
        mask_idx: Optional[int] = None, W_t: int = 1,
    ) -> None:
        fl = 0
        p_off = 0
        if g is not None and b is not None:
            fl |= FL_HAS_GB
            p_off = add_ln_param(g, b)
        if mask_idx is not None:
            fl |= FL_MASK
        ops.append([
            OP_LN, in_b, out_b, 0xFF,
            M_t, C_t, f32_bits(1.0 / float(C_t * TILE)), p_off,
            0 if mask_idx is None else mask_idx, W_t, 0, 0, 0, 0, 0, fl,
        ])

    def emit_dwconv(in_b: int, out_b: int, dw_w: torch.Tensor, dw_b: torch.Tensor, H: int, W_t: int, C_t: int, mask_idx: int) -> None:
        p_off = add_dw_param(dw_w, dw_b)
        ops.append([OP_DWCONV, in_b, out_b, 0xFF, H, W_t, C_t, p_off, mask_idx, 0, 0, 0, 0, 0, 0, 0])

    def emit_down_im2col(in_b: int, out_b: int, H_in: int, W_in_t: int, C_t: int) -> None:
        ops.append([OP_DOWN_IM2COL, in_b, out_b, 0xFF, H_in, W_in_t, C_t, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    def emit_sel(
        in_b: int, out_b: int, in_rpc: int, out_rpc: int, C_t: int, pln_off: int,
        res_b: int = 0xFF, add_pos: bool = False,
    ) -> None:
        fl = (FL_RES if res_b != 0xFF else 0) | (FL_ADD_POS if add_pos else 0)
        ops.append([OP_SEL_XFORM, in_b, out_b, res_b, in_rpc, out_rpc, C_t, pln_off, 0, 0, 0, 0, 0, 0, 0, fl])

    def emit_win_attn(in_b: int, out_b: int, nwin_tot: int, C_t: int) -> None:
        ops.append([OP_WIN_ATTN, in_b, out_b, 0xFF, nwin_tot, C_t, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    def emit_chan_attn(in_b: int, out_b: int, Nr: int, C_t: int) -> None:
        ops.append([OP_CHAN_ATTN, in_b, out_b, 0xFF, Nr, C_t, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    # ---------------- Schedule ALL 4 DaViT Stages + MMP!
    # Schedule table per stage: (rg_qkv, cg_qkv, rg_proj, cg_proj, rg_fc1, cg_fc1, mcast_x)
    # Stage 2 proj/fc2 uses 2-Hub Mode A (rg=2, cg=32 = 64 cores, 2 disjoint parallel Hubs -> 2x faster!)
    stage_sched = [
        (4, 12, 8, 8,  4, 16, False),  # Stage 0: C_t=8
        (2, 24, 4, 16, 2, 32, False),  # Stage 1: C_t=16
        (1, 48, 2, 32, 1, 64, True),   # Stage 2: C_t=32 (2-Hub 64-core fc2/proj!)
        (1, 64, 1, 64, 1, 64, True),   # Stage 3: C_t=64 (1.00x W & 1.00x X!)
    ]
    mask_ids = [C_MASK_W0, C_MASK_W1, C_MASK_W2, C_MASK_W3]

    # Current primary feature buffer is BUF_A after conv0!
    for s_idx, st in enumerate(weights.davit_stages):
        H, W, dim = st.h, st.w, st.dim
        W_t = (W + TILE - 1) // TILE
        Ct = dim // TILE
        M_img = B * H * W_t
        m_id = mask_ids[s_idx]
        rg_qkv, cg_qkv, rg_pr, cg_pr, rg_f1, cg_f1, mc = stage_sched[s_idx]

        # Patch embed / downsampler
        if s_idx == 0:
            emit_linear(BUF_IN, BUF_B, st.conv_w, st.conv_b, M_img, rg=8, cg=8, mcast_x=False, mask_idx=m_id, W_t=W_t)
            emit_ln(BUF_B, BUF_A, M_img, Ct, st.conv_norm_g, st.conv_norm_b, mask_idx=m_id, W_t=W_t)
        else:
            prev = weights.davit_stages[s_idx - 1]
            H_in, W_in_t, Ct_in = prev.h, (prev.w + TILE - 1) // TILE, prev.dim // TILE
            emit_ln(BUF_A, BUF_B, B * H_in * W_in_t, Ct_in, st.conv_norm_g, st.conv_norm_b, mask_idx=mask_ids[s_idx - 1], W_t=W_in_t)
            emit_down_im2col(BUF_B, BUF_C, H_in, W_in_t, Ct_in)
            w_lin = st.conv_w.permute(2, 3, 1, 0).reshape(9 * prev.dim, dim).contiguous()
            emit_linear(BUF_C, BUF_A, w_lin, st.conv_b, M_img, rg=rg_pr, cg=cg_pr, mcast_x=mc, mask_idx=m_id, W_t=W_t)

        nwin, wp_plan = _build_win_part_plan(H, W)
        wr_plan = _build_win_rev_plan(H, W)
        wp_off = add_sel_plan(wp_plan)
        wr_off = add_sel_plan(wr_plan)
        M_win = B * nwin * C.DAVIT_WIN_T

        for sb, cb in st.blocks:
            # --- SpatialBlock (in: BUF_A, out: BUF_A)
            emit_dwconv(BUF_A, BUF_B, sb.dw1_w, sb.dw1_b, H, W_t, Ct, m_id)       # BUF_B = x_res!
            emit_ln(BUF_B, BUF_A, M_img, Ct, sb.ln1_g, sb.ln1_b, mask_idx=m_id, W_t=W_t)
            emit_sel(BUF_A, BUF_D, H * W_t, nwin * C.DAVIT_WIN_T, Ct, wp_off)     # BUF_D = X_win
            emit_linear(BUF_D, BUF_C, sb.w_qkv, sb.b_qkv, M_win, rg=rg_qkv, cg=cg_qkv, mcast_x=mc)
            emit_win_attn(BUF_C, BUF_D, B * nwin, Ct)
            emit_linear(BUF_D, BUF_A, sb.w_proj, sb.b_proj, M_win, rg=rg_pr, cg=cg_pr, mcast_x=mc)
            emit_sel(BUF_A, BUF_D, nwin * C.DAVIT_WIN_T, H * W_t, Ct, wr_off, res_b=BUF_B)
            emit_dwconv(BUF_D, BUF_A, sb.dw2_w, sb.dw2_b, H, W_t, Ct, m_id)       # BUF_A = x_res!
            emit_ln(BUF_A, BUF_B, M_img, Ct)                                       # LN2 folded!
            emit_linear(BUF_B, BUF_C, sb.w_fc1, sb.b_fc1, M_img, rg=rg_f1, cg=cg_f1, mcast_x=mc, gelu=True)
            emit_linear(BUF_C, BUF_D, sb.w_fc2, sb.b_fc2, M_img, rg=rg_pr, cg=cg_pr, mcast_x=mc, res_b=BUF_A, mask_idx=m_id, W_t=W_t)

            # --- ChannelBlock (in: BUF_D, out: BUF_A)
            emit_dwconv(BUF_D, BUF_A, cb.dw1_w, cb.dw1_b, H, W_t, Ct, m_id)       # BUF_A = x_res!
            emit_ln(BUF_A, BUF_B, M_img, Ct, mask_idx=m_id, W_t=W_t)              # LN1 folded + zero pad rows!
            emit_linear(BUF_B, BUF_C, cb.w_qkv, cb.b_qkv, M_img, rg=rg_qkv, cg=cg_qkv, mcast_x=mc, mask_idx=m_id, W_t=W_t)
            emit_chan_attn(BUF_C, BUF_B, H * W_t, Ct)
            emit_linear(BUF_B, BUF_D, cb.w_proj, cb.b_proj, M_img, rg=rg_pr, cg=cg_pr, mcast_x=mc, res_b=BUF_A, mask_idx=m_id, W_t=W_t)
            emit_dwconv(BUF_D, BUF_B, cb.dw2_w, cb.dw2_b, H, W_t, Ct, m_id)       # BUF_B = x_res!
            emit_ln(BUF_B, BUF_D, M_img, Ct)                                       # LN2 folded!
            emit_linear(BUF_D, BUF_C, cb.w_fc1, cb.b_fc1, M_img, rg=rg_f1, cg=cg_f1, mcast_x=mc, gelu=True)
            emit_linear(BUF_C, BUF_A, cb.w_fc2, cb.b_fc2, M_img, rg=rg_pr, cg=cg_pr, mcast_x=mc, res_b=BUF_B, mask_idx=m_id, W_t=W_t)

    # ---------------- MultiModalProjector (in: BUF_A [B*7, 64], out: BUF_OUT [B*2, 32]!)
    mmp_off = add_sel_plan(_build_mmp_plan())
    emit_sel(BUF_A, BUF_B, 7, 2, 64, mmp_off, add_pos=True)
    emit_linear(BUF_B, BUF_D, weights.mmp_proj_w, torch.zeros(1024), B * 2, rg=1, cg=32, mcast_x=True)
    emit_ln(BUF_D, BUF_OUT, B * 2, 32, weights.mmp_norm_g, weights.mmp_norm_b, mask_idx=C_MASK_MMP, W_t=2)

    # Pack 8-bank perfectly-balanced weight arenas (bank = x -> 0.00% bank imbalance!)
    bank_w8: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    bank_w16: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    bank_w8_p = [0] * N_DRAM_BANKS
    bank_w16_p = [0] * N_DRAM_BANKS
    core_plan: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}

    for y in range(10):
        for x in range(12):
            if x >= 8 or y >= 8:
                core_plan[(x, y)] = (0, 0, 0, 0, 0)
                continue
            t8 = _pad_pages(torch.cat(core_w8[(x, y)], dim=0))
            t16 = _pad_pages(torch.cat(core_w16[(x, y)], dim=0))
            b = x
            off8 = bank_w8_p[b] * PAGE_TILES * T8
            off16 = bank_w16_p[b] * PAGE_TILES * T16
            n8_p = t8.shape[0] // PAGE_TILES
            n16_p = t16.shape[0] // PAGE_TILES
            bank_w8[b].append(t8)
            bank_w16[b].append(t16)
            bank_w8_p[b] += n8_p
            bank_w16_p[b] += n16_p
            core_plan[(x, y)] = (b, off8, n8_p, off16, n16_p)

    assert len(set(bank_w8_p)) == 1, f"Expected exact 8-bank balance, got {bank_w8_p}"
    assert len(set(bank_w16_p)) == 1, f"Expected exact 8-bank w16 balance, got {bank_w16_p}"

    pos7 = torch.zeros(7, TILE, 2048, dtype=torch.float32)
    pos7[:, :7, :] = weights.mmp_pos_plus_temp
    mmp_pos = pos7.reshape(7 * TILE, 2048).contiguous()

    return {
        "ops": ops,
        "core_plan": core_plan,
        "bank_w8": bank_w8,
        "bank_w16": bank_w16,
        "bank_w8_p": bank_w8_p,
        "bank_w16_p": bank_w16_p,
        "param16": torch.cat(param16_chunks, dim=0),
        "sel_tiles": torch.stack(uniq_sel, dim=0),
        "sel_plan": sel_plan_rows,
        "mmp_pos": mmp_pos,
    }


class XVLAVisionWeightsOnDevice:
    """Shared 8-bank bfp8/bf16 weights, op-table, selection tables & scratch buffers for Stage 1."""

    def __init__(
        self,
        device,
        weights: XVLAFoldedWeights,
        registry: PersistentBufferRegistry,
        *,
        num_cameras: int = 2,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.num_cameras = int(num_cameras)
        self.ncol = int(ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        plan = compile_vision_plan(weights, num_cameras=self.num_cameras)
        self.ops = plan["ops"]
        self.n_ops = len(self.ops)
        self.core_plan = plan["core_plan"]
        self.total_w8_bytes = sum(plan["bank_w8_p"]) * PAGE_TILES * T8
        self.total_w16_bytes = sum(plan["bank_w16_p"]) * PAGE_TILES * T16

        w8_stack = torch.stack([torch.cat(plan["bank_w8"][b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        w16_stack = torch.stack([torch.cat(plan["bank_w16"][b], dim=0).to(torch.bfloat16) for b in range(N_DRAM_BANKS)], dim=0)
        self.w8_arena = registry.register("xv/w8_arena", upload_bank_striped_arena(device, w8_stack, dtype=ttnn.bfloat8_b))
        self.w16_arena = registry.register("xv/w16_arena", upload_bank_striped_arena(device, w16_stack, dtype=ttnn.bfloat16))

        def up_bf16(name: str, t: torch.Tensor):
            return registry.register(
                name,
                ttnn.from_torch(
                    t.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
                ),
            )

        def up_u32_rm(name: str, rows: List[List[int]]):
            t = torch.tensor([[_to_i32(v) for v in r] for r in rows], dtype=torch.int32)
            return registry.register(
                name,
                ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
            )

        self.op_table = up_u32_rm("xv/op_table", self.ops)
        self.param16 = up_bf16("xv/param16", plan["param16"].reshape(-1, TILE))
        self.sel_tiles = up_bf16("xv/sel_tiles", plan["sel_tiles"].reshape(-1, TILE))
        self.sel_plan = up_u32_rm("xv/sel_plan", plan["sel_plan"])
        self.mmp_pos = up_bf16("xv/mmp_pos", plan["mmp_pos"])
        self.consts = registry.register("xv/consts", _make_vision_constants(device))

        # Fixed-address DRAM scratch buffers (sized for num_cameras! Stage 0 M_win*Ct = B*125*8 = 2000 tiles!)
        B = self.num_cameras
        self.buf_a = up_bf16("xv/buf_a", torch.zeros(B * 25 * 5 * TILE, 8 * TILE))    # 2,000 * (B/2) tiles
        self.buf_b = up_bf16("xv/buf_b", torch.zeros(B * 25 * 5 * TILE, 8 * TILE))    # 2,000 * (B/2) tiles
        self.buf_c = up_bf16("xv/buf_c", torch.zeros(B * 56 * 2 * TILE, 32 * TILE))   # 7,168 * (B/2) tiles
        self.buf_d = up_bf16("xv/buf_d", torch.zeros(B * 25 * 5 * TILE, 8 * TILE))    # 2,000 * (B/2) tiles


class XVLAVisionProgram:
    """Persistent Stage 1 ``ttnn.generic_op`` program."""

    def __init__(self, device, shared: XVLAVisionWeightsOnDevice, preset: C.XVLACompiledPreset) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def build_descriptor(self, *, in_im2col, out_img_feats):
        import ttnn

        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        hub = self._noc[(self.ncol - 1, 9)]
        hub0 = self._noc[(self.ncol - 2, 9)]
        common = [
            hub[0], hub[1],
            hub0[0], hub0[1],
            *self._rect((0, 0), (self.ncol - 1, 9)),
            *self._rect((0, 0), (7, 3)),
            *self._rect((0, 4), (7, 7)),
            *self._rect((0, 0), (7, 5)),
            *self._rect((0, 0), (7, 7)),
            *self._rect((8, 0), (8, 7)),
            *self._rect((8, 0), (8, 3)),
            *self._rect((8, 4), (8, 7)),
            addr(in_im2col), addr(sh.buf_a), addr(sh.buf_b), addr(sh.buf_c), addr(sh.buf_d), addr(out_img_feats),
            addr(sh.op_table), addr(sh.param16), addr(sh.sel_tiles), addr(sh.sel_plan),
            addr(sh.mmp_pos), addr(sh.consts), addr(sh.w8_arena), addr(sh.w16_arena),
        ]
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32

        def cbd(pages, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=ARENA_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=CB_ACC, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_XMC, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_AUX, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OUT16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_TMP16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_TMP32, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
        ]
        cbs = [
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(W16_PAGES * PAGE_TILES, CB_W16, bf16, T16),
            cbd(N_CONST, CB_CONST, bf16, T16),
            cbd(2, CB_OPD, bf16, OPD_BYTES),
            cbd(1, CB_SYNC, bf16, SYNC_BYTES),
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
        ]

        ct = [
            sh.n_ops,
            f32_bits(1e-5),
            sh.num_cameras,
            *ttnn.TensorAccessorArgs(in_im2col).get_compile_time_args(),
        ]
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                cid = y * self.ncol + x
                bank, off8, n8_p, off16, n16_p = sh.core_plan[(x, y)]
                rt[x][y] = [x, y, cid, bank, off8, n8_p, off16, n16_p]
                rt_t[x][y] = [x, y, cid]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("XVLA_NCOL", str(self.ncol)),
            ("XVLA_MM_FID", str(self.preset.mm_fidelity)),
            ("XVLA_ATT_FID", str(self.preset.att_fidelity)),
        ]
        if os.environ.get("XV_PROF") == "1":
            defines.append(("XV_PROF", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=XV_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=XV_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=XV_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt_t, common_runtime_args=[], defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, *, in_im2col, out_img_feats) -> None:
        import ttnn

        sh = self.shared
        io = [
            in_im2col, out_img_feats, sh.buf_a, sh.buf_b, sh.buf_c, sh.buf_d,
            sh.op_table, sh.param16, sh.sel_tiles, sh.sel_plan, sh.mmp_pos,
            sh.consts, sh.w8_arena, sh.w16_arena,
        ]
        ttnn.generic_op(io, self.build_descriptor(in_im2col=in_im2col, out_img_feats=out_img_feats))
