# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (``LW_VAE_ENC``) host driver: Row-Aligned TILE_LAYOUT + Associative FPU Shift + 2D Multicast 3D Causal VAE."""

from __future__ import annotations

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
from .. import config as C
from ..weights import LongWAMFoldedWeights, VAE3DResBlockWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LV_KERNELS = {r: str(KDIR / f"lv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match lv_defs.hpp
OP_DONE, OP_CONV, OP_RMS, OP_AVGDOWN, OP_MID_ATTN, OP_PATCH4 = 0, 1, 2, 3, 4, 5
CF_3X3X3, CF_3X3_S2, CF_TIME_S2, CF_1X1 = 0, 1, 2, 3
CF_ADD_RES = 4
BUF_PIX, BUF_B0, BUF_B1, BUF_B2, BUF_B3, BUF_QKV, BUF_MOUT, BUF_VTOK = 0, 1, 2, 3, 4, 5, 6, 7

VC_M16, VC_M24, VC_M28 = 16, 17, 18
VC_N = 20

CB_IN0, CB_W, CB_RES, CB_OUT, CB_GAM, CB_SQ, CB_RSTD = 0, 1, 2, 3, 4, 5, 6
CB_ACC0, CB_ACC1, CB_ACC2 = 7, 8, 9
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_ARENA = 10, 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_BIAS, CB_OPD, CB_ROWRDY, CB_SYNC = 18, 19, 20, 21, 22

ARENA_BYTES = 16 * 69_632  # 1,114,112 B (1088 KB = 1024*T8 = 544*T16 = 272*T32)
OPD_BYTES = 256
SYNC_BYTES = 64 * 16 + 72 * 128  # 10,240 B
T8, T16, T32 = 1088, 2048, 4096


def make_shared_constants(device):
    """4 constant bf16 tiles shared with Stages 2, 3, 4: [CST_ONES, CST_IDENT, CST_ZERO, CST_E0]."""
    import ttnn

    ones = torch.ones(TILE, TILE)
    ident = torch.eye(TILE)
    zero = torch.zeros(TILE, TILE)
    e0 = torch.zeros(TILE, TILE)
    e0[:, 0] = 1.0
    t = torch.stack([ones, ident, zero, e0], dim=0).reshape(4 * TILE, TILE).to(torch.bfloat16).contiguous()
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def make_vae_constants(device):
    """20 constant bf16 tiles for Stage 1 (shift/decimate/avg/mask matrices, exact 0/1/0.25 entries)."""
    import ttnn

    tiles = [torch.zeros(TILE, TILE, dtype=torch.float32) for _ in range(VC_N)]
    tiles[0].fill_(1.0)  # VC_ONES
    tiles[1] = torch.eye(TILE, dtype=torch.float32)  # VC_IDENT
    # tiles[2] = VC_ZERO
    tiles[3][:, 0] = 1.0  # VC_E0

    # VC_S_DN: [r, r-1] = 1 for r=1..31 (shift rows down by 1 -> dx=-1)
    for r in range(1, TILE):
        tiles[4][r, r - 1] = 1.0
    # VC_S_UP: [r, r+1] = 1 for r=0..30 (shift rows up by 1 -> dx=+1)
    for r in range(TILE - 1):
        tiles[5][r, r + 1] = 1.0
    # VC_E_0_31 & VC_E_31_0
    tiles[6][0, 31] = 1.0
    tiles[7][31, 0] = 1.0
    # VC_D_EV0, VC_D_EV1, VC_D_OD0, VC_D_OD1
    for r in range(16):
        tiles[8][r, 2 * r] = 1.0
        tiles[9][16 + r, 2 * r] = 1.0
        tiles[10][r, 2 * r + 1] = 1.0
        tiles[11][16 + r, 2 * r + 1] = 1.0
    # VC_D2_A & VC_D2_B
    for r in range(15):
        tiles[12][r, 2 * r + 2] = 1.0
        tiles[13][16 + r, 2 * r + 2] = 1.0
    tiles[13][15, 0] = 1.0
    # VC_AVG0 & VC_AVG1
    for r in range(16):
        tiles[14][r, 2 * r] = 0.25
        tiles[14][r, 2 * r + 1] = 0.25
        tiles[15][16 + r, 2 * r] = 0.25
        tiles[15][16 + r, 2 * r + 1] = 0.25
    # Padding row masks: VC_M16 (W=112), VC_M24 (W=56), VC_M28 (W=28)
    tiles[16][:16, :] = 1.0
    tiles[17][:24, :] = 1.0
    tiles[18][:28, :] = 1.0
    # VC_MSK28: MidAttn col mask (0..27 valid, 28..31 = -1e9)
    tiles[19][:, 28:] = C.MASK_NEG

    t = torch.stack(tiles, dim=0).reshape(VC_N * TILE, TILE).to(torch.bfloat16).contiguous()
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _pad_mask_id(w: int) -> int:
    rem = w % TILE
    if rem == 0:
        return 0
    if rem == 16:
        return VC_M16
    if rem == 24:
        return VC_M24
    if rem == 28:
        return VC_M28
    raise ValueError(f"Unsupported width remainder {rem} for W={w}")


def _conv3x3x3_assoc_cg_items(w_oithw: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3, 3, 3]`` into ``n_cg`` items, each ``[9 * c_in_t * (3 * c_blk), 32, 32]``.

    Outer ``dt = 0..2``, middle ``dy = 0..2``, inner ``k = 0..c_in_t-1``, innermost ``3 * c_blk`` ordered as
    ``[dx=1 (center), dx=0 (dx=-1), dx=2 (dx=+1)]``!
    """
    cout, cin, kt, kh, kw = w_oithw.shape
    assert kt == 3 and kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_in_t = cin // TILE
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    dx_order = (1, 0, 2)

    wt = [
        [[w_tiles(w_oithw[:, :, dt, dy, dx].t().contiguous()) for dx in range(3)] for dy in range(3)]
        for dt in range(3)
    ]
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        blocks = []
        for dt in range(3):
            for dy in range(3):
                cat_dx = torch.cat([wt[dt][dy][dx][:, c0 : c0 + c_blk] for dx in dx_order], dim=1)
                blocks.append(cat_dx.reshape(c_in_t * 3 * c_blk, TILE, TILE))
        items.append(torch.cat(blocks, dim=0).contiguous())
    return items


def _conv3x3_s2_assoc_cg_items(w_oihw: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3, 3]`` stride-2 into ``n_cg`` items, each ``[3 * c_in_t * (3 * c_blk), 32, 32]``."""
    cout, cin, kh, kw = w_oihw.shape
    assert kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_in_t = cin // TILE
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    wt = [[w_tiles(w_oihw[:, :, dy, dx].t().contiguous()) for dx in range(3)] for dy in range(3)]
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        blocks = []
        for dy in range(3):
            cat_dx = torch.cat([wt[dy][dx][:, c0 : c0 + c_blk] for dx in (0, 1, 2)], dim=1)
            blocks.append(cat_dx.reshape(c_in_t * 3 * c_blk, TILE, TILE))
        items.append(torch.cat(blocks, dim=0).contiguous())
    return items


def _time3_cg_items(w_oit: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3]`` into ``n_cg`` items, each ``[3 * c_in_t * c_blk, 32, 32]``."""
    cout, cin, kt = w_oit.shape
    assert kt == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    taps = [w_tiles(w_oit[:, :, dt].t().contiguous()) for dt in range(3)]
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        parts = [taps[dt][:, c0 : c0 + c_blk].reshape(-1, TILE, TILE) for dt in range(3)]
        items.append(torch.cat(parts, dim=0).contiguous())
    return items


def _linear_cg_items(w_kn: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[K, N]`` into ``n_cg`` items, each ``[k_t * c_blk, 32, 32]`` K-major."""
    wt = w_tiles(w_kn)
    n_t = wt.shape[1]
    assert n_t % c_blk == 0
    n_cg = n_t // c_blk
    return [wt[:, cg * c_blk : (cg + 1) * c_blk].reshape(-1, TILE, TILE).contiguous() for cg in range(n_cg)]


class LongWAMVAEWeightsOnDevice:
    """Packed Stage 1 (``LW_VAE_ENC``) 8-bank chunk-striped bfp8 weights, op table, & TILE_LAYOUT scratch."""

    def __init__(
        self,
        device,
        weights: LongWAMFoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        v = weights.vae
        dram = ttnn.DRAM_MEMORY_CONFIG

        bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        cur_tiles_per_bank = 0
        vec_chunks: List[torch.Tensor] = []
        cur_vec_tiles = 0
        ops: List[Tuple[int, ...]] = []

        def add_w_8bank(items: List[torch.Tensor], *, exact_4way: bool = False) -> Tuple[int, int, int]:
            """Split EACH cg item across all 8 DRAM banks for parallel vertical weight multicast!

            When ``exact_4way=True`` (used for ``n_cg == 20``, where 4 senders each read 2 banks),
            item of ``t_item`` tiles (divisible by 4, e.g. 540) is packed into 4 contiguous
            ``pair_t = t_item // 4`` chunks, each split across bank ``2*ly`` (``c0 = ceil(pair_t/2)``)
            and bank ``2*ly+1`` (``c1 = pair_t - c0`` + optional 1 pad tile), keeping L1 exact ``t_item`` tiles!
            """
            nonlocal cur_tiles_per_bank
            off = cur_tiles_per_bank * T8
            t_item = items[0].shape[0]
            per_bank: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]

            if exact_4way:
                assert t_item % 4 == 0, t_item
                pair_t = t_item // 4
                c0 = (pair_t + 1) // 2
                c1 = pair_t - c0
                chunk_t = c0
                w_tiles_l1 = t_item
                zpad = torch.zeros(c0 - c1, TILE, TILE, dtype=items[0].dtype) if c0 > c1 else None
                for ten in items:
                    for ly in range(4):
                        p = ten[ly * pair_t : (ly + 1) * pair_t]
                        per_bank[2 * ly].append(p[:c0])
                        b1_ten = p[c0:] if zpad is None else torch.cat([p[c0:], zpad], dim=0)
                        per_bank[2 * ly + 1].append(b1_ten)
            else:
                chunk_t = (t_item + N_DRAM_BANKS - 1) // N_DRAM_BANKS
                pad_t = N_DRAM_BANKS * chunk_t - t_item
                w_tiles_l1 = N_DRAM_BANKS * chunk_t
                for ten in items:
                    if pad_t > 0:
                        ten = torch.cat([ten, torch.zeros(pad_t, TILE, TILE, dtype=ten.dtype)], dim=0)
                    ten8 = ten.reshape(N_DRAM_BANKS, chunk_t, TILE, TILE)
                    for b in range(N_DRAM_BANKS):
                        per_bank[b].append(ten8[b])

            for b in range(N_DRAM_BANKS):
                bank_chunks[b].append(torch.cat(per_bank[b], dim=0))
            cur_tiles_per_bank += len(items) * chunk_t
            return off, chunk_t, w_tiles_l1

        def add_vec(vec_1d: torch.Tensor) -> int:
            nonlocal cur_vec_tiles
            off = cur_vec_tiles
            tiles = row_bcast_tiles(vec_1d.to(torch.bfloat16))
            vec_chunks.append(tiles)
            cur_vec_tiles += tiles.shape[0]
            return off

        def emit_op(
            kind: int, flags: int = 0, src: int = 0, dst: int = 0, res: int = 0,
            t_in: int = 0, h_in: int = 0, w_in_t: int = 0, c_in_t: int = 0,
            t_out: int = 0, h_out: int = 0, w_out_t: int = 0, c_out_t: int = 0,
            c_blk: int = 0, w_off: int = 0, vec_off: int = 0,
            aux0: int = 0, aux1: int = 0, aux2: int = 0, aux3: int = 0,
        ) -> None:
            ops.append((
                kind, flags, src, dst, res,
                t_in, h_in, w_in_t, c_in_t,
                t_out, h_out, w_out_t, c_out_t,
                c_blk, w_off, vec_off,
                aux0, aux1, aux2, aux3,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ))

        def emit_rms(src: int, dst: int, t: int, h: int, w: int, c: int, gamma: torch.Tensor, silu: bool) -> None:
            voff = add_vec(gamma)
            wt = (w + TILE - 1) // TILE
            emit_op(
                OP_RMS, 1 if silu else 0, src, dst, 0,
                t, h, wt, c // TILE, t, h, wt, c // TILE,
                0, 0, voff, f32_bits(1.0 / float(c)), f32_bits(1e-12 / float(c)),
            )

        def emit_conv3x3x3(
            src: int, dst: int, t: int, h: int, w: int,
            w_oithw: torch.Tensor, b: torch.Tensor, c_blk: int, ring_s: int,
            *, res_buf: Optional[int] = None,
        ) -> None:
            cout, cin = w_oithw.shape[0], w_oithw.shape[1]
            c_in_t, c_out_t = cin // TILE, cout // TILE
            n_cg = c_out_t // c_blk
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_conv3x3x3_assoc_cg_items(w_oithw, c_blk), exact_4way=(n_cg == 20))
            voff = add_vec(b)
            flags = CF_3X3X3 | (CF_ADD_RES if res_buf is not None else 0)
            wt = (w + TILE - 1) // TILE
            emit_op(
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                t, h, wt, c_in_t, t, h, wt, c_out_t,
                c_blk, woff, voff, _pad_mask_id(w), chunk_t, ring_s, w_tiles_l1,
            )

        def emit_spatial_s2(
            src: int, dst: int, t: int, h_in: int, w_in: int,
            w_oihw: torch.Tensor, b: torch.Tensor, c_blk: int,
        ) -> None:
            cout, cin = w_oihw.shape[0], w_oihw.shape[1]
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_conv3x3_s2_assoc_cg_items(w_oihw, c_blk))
            voff = add_vec(b)
            h_out, w_out = h_in // 2, w_in // 2
            emit_op(
                OP_CONV, CF_3X3_S2, src, dst, 0,
                t, h_in, (w_in + TILE - 1) // TILE, cin // TILE,
                t, h_out, (w_out + TILE - 1) // TILE, cout // TILE,
                c_blk, woff, voff, _pad_mask_id(w_out), chunk_t, 4, w_tiles_l1,
            )

        def emit_time_s2(
            src: int, dst: int, t_in: int, h: int, w: int,
            w_oit: torch.Tensor, b: torch.Tensor, c_blk: int,
        ) -> None:
            cout, cin = w_oit.shape[0], w_oit.shape[1]
            t_out = (t_in + 1) // 2
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_time3_cg_items(w_oit, c_blk))
            voff = add_vec(b)
            wt = (w + TILE - 1) // TILE
            emit_op(
                OP_CONV, CF_TIME_S2, src, dst, 0,
                t_in, h, wt, cin // TILE, t_out, h, wt, cout // TILE,
                c_blk, woff, voff, _pad_mask_id(w), chunk_t, 2, w_tiles_l1,
            )

        def emit_conv1x1(
            src: int, dst: int, t: int, h: int, w: int,
            w_kn: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, res_buf: Optional[int] = None,
        ) -> None:
            cin, cout = w_kn.shape[0], w_kn.shape[1]
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_linear_cg_items(w_kn, c_blk))
            voff = add_vec(b)
            flags = CF_1X1 | (CF_ADD_RES if res_buf is not None else 0)
            wt = (w + TILE - 1) // TILE
            emit_op(
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                t, h, wt, cin // TILE, t, h, wt, cout // TILE,
                c_blk, woff, voff, _pad_mask_id(w), chunk_t, 2, w_tiles_l1,
            )

        def emit_resblock(
            rb: VAE3DResBlockWeights, src: int, dst: int, tmp: int, short_tmp: int,
            t: int, h: int, w: int, cb1: int, rs1: int, cb2: int, rs2: int,
        ) -> None:
            cin = rb.conv1_w.shape[1]
            cout = rb.conv1_w.shape[0]
            if rb.short_w is not None:
                emit_conv1x1(src, short_tmp, t, h, w, rb.short_w.t().contiguous(), rb.short_b, cb1)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, t, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3x3(tmp, dst, t, h, w, rb.conv1_w, rb.conv1_b, cb1, rs1)
            emit_rms(dst, tmp, t, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3x3(tmp, dst, t, h, w, rb.conv2_w, rb.conv2_b, cb2, rs2, res_buf=res_id)

        # ---- Build exact 56-op 3D Causal T=13 Wan2.2 VAE Encoder schedule (ZERO 3-slice DRAM spills!) ----
        # 1. conv_in: PIX [13, 112, 7t, 1t] -> B0 [13, 112, 7t, 5t], c_blk=1 (n_cg=5, S=4)
        emit_conv3x3x3(BUF_PIX, BUF_B0, 13, 112, 224, v.conv_in_w, v.conv_in_b, c_blk=1, ring_s=4)

        # 2. 4 DownBlocks: (cb_r0c1, rs_r0c1, cb_other, rs_other, cb_s2, cb_ts2)
        blk_specs = [
            (1, 4, 1, 4, 1, 0),  # Block 0 (160->160, 13x112x224): n_cg=5, S=4
            (2, 4, 1, 3, 2, 2),  # Block 1 (160->320, 13x56x112): r0.c1 n_cg=5 S=4; 320->320 n_cg=10 S=3
            (2, 3, 1, 2, 2, 2),  # Block 2 (320->640, 7x28x56):   r0.c1 n_cg=10 S=3; 640->640 n_cg=20 S=2
            (1, 4, 1, 4, 0, 0),  # Block 3 (640->640, 4x14x28):   n_cg=20, S=4
        ]
        cur_t, cur_h, cur_w = 13, 112, 224
        cur_buf = BUF_B0

        for bi, db in enumerate(v.down_blocks):
            cb1, rs1, cb2, rs2, cb_sd, cb_td = blk_specs[bi]
            free = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free[0], free[1], free[2]
            emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t, cur_h, cur_w, cb1, rs1, cb2, rs2)
            emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t, cur_h, cur_w, cb2, rs2, cb2, rs2)
            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                emit_spatial_s2(s2, s1, cur_t, cur_h, cur_w, db.down_w, db.down_b, c_blk=cb_sd)
                if db.time_w is not None:
                    nt = (cur_t + 1) // 2
                    emit_time_s2(s1, s2, cur_t, nh, nw, db.time_w, db.time_b, c_blk=cb_td)
                    main_buf = s2
                else:
                    nt = cur_t
                    main_buf = s1
                emit_op(
                    OP_AVGDOWN, db.factor_t, main_buf, s3, cur_buf,
                    cur_t, cur_h, (cur_w + TILE - 1) // TILE, db.in_dim // TILE,
                    nt, nh, (nw + TILE - 1) // TILE, db.out_dim // TILE,
                    aux0=db.factor_s,
                )
                cur_t, cur_h, cur_w = nt, nh, nw
                cur_buf = s3
            else:
                emit_op(
                    OP_AVGDOWN, 1, s2, s3, cur_buf,
                    cur_t, cur_h, (cur_w + TILE - 1) // TILE, db.in_dim // TILE,
                    cur_t, cur_h, (cur_w + TILE - 1) // TILE, db.out_dim // TILE,
                    aux0=1,
                )
                cur_buf = s3

        # 3. MidBlock at [4, 14, 28, 640] (W_t = 1, C_t = 20)
        free = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free[0], free[1], free[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 4, 14, 28, 1, 4, 1, 4)
        emit_rms(s1, s2, 4, 14, 28, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 4, 14, 28, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=6)  # 60/6 = 10 cgs
        emit_op(OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 4, 14, 1, 20, 4, 14, 1, 20)
        emit_conv1x1(BUF_MOUT, s2, 4, 14, 28, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=2, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 4, 14, 28, 1, 4, 1, 4)

        # 4. Head + Fused QuantConv/Std/Patchify -> VTOK [13*32, 3072]
        emit_rms(s1, s2, 4, 14, 28, 640, v.norm_out_g, silu=True)
        emit_conv3x3x3(s2, s3, 4, 14, 28, v.conv_out_w, v.conv_out_b, c_blk=1, ring_s=4)  # n_cg=3, S=4
        woff_patch, chunk_patch, _ = add_w_8bank(_linear_cg_items(v.fused_patch_w, c_blk=4))
        voff_patch = add_vec(v.fused_patch_b)
        emit_op(
            OP_PATCH4, 0, s3, BUF_VTOK, 0,
            4, 14, 1, 12, 4, 7, 1, 96,
            4, woff_patch, voff_patch, 0, chunk_patch,
        )

        self.n_ops = len(ops)
        assert self.n_ops <= 72, f"Too many VAE ops: {self.n_ops}"

        arena_t = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w_arena = registry.register("lv/w_arena", upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat8_b))
        self.vec = registry.register(
            "lv/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "lv/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = registry.register("lv/vae_consts", make_vae_constants(device))

        # Persistent TILE_LAYOUT scratch buffers (4 x 50,960 tiles = 4 x 104 MB; BUF_B4 eliminated!)
        def alloc_tile(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
            )

        self.b0 = alloc_tile("lv/b0", 13 * 784 * TILE, 5 * TILE)
        self.b1 = alloc_tile("lv/b1", 13 * 784 * TILE, 5 * TILE)
        self.b2 = alloc_tile("lv/b2", 13 * 784 * TILE, 5 * TILE)
        self.b3 = alloc_tile("lv/b3", 13 * 784 * TILE, 5 * TILE)
        self.bqkv = alloc_tile("lv/bqkv", 4 * 14 * TILE, 60 * TILE)
        self.bmout = alloc_tile("lv/bmout", 4 * 14 * TILE, 20 * TILE)


class LongWAMVAEEncProgram:
    """Persistent Stage 1 ``ttnn.generic_op`` program (3D Causal T=13 Wan2.2 VAE Encoder + Fused Patchify)."""

    def __init__(self, device, shared: LongWAMVAEWeightsOnDevice, preset: C.LongWAMCompiledPreset) -> None:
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

    def build_descriptor(self, pix_patch, clean_tokens):
        import ttnn

        sh = self.shared
        common = [
            int(pix_patch.buffer_address()),
            int(sh.b0.buffer_address()),
            int(sh.b1.buffer_address()),
            int(sh.b2.buffer_address()),
            int(sh.b3.buffer_address()),
            int(sh.bqkv.buffer_address()),
            int(sh.bmout.buffer_address()),
            int(clean_tokens.buffer_address()),
            int(sh.w_arena.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.consts.buffer_address()),
            int(sh.optab.buffer_address()),
        ]
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_RSTD] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[CB_MF] = ttnn.UnpackToDestMode.UnpackToDestFp32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_W, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_RES, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OUT, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_GAM, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SQ, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_RSTD, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ACC0, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ACC1, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ACC2, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=ttnn.bfloat16, page_size=ARENA_BYTES),
        ]

        cbs = [
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
            ttnn.CBDescriptor(
                total_size=VC_N * T16, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_CONST, data_format=ttnn.bfloat16, page_size=T16)],
            ),
            ttnn.CBDescriptor(
                total_size=6 * T16, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_BIAS, data_format=ttnn.bfloat16, page_size=T16)],
            ),
            ttnn.CBDescriptor(
                total_size=4 * OPD_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OPD, data_format=ttnn.uint32, page_size=OPD_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=4 * 16, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_ROWRDY, data_format=ttnn.uint32, page_size=16)],
            ),
            ttnn.CBDescriptor(
                total_size=SYNC_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_SYNC, data_format=ttnn.uint32, page_size=SYNC_BYTES)],
            ),
        ]

        ct = [sh.n_ops] + list(ttnn.TensorAccessorArgs(sh.b0).get_compile_time_args())
        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        nocx = [self._noc[(xx, 0)][0] if xx < self.ncol else 0 for xx in range(12)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]
        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = [
                    x, y, y * self.ncol + x, hubx, huby,
                    min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                    *nocx, *nocy,
                ]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [("LW_NCOL", str(self.ncol)), ("LV_CONV_FID", "2")]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LV_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LV_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LV_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, pix_patch, clean_tokens):
        import ttnn

        sh = self.shared
        io = [
            pix_patch, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, clean_tokens,
            sh.w_arena, sh.vec, sh.consts, sh.optab,
        ]
        ttnn.generic_op(io, self.build_descriptor(pix_patch, clean_tokens))
        return clean_tokens
