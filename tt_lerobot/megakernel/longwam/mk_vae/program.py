# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (``LW_VAE_ENC``) host driver: Exact 3D Causal T=13 Wan2.2 VAE Encoder + Fused Patchify."""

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
from ..weights import LongWAMFoldedWeights, VAE3DResBlockWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LV_KERNELS = {r: str(KDIR / f"lv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match lv_defs.hpp
OP_DONE, OP_CONV, OP_RMS, OP_AVGDOWN, OP_MID_ATTN, OP_PATCH4 = 0, 1, 2, 3, 4, 5
CF_3X3X3, CF_3X3_TSLICE, CF_3X3_S2, CF_1X1, CF_TIME_S2 = 0, 1, 2, 3, 4
CF_ADD_RES, CF_NO_BIAS, CF_OUT_TILE, CF_IN_TILE, CF_W8 = 8, 16, 32, 64, 128
BUF_PIX, BUF_B0, BUF_B1, BUF_B2, BUF_B3, BUF_B4, BUF_QKV, BUF_MOUT, BUF_VTOK = 0, 1, 2, 3, 4, 5, 6, 7, 8

CB_IN0, CB_W, CB_BIAS, CB_RES, CB_OUT, CB_GAM, CB_SQ, CB_RSTD = 0, 1, 2, 3, 4, 5, 6, 7
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_MSK = 8, 9, 10, 11, 12, 13, 14, 15
CB_CONST, CB_OPD, CB_SCR, CB_SYNC, CB_W8 = 16, 17, 18, 19, 20
W_CAP_BYTES = 835_584  # 816 KB = 768*1088 = 408*2048 = 204*4096
W_CAP = 408
W_CAP8 = 768
OPD_BYTES = 256
SCR_BYTES = 131_072
SYNC_BYTES = 20_480
T8, T16, T32 = 1088, 2048, 4096


def make_shared_constants(device):
    """4 constant bf16 tiles: [CST_ONES, CST_IDENT, CST_ZERO, CST_E0 (col0=1)]."""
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


def _conv3x3x3_cg_items(w_oithw: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3, 3, 3]`` into ``n_cg`` items, each ``[27 * c_in_t * c_blk, 32, 32]``."""
    cout, cin, kt, kh, kw = w_oithw.shape
    assert kt == 3 and kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    taps = []
    for dt in range(3):
        for dy in range(3):
            for dx in range(3):
                taps.append(w_tiles(w_oithw[:, :, dt, dy, dx].t().contiguous()))
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        parts = [taps[t][:, c0 : c0 + c_blk].reshape(-1, TILE, TILE) for t in range(27)]
        items.append(torch.cat(parts, dim=0))
    return items


def _conv3x3_cg_items(w_oihw: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3, 3]`` into ``n_cg`` items, each ``[9 * c_in_t * c_blk, 32, 32]``."""
    cout, cin, kh, kw = w_oihw.shape
    assert kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    taps = []
    for dy in range(3):
        for dx in range(3):
            taps.append(w_tiles(w_oihw[:, :, dy, dx].t().contiguous()))
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        parts = [taps[t][:, c0 : c0 + c_blk].reshape(-1, TILE, TILE) for t in range(9)]
        items.append(torch.cat(parts, dim=0))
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
        parts = [taps[t][:, c0 : c0 + c_blk].reshape(-1, TILE, TILE) for t in range(3)]
        items.append(torch.cat(parts, dim=0))
    return items


def _linear_cg_items(w_kn: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[K, N]`` into ``n_cg`` items, each ``[k_t * c_blk, 32, 32]``."""
    wt = w_tiles(w_kn)
    n_t = wt.shape[1]
    assert n_t % c_blk == 0
    n_cg = n_t // c_blk
    return [wt[:, cg * c_blk : (cg + 1) * c_blk].reshape(-1, TILE, TILE).contiguous() for cg in range(n_cg)]


class LongWAMVAEWeightsOnDevice:
    """Packed Stage 1 (``LW_VAE_ENC``) 8-bank bf16 weights, op table, & DRAM scratch."""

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

        regions: List[List[torch.Tensor]] = []
        cur_tiles_per_bank = 0
        regions8: List[List[torch.Tensor]] = []
        cur_tiles_per_bank8 = 0
        vec_chunks: List[torch.Tensor] = []
        cur_vec_tiles = 0
        ops: List[Tuple[int, ...]] = []

        def add_w(items: List[torch.Tensor]) -> int:
            nonlocal cur_tiles_per_bank
            off = cur_tiles_per_bank * T16
            regions.append(items)
            n_items = len(items)
            t_item = items[0].shape[0]
            slots = (n_items + N_DRAM_BANKS - 1) // N_DRAM_BANKS
            cur_tiles_per_bank += slots * t_item
            return off

        def add_w8(items: List[torch.Tensor]) -> int:
            nonlocal cur_tiles_per_bank8
            off = cur_tiles_per_bank8 * T8
            regions8.append(items)
            n_items = len(items)
            t_item = items[0].shape[0]
            slots = (n_items + N_DRAM_BANKS - 1) // N_DRAM_BANKS
            cur_tiles_per_bank8 += slots * t_item
            return off

        def add_vec(vec_1d: torch.Tensor) -> int:
            nonlocal cur_vec_tiles
            off = cur_vec_tiles
            tiles = row_bcast_tiles(vec_1d.to(torch.bfloat16))
            vec_chunks.append(tiles)
            cur_vec_tiles += tiles.shape[0]
            return off

        def emit_op(
            kind: int, flags: int = 0, src: int = 0, dst: int = 0, res: int = 0,
            t_in: int = 0, h_in: int = 0, w_in: int = 0, c_in_t: int = 0,
            t_out: int = 0, h_out: int = 0, w_out: int = 0, c_out_t: int = 0,
            c_blk: int = 0, w_off: int = 0, vec_off: int = 0, inv_c: int = 0, eps: int = 0,
            t_shift: int = 0, aux0: int = 0,
        ) -> None:
            ops.append((
                kind, flags, src, dst, res,
                t_in, h_in, w_in, c_in_t,
                t_out, h_out, w_out, c_out_t,
                c_blk, w_off, vec_off, inv_c, eps,
                t_shift & 0xFFFFFFFF, aux0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ))

        def emit_rms(src: int, dst: int, t: int, h: int, w: int, c: int, gamma: torch.Tensor, silu: bool) -> None:
            voff = add_vec(gamma)
            emit_op(
                OP_RMS, 1 if silu else 0, src, dst, 0,
                t, h, w, c // TILE, t, h, w, c // TILE,
                0, 0, voff, f32_bits(1.0 / float(c)), f32_bits(1e-12 / float(c)),
            )

        def emit_conv3x3x3(
            src: int, dst: int, acc_tmp: int, t: int, h: int, w: int,
            w_oithw: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, res_buf: Optional[int] = None, use_bfp8: bool = False,
        ) -> None:
            cout, cin = w_oithw.shape[0], w_oithw.shape[1]
            c_in_t, c_out_t = cin // TILE, cout // TILE
            cap = W_CAP8 if use_bfp8 else W_CAP
            wfn = add_w8 if use_bfp8 else add_w
            wflg = CF_W8 if use_bfp8 else 0
            if 27 * c_in_t * c_blk <= cap:
                woff = wfn(_conv3x3x3_cg_items(w_oithw, c_blk))
                voff = add_vec(b)
                flags = CF_3X3X3 | wflg | (CF_ADD_RES if res_buf is not None else 0)
                emit_op(
                    OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                    t, h, w, c_in_t, t, h, w, c_out_t,
                    c_blk, woff, voff,
                )
            else:
                assert 9 * c_in_t * c_blk <= cap, (c_in_t, c_blk, cap)
                assert acc_tmp not in (src, dst) and (res_buf is None or acc_tmp != res_buf)
                assert dst != src
                w0 = wfn(_conv3x3_cg_items(w_oithw[:, :, 0, :, :], c_blk))
                w1 = wfn(_conv3x3_cg_items(w_oithw[:, :, 1, :, :], c_blk))
                w2 = wfn(_conv3x3_cg_items(w_oithw[:, :, 2, :, :], c_blk))
                voff = add_vec(b)
                f0 = CF_3X3_TSLICE | wflg | CF_NO_BIAS | (CF_ADD_RES if res_buf is not None else 0)
                emit_op(
                    OP_CONV, f0, src, dst, 0 if res_buf is None else res_buf,
                    t, h, w, c_in_t, t, h, w, c_out_t, c_blk, w0, 0, t_shift=-2,
                )
                emit_op(
                    OP_CONV, CF_3X3_TSLICE | wflg | CF_NO_BIAS | CF_ADD_RES, src, acc_tmp, dst,
                    t, h, w, c_in_t, t, h, w, c_out_t, c_blk, w1, 0, t_shift=-1,
                )
                emit_op(
                    OP_CONV, CF_3X3_TSLICE | wflg | CF_ADD_RES, src, dst, acc_tmp,
                    t, h, w, c_in_t, t, h, w, c_out_t, c_blk, w2, voff, t_shift=0,
                )

        def emit_spatial_s2(
            src: int, dst: int, t: int, h_in: int, w_in: int,
            w_oihw: torch.Tensor, b: torch.Tensor, c_blk: int, *, use_bfp8: bool = False,
        ) -> None:
            cout, cin = w_oihw.shape[0], w_oihw.shape[1]
            wfn = add_w8 if use_bfp8 else add_w
            wflg = CF_W8 if use_bfp8 else 0
            woff = wfn(_conv3x3_cg_items(w_oihw, c_blk))
            voff = add_vec(b)
            emit_op(
                OP_CONV, CF_3X3_S2 | wflg, src, dst, 0,
                t, h_in, w_in, cin // TILE, t, h_in // 2, w_in // 2, cout // TILE,
                c_blk, woff, voff,
            )

        def emit_time_s2(src: int, dst: int, t_in: int, h: int, w: int, w_oit: torch.Tensor, b: torch.Tensor, c_blk: int) -> None:
            cout, cin = w_oit.shape[0], w_oit.shape[1]
            t_out = (t_in + 1) // 2
            woff = add_w(_time3_cg_items(w_oit, c_blk))
            voff = add_vec(b)
            emit_op(
                OP_CONV, CF_TIME_S2, src, dst, 0,
                t_in, h, w, cin // TILE, t_out, h, w, cout // TILE,
                c_blk, woff, voff,
            )

        def emit_conv1x1(
            src: int, dst: int, t: int, h: int, w: int, w_kn: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, in_tile: bool = False, out_tile: bool = False, res_buf: Optional[int] = None,
        ) -> None:
            cin, cout = w_kn.shape[0], w_kn.shape[1]
            woff = add_w(_linear_cg_items(w_kn, c_blk))
            voff = add_vec(b)
            flags = (
                CF_1X1
                | (CF_IN_TILE if in_tile else 0)
                | (CF_OUT_TILE if out_tile else 0)
                | (CF_ADD_RES if res_buf is not None else 0)
            )
            emit_op(
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                t, h, w, cin // TILE, t, h, w, cout // TILE,
                c_blk, woff, voff,
            )

        def emit_resblock(
            rb: VAE3DResBlockWeights, src: int, dst: int, tmp: int, short_tmp: int,
            t: int, h: int, w: int, c_blk_1: int, c_blk_2: int, *, use_bfp8: bool = True,
        ) -> None:
            cin = rb.conv1_w.shape[1]
            cout = rb.conv1_w.shape[0]
            if rb.short_w is not None:
                emit_conv1x1(src, short_tmp, t, h, w, rb.short_w.t().contiguous(), rb.short_b, c_blk_1)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, t, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3x3(tmp, dst, BUF_B4, t, h, w, rb.conv1_w, rb.conv1_b, c_blk_1, use_bfp8=use_bfp8)
            emit_rms(dst, tmp, t, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3x3(tmp, dst, BUF_B4, t, h, w, rb.conv2_w, rb.conv2_b, c_blk_2, res_buf=res_id, use_bfp8=use_bfp8)

        # ---- Build exact 3D Causal T=13 Wan2.2 VAE Encoder schedule ----
        # 1. conv_in: PIX [13, 112, 224, 32] -> B0 [13, 112, 224, 160] (bf16, 27*1*5=135t)
        emit_conv3x3x3(BUF_PIX, BUF_B0, BUF_B4, 13, 112, 224, v.conv_in_w, v.conv_in_b, c_blk=5, use_bfp8=False)

        # 2. 4 DownBlocks (bfp8 weights maximize c_blk -> huge reduction in pixel packs & DRAM passes!):
        #    Block 0 (160->160): 27*5*5=675<=768 (1 op, n_cg=1!), s2 9*5*5=225 (n_cg=1!)
        #    Block 1 (160->320->320): res0.c1 27*5*5=675 (1 op, n_cg=2!), 320->320 9*10*5=450 (n_cg=2!), s2 9*10*5=450 (n_cg=2!)
        #    Block 2 (320->640->640): res0.c1 9*10*5=450 (n_cg=4!), 640->640 9*20*4=720 (n_cg=5!), s2 9*20*4=720 (n_cg=5!)
        #    Block 3 (640->640): 9*20*4=720 (n_cg=5!)
        blk_cblks = [
            (5, 5, 5, 0),   # Block 0
            (5, 5, 5, 5),   # Block 1
            (5, 4, 4, 5),   # Block 2
            (4, 4, 4, 0),   # Block 3
        ]
        cur_t, cur_h, cur_w = 13, 112, 224
        cur_buf = BUF_B0

        for bi, db in enumerate(v.down_blocks):
            cb_in, cb_out, cb_sd, cb_td = blk_cblks[bi]
            free = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free[0], free[1], free[2]
            emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t, cur_h, cur_w, cb_in, cb_out, use_bfp8=True)
            emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t, cur_h, cur_w, cb_out, cb_out, use_bfp8=True)
            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                emit_spatial_s2(s2, s1, cur_t, cur_h, cur_w, db.down_w, db.down_b, c_blk=cb_sd, use_bfp8=True)
                if db.time_w is not None:
                    nt = (cur_t + 1) // 2
                    emit_time_s2(s1, s2, cur_t, nh, nw, db.time_w, db.time_b, c_blk=cb_td)
                    main_buf = s2
                else:
                    nt = cur_t
                    main_buf = s1
                emit_op(
                    OP_AVGDOWN, 0, main_buf, s3, cur_buf,
                    cur_t, cur_h, cur_w, db.in_dim // TILE,
                    nt, nh, nw, db.out_dim // TILE,
                    inv_c=db.factor_s, aux0=db.factor_t,
                )
                cur_t, cur_h, cur_w = nt, nh, nw
                cur_buf = s3
            else:
                emit_op(
                    OP_AVGDOWN, 0, s2, s3, cur_buf,
                    cur_t, cur_h, cur_w, db.in_dim // TILE,
                    cur_t, cur_h, cur_w, db.out_dim // TILE,
                    inv_c=1, aux0=1,
                )
                cur_buf = s3

        # 3. MidBlock at [4, 14, 28, 640]
        free = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free[0], free[1], free[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 4, 14, 28, 4, 4, use_bfp8=True)
        emit_rms(s1, s2, 4, 14, 28, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 4, 14, 28, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=3, out_tile=True)
        emit_op(OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 4, 14, 28, 20, 4, 14, 28, 20)
        emit_conv1x1(BUF_MOUT, s2, 4, 14, 28, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=4, in_tile=True, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 4, 14, 28, 4, 4, use_bfp8=True)

        # 4. Head + Fused QuantConv/Std/Patchify -> VTOK [13*32, 3072] (bf16 for full output accuracy!)
        emit_rms(s1, s2, 4, 14, 28, 640, v.norm_out_g, silu=True)
        emit_conv3x3x3(s2, s3, BUF_B4, 4, 14, 28, v.conv_out_w, v.conv_out_b, c_blk=3, use_bfp8=True)
        woff_patch = add_w(_linear_cg_items(v.fused_patch_w, c_blk=4))
        voff_patch = add_vec(v.fused_patch_b)
        emit_op(
            OP_PATCH4, CF_OUT_TILE, s3, BUF_VTOK, 0,
            4, 14, 28, 12, 4, 7, 14, 96,
            4, woff_patch, voff_patch,
        )

        self.n_ops = len(ops)
        assert self.n_ops <= 144, f"Too many VAE ops: {self.n_ops}"

        arena_t = pack_direct_regions(regions, dtype=torch.bfloat16)
        self.w_arena = registry.register("lv/w_arena", upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat16))
        arena8_t = pack_direct_regions(regions8, dtype=torch.bfloat16)
        self.w_arena8 = registry.register("lv/w_arena8", upload_bank_striped_arena(device, arena8_t, dtype=ttnn.bfloat8_b))
        self.vec = registry.register(
            "lv/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        msk = torch.zeros(TILE, TILE, dtype=torch.float32)
        msk[:, 8:] = C.MASK_NEG
        self.mid_msk = registry.register(
            "lv/mid_msk",
            ttnn.from_torch(
                msk.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "lv/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = consts if consts is not None else registry.register("lv/consts", make_shared_constants(device))

        def alloc_rm(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, dram),
            )

        def alloc_tile(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
            )

        # Max ROW_MAJOR scratch: 13 * 112 * 224 = 326,144 pixels x 160 bf16 (~104 MB each; holds all smaller resolutions too!)
        self.b0 = alloc_rm("lv/b0", 13 * 25088, 160)
        self.b1 = alloc_rm("lv/b1", 13 * 25088, 160)
        self.b2 = alloc_rm("lv/b2", 13 * 25088, 160)
        self.b3 = alloc_rm("lv/b3", 13 * 25088, 160)
        self.b4 = alloc_rm("lv/b4", 13 * 25088, 160)
        self.bqkv = alloc_tile("lv/bqkv", 4 * 13 * TILE, 60 * TILE)
        self.bmout = alloc_tile("lv/bmout", 4 * 13 * TILE, 20 * TILE)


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
            int(sh.b4.buffer_address()),
            int(sh.bqkv.buffer_address()),
            int(sh.bmout.buffer_address()),
            int(clean_tokens.buffer_address()),
            int(sh.w_arena.buffer_address()),
            int(sh.w_arena8.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.mid_msk.buffer_address()),
            int(sh.consts.buffer_address()),
            int(sh.optab.buffer_address()),
        ]
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64

        def _cb(cid: int, dt, ps: int, cnt: int, u32: bool = False):
            if u32:
                modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32
            return ttnn.CBDescriptor(
                total_size=ps * cnt, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            )

        modes[CB_MF] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cb_w_alias = ttnn.CBDescriptor(
            total_size=W_CAP_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_W, data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=ttnn.bfloat8_b, page_size=T8),
                ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
                ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
                ttnn.CBFormatDescriptor(buffer_index=CB_MSK, data_format=ttnn.bfloat16, page_size=T16),
            ],
        )

        cbs = [
            _cb(CB_IN0, ttnn.bfloat16, T16, 40),
            cb_w_alias,
            _cb(CB_BIAS, ttnn.bfloat16, T16, 5),
            _cb(CB_RES, ttnn.bfloat16, T16, 5),
            _cb(CB_OUT, ttnn.bfloat16, T16, 20),
            _cb(CB_GAM, ttnn.bfloat16, T16, 20),
            _cb(CB_SQ, ttnn.float32, T32, 1),
            _cb(CB_RSTD, ttnn.float32, T32, 1, True),
            _cb(CB_CONST, ttnn.bfloat16, T16, 4),
            _cb(CB_OPD, ttnn.uint32, OPD_BYTES, 4),
            _cb(CB_SCR, ttnn.bfloat16, SCR_BYTES, 1),
            _cb(CB_SYNC, ttnn.uint32, SYNC_BYTES, 1),
        ]

        ct = [sh.n_ops] + list(ttnn.TensorAccessorArgs(sh.b0).get_compile_time_args())
        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = [x, y, y * self.ncol + x, hubx, huby, min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1)]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [("LW_NCOL", str(self.ncol))]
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
            pix_patch, sh.b0, sh.b1, sh.b2, sh.b3, sh.b4, sh.bqkv, sh.bmout, clean_tokens,
            sh.w_arena, sh.w_arena8, sh.vec, sh.mid_msk, sh.consts, sh.optab,
        ]
        ttnn.generic_op(io, self.build_descriptor(pix_patch, clean_tokens))
        return clean_tokens
