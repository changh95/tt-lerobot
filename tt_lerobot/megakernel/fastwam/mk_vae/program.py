# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (``FASTWAM_VAE_ENC``) host driver: Row-Aligned TILE_LAYOUT + Associative FPU Shift + 8-Bank bfp8 Mcast."""

from __future__ import annotations

import math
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
from ..weights import FastWAMFoldedWeights, VAEResBlockWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
FV_KERNELS = {r: str(KDIR / f"fv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match fv_defs.hpp
OP_DONE, OP_CONV, OP_RMS, OP_AVGDOWN, OP_MID_ATTN, OP_PATCH = 0, 1, 2, 3, 4, 5
CF_3X3_S1, CF_3X3_S2, CF_1X1 = 0, 1, 2
CF_ADD_RES = 4
BUF_PIX, BUF_B0, BUF_B1, BUF_B2, BUF_B3, BUF_QKV, BUF_MOUT, BUF_VTOK = 0, 1, 2, 3, 4, 5, 6, 7

VC_M16, VC_M24, VC_M28 = 16, 17, 18
VC_N = 20

CB_IN0, CB_W, CB_BIAS, CB_RES, CB_OUT, CB_GAM, CB_SQ, CB_RSTD, CB_ACC = 0, 1, 2, 3, 4, 5, 6, 7, 8
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_ARENA = 9, 10, 11, 12, 13, 14, 15, 16
CB_CONST, CB_OPD, CB_ROWRDY, CB_SYNC = 17, 18, 19, 20

ARENA_BYTES = 14 * 69_632  # 974,848 B
OPD_BYTES = 256
SYNC_BYTES = 64 * 16 + 64 * 64  # 5120
T8, T16, T32 = 1088, 2048, 4096


def make_shared_constants(device):
    """4 constant bf16 tiles shared with Stages 2 & 3: [CST_ONES, CST_IDENT, CST_ZERO, CST_E0]."""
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


def _conv3x3_assoc_cg_items(w_oihw: torch.Tensor, c_blk: int, *, stride2: bool) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3, 3]`` into ``n_cg`` items, each ``[3 * c_in_t * (3 * c_blk), 32, 32]``.

    Within each ``(dy, k)``, the ``3 * c_blk`` output columns are ordered as:
      - ``stride2=False`` (s1p1): ``[dx=0 (tap dx=1), dx=-1 (tap dx=0), dx=+1 (tap dx=2)]``
      - ``stride2=True``  (s2p01): ``[dx=0 (tap dx=0), dx=1 (tap dx=1), dx=2 (tap dx=2)]``
    """
    cout, cin, kh, kw = w_oihw.shape
    assert kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_in_t = cin // TILE
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    dx_order = (0, 1, 2) if stride2 else (1, 0, 2)

    # Pre-tile all 9 taps: wt[dy][dx] has shape [c_in_t, c_out_t, 32, 32]
    wt = [[w_tiles(w_oihw[:, :, dy, dx].t().contiguous()) for dx in range(3)] for dy in range(3)]
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        dy_blocks = []
        for dy in range(3):
            # Stack [c_in_t, 3*c_blk, 32, 32] -> [c_in_t * 3 * c_blk, 32, 32]
            cat_dx = torch.cat([wt[dy][dx][:, c0 : c0 + c_blk] for dx in dx_order], dim=1)
            dy_blocks.append(cat_dx.reshape(c_in_t * 3 * c_blk, TILE, TILE))
        items.append(torch.cat(dy_blocks, dim=0).contiguous())
    return items


def _linear_cg_items(w_kn: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[K, N]`` into ``n_cg`` items, each ``[k_t * c_blk, 32, 32]`` K-major."""
    wt = w_tiles(w_kn)
    n_t = wt.shape[1]
    assert n_t % c_blk == 0
    n_cg = n_t // c_blk
    return [wt[:, cg * c_blk : (cg + 1) * c_blk].reshape(-1, TILE, TILE).contiguous() for cg in range(n_cg)]


class FastWAMVAEWeightsOnDevice:
    """Packed Stage 1 (``FASTWAM_VAE_ENC``) 8-bank chunk-striped bfp8 weights, op table, & TILE_LAYOUT scratch."""

    def __init__(
        self,
        device,
        weights: FastWAMFoldedWeights,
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

        def add_w_8bank(items: List[torch.Tensor]) -> Tuple[int, int]:
            """Split EACH cg item evenly across all 8 DRAM banks for parallel 8-bank read + mcast!

            Item ``cg`` has ``t_item`` tiles -> padded to ``8 * chunk_t`` -> bank ``b`` holds
            ``item[b*chunk_t : (b+1)*chunk_t]`` at offset ``off + cg * chunk_t * T8``.
            """
            nonlocal cur_tiles_per_bank
            off = cur_tiles_per_bank * T8
            t_item = items[0].shape[0]
            chunk_t = (t_item + N_DRAM_BANKS - 1) // N_DRAM_BANKS
            pad_t = N_DRAM_BANKS * chunk_t - t_item
            per_bank: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
            for ten in items:
                if pad_t > 0:
                    ten = torch.cat([ten, torch.zeros(pad_t, TILE, TILE, dtype=ten.dtype)], dim=0)
                ten8 = ten.reshape(N_DRAM_BANKS, chunk_t, TILE, TILE)
                for b in range(N_DRAM_BANKS):
                    per_bank[b].append(ten8[b])
            for b in range(N_DRAM_BANKS):
                bank_chunks[b].append(torch.cat(per_bank[b], dim=0))
            cur_tiles_per_bank += len(items) * chunk_t
            return off, chunk_t

        def add_vec(vec_1d: torch.Tensor) -> int:
            nonlocal cur_vec_tiles
            off = cur_vec_tiles
            tiles = row_bcast_tiles(vec_1d.to(torch.bfloat16))
            vec_chunks.append(tiles)
            cur_vec_tiles += tiles.shape[0]
            return off

        def emit_rms(src: int, dst: int, h: int, w: int, c: int, gamma: torch.Tensor, silu: bool) -> None:
            voff = add_vec(gamma)
            wt = (w + TILE - 1) // TILE
            ops.append((
                OP_RMS, 1 if silu else 0, src, dst, 0,
                h, wt, c // TILE, h, wt, c // TILE, 0,
                0, voff, f32_bits(1.0 / float(c)), f32_bits(1e-12 / float(c)),
            ))

        def emit_conv3x3(
            src: int, dst: int, h_in: int, w_in: int, h_out: int, w_out: int,
            w_oihw: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, stride2: bool = False, res_buf: Optional[int] = None,
        ) -> None:
            cout, cin = w_oihw.shape[0], w_oihw.shape[1]
            woff, chunk_t = add_w_8bank(_conv3x3_assoc_cg_items(w_oihw, c_blk, stride2=stride2))
            voff = add_vec(b)
            flags = (CF_3X3_S2 if stride2 else CF_3X3_S1) | (CF_ADD_RES if res_buf is not None else 0)
            ops.append((
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                h_in, (w_in + TILE - 1) // TILE, cin // TILE,
                h_out, (w_out + TILE - 1) // TILE, cout // TILE, c_blk,
                woff, voff, _pad_mask_id(w_out), chunk_t,
            ))

        def emit_conv1x1(
            src: int, dst: int, h: int, w: int, w_kn: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, res_buf: Optional[int] = None,
        ) -> None:
            cin, cout = w_kn.shape[0], w_kn.shape[1]
            woff, chunk_t = add_w_8bank(_linear_cg_items(w_kn, c_blk))
            voff = add_vec(b)
            flags = CF_1X1 | (CF_ADD_RES if res_buf is not None else 0)
            wt = (w + TILE - 1) // TILE
            ops.append((
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                h, wt, cin // TILE, h, wt, cout // TILE, c_blk,
                woff, voff, _pad_mask_id(w), chunk_t,
            ))

        def emit_resblock(
            rb: VAEResBlockWeights, src: int, dst: int, tmp: int, short_tmp: int,
            h: int, w: int, c_blk_out: int,
        ) -> None:
            cin = rb.conv1_w.shape[1]
            cout = rb.conv1_w.shape[0]
            if rb.short_w is not None:
                emit_conv1x1(src, short_tmp, h, w, rb.short_w.t().contiguous(), rb.short_b, c_blk_out)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3(tmp, dst, h, w, h, w, rb.conv1_w, rb.conv1_b, c_blk_out)
            emit_rms(dst, tmp, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3(tmp, dst, h, w, h, w, rb.conv2_w, rb.conv2_b, c_blk_out, res_buf=res_id)

        # ---- Build exact 45-op Wan2.2 2D VAE Encoder schedule ----
        # 1. conv_in: PIX [112, 7t, 1t] -> B0 [112, 7t, 5t], c_blk=1 -> n_cg=5 (2 rows/cg)
        emit_conv3x3(BUF_PIX, BUF_B0, 112, 224, 112, 224, v.conv_in_w, v.conv_in_b, c_blk=1)

        # 2. 4 DownBlocks: c_blk=1 for C_out=160 (n_cg=5), c_blk=2 for C_out=320 (n_cg=5) & 640 (n_cg=10)
        block_cblk = [1, 2, 2, 2]
        cur_h, cur_w = 112, 224
        cur_buf = BUF_B0
        for bi, db in enumerate(v.down_blocks):
            cb = block_cblk[bi]
            free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
            emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_h, cur_w, cb)
            emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_h, cur_w, cb)
            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                emit_conv3x3(s2, s1, cur_h, cur_w, nh, nw, db.down_w, db.down_b, c_blk=cb, stride2=True)
                ops.append((
                    OP_AVGDOWN, db.factor_t, s1, s3, cur_buf,
                    cur_h, (cur_w + TILE - 1) // TILE, db.in_dim // TILE,
                    nh, (nw + TILE - 1) // TILE, db.out_dim // TILE, 0,
                    0, 0, db.factor_s, 0,
                ))
                cur_h, cur_w = nh, nw
                cur_buf = s3
            else:
                ops.append((
                    OP_AVGDOWN, 1, s2, s3, cur_buf,
                    cur_h, (cur_w + TILE - 1) // TILE, db.in_dim // TILE,
                    cur_h, (cur_w + TILE - 1) // TILE, db.out_dim // TILE, 0,
                    0, 0, 1, 0,
                ))
                cur_buf = s3

        # 3. MidBlock at 14x28 (W_t=1), C=640 (20t)
        free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 14, 28, 2)
        emit_rms(s1, s2, 14, 28, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 14, 28, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=6)  # 60/6 = 10 cgs!
        ops.append((OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 14, 1, 20, 14, 1, 20, 0, 0, 0, 0, 0))
        emit_conv1x1(BUF_MOUT, s2, 14, 28, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=2, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 14, 28, 2)

        # 4. Head + Fused QuantConv/Std/Patchify: s1 -> norm_out+silu -> s2 -> conv_out(640->96) -> s3 -> VTOK
        emit_rms(s1, s2, 14, 28, 640, v.norm_out_g, silu=True)
        emit_conv3x3(s2, s3, 14, 28, 14, 28, v.conv_out_w, v.conv_out_b, c_blk=1)  # 3/1 = 3 cgs!
        woff_patch, chunk_patch = add_w_8bank(_linear_cg_items(v.fused_patch_w, c_blk=4))
        voff_patch = add_vec(v.fused_patch_b)
        ops.append((
            OP_PATCH, 0, s3, BUF_VTOK, 0,
            14, 1, 12, 7, 1, 96, 4,
            woff_patch, voff_patch, 0, chunk_patch,
        ))

        self.n_ops = len(ops)
        assert self.n_ops <= 64, self.n_ops

        # Upload weight arena as 8-bank striped BFP8!
        arena_t = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w_arena = registry.register("fv/w_arena", upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat8_b))
        self.vec = registry.register(
            "fv/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "fv/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = registry.register("fv/vae_consts", make_vae_constants(device))

        # Persistent TILE_LAYOUT scratch buffers (all 3920 tiles = 8.03 MB each!)
        def alloc_tile(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
            )

        self.b0 = alloc_tile("fv/b0", 784 * TILE, 5 * TILE)
        self.b1 = alloc_tile("fv/b1", 784 * TILE, 5 * TILE)
        self.b2 = alloc_tile("fv/b2", 784 * TILE, 5 * TILE)
        self.b3 = alloc_tile("fv/b3", 784 * TILE, 5 * TILE)
        self.bqkv = alloc_tile("fv/bqkv", 14 * TILE, 60 * TILE)
        self.bmout = alloc_tile("fv/bmout", 14 * TILE, 20 * TILE)


class FastWAMVAEEncProgram:
    """Persistent Stage 1 ``ttnn.generic_op`` program (Wan2.2 2D VAE Encoder + Fused Patchify)."""

    def __init__(self, device, shared: FastWAMVAEWeightsOnDevice, preset: C.FastWAMCompiledPreset) -> None:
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

    def build_descriptor(self, pix_patch, video_tokens):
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
            int(video_tokens.buffer_address()),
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
            ttnn.CBFormatDescriptor(buffer_index=CB_BIAS, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_RES, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OUT, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_GAM, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SQ, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_RSTD, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ACC, data_format=ttnn.float32, page_size=T32),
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
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]
        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = [
                    x, y, y * self.ncol + x, hubx, huby,
                    min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                    *nocy,
                ]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [("FW_NCOL", str(self.ncol)), ("FV_CONV_FID", "2")]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=FV_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=FV_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=FV_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, pix_patch, video_tokens):
        import ttnn

        sh = self.shared
        io = [
            pix_patch, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, video_tokens,
            sh.w_arena, sh.vec, sh.consts, sh.optab,
        ]
        ttnn.generic_op(io, self.build_descriptor(pix_patch, video_tokens))
        return video_tokens
