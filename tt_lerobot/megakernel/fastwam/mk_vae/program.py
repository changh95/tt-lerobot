# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (``FASTWAM_VAE_ENC``) host driver: 2D-collapsed Wan2.2 VAE Encoder + Fused Patchify."""

from __future__ import annotations

import struct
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
from ..weights import FastWAMFoldedWeights, VAEResBlockWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
FV_KERNELS = {r: str(KDIR / f"fv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match fv_defs.hpp
OP_DONE, OP_CONV, OP_RMS, OP_AVGDOWN, OP_MID_ATTN, OP_PATCH = 0, 1, 2, 3, 4, 5
CF_3X3_S1, CF_3X3_S2, CF_1X1 = 0, 1, 2
CF_ADD_RES, CF_OUT_TILE, CF_IN_TILE = 4, 8, 16
BUF_PIX, BUF_B0, BUF_B1, BUF_B2, BUF_B3, BUF_QKV, BUF_MOUT, BUF_VTOK = 0, 1, 2, 3, 4, 5, 6, 7

CB_IN0, CB_W, CB_BIAS, CB_RES, CB_OUT, CB_GAM, CB_SQ, CB_RSTD = 0, 1, 2, 3, 4, 5, 6, 7
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_MSK = 8, 9, 10, 11, 12, 13, 14, 15
CB_CONST, CB_OPD, CB_SCR, CB_SYNC = 16, 17, 18, 19
W_CAP = 360
OPD_BYTES = 256
SCR_BYTES = 131_072
SYNC_BYTES = 64 * 16 + 64 * 64  # 5120
T16, T32 = 2048, 4096


def make_shared_constants(device):
    """4 constant bf16 tiles: [CST_ONES, CST_IDENT, CST_ZERO, CST_E0 (col0=1)]."""
    import ttnn

    ones = torch.ones(TILE, TILE)
    ident = torch.eye(TILE)
    zero = torch.zeros(TILE, TILE)
    e0 = torch.zeros(TILE, TILE)
    e0[:, 0] = 1.0
    t = torch.stack([ones, ident, zero, e0], dim=0).reshape(4 * TILE, TILE).to(torch.bfloat16).contiguous()
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _conv3x3_cg_items(w_oihw: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[Cout, Cin, 3, 3]`` into ``n_cg`` items, each ``[9 * c_in_t * c_blk, 32, 32]``."""
    cout, cin, kh, kw = w_oihw.shape
    assert kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    # Pre-tile all 9 taps: taps[tap] has shape [c_in_t, c_out_t, 32, 32]
    taps = []
    for dy in range(3):
        for dx in range(3):
            wt = w_oihw[:, :, dy, dx].t().contiguous()  # [Cin, Cout]
            taps.append(w_tiles(wt))
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        parts = [taps[t][:, c0 : c0 + c_blk].reshape(-1, TILE, TILE) for t in range(9)]
        items.append(torch.cat(parts, dim=0))
    return items


def _linear_cg_items(w_kn: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    """Pack ``[K, N]`` into ``n_cg`` items, each ``[k_t * c_blk, 32, 32]``."""
    wt = w_tiles(w_kn)  # [k_t, n_t, 32, 32]
    n_t = wt.shape[1]
    assert n_t % c_blk == 0
    n_cg = n_t // c_blk
    return [wt[:, cg * c_blk : (cg + 1) * c_blk].reshape(-1, TILE, TILE).contiguous() for cg in range(n_cg)]


class FastWAMVAEWeightsOnDevice:
    """Packed Stage 1 (``FASTWAM_VAE_ENC``) 8-bank bf16 weights, op table, & DRAM scratch."""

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

        regions: List[List[torch.Tensor]] = []
        reg_byte_offs: List[int] = []
        cur_tiles_per_bank = 0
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

        def add_vec(vec_1d: torch.Tensor) -> int:
            nonlocal cur_vec_tiles
            off = cur_vec_tiles
            tiles = row_bcast_tiles(vec_1d.to(torch.bfloat16))
            vec_chunks.append(tiles)
            cur_vec_tiles += tiles.shape[0]
            return off

        def emit_rms(src: int, dst: int, h: int, w: int, c: int, gamma: torch.Tensor, silu: bool) -> None:
            voff = add_vec(gamma)
            ops.append((
                OP_RMS, 1 if silu else 0, src, dst, 0,
                h, w, c // TILE, h, w, c // TILE, 0,
                0, voff, f32_bits(1.0 / float(c)), f32_bits(1e-12 / float(c)),
            ))

        def emit_conv3x3(
            src: int, dst: int, h_in: int, w_in: int, h_out: int, w_out: int,
            w_oihw: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, stride2: bool = False, res_buf: Optional[int] = None,
        ) -> None:
            cout, cin = w_oihw.shape[0], w_oihw.shape[1]
            woff = add_w(_conv3x3_cg_items(w_oihw, c_blk))
            voff = add_vec(b)
            flags = (CF_3X3_S2 if stride2 else CF_3X3_S1) | (CF_ADD_RES if res_buf is not None else 0)
            ops.append((
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                h_in, w_in, cin // TILE, h_out, w_out, cout // TILE, c_blk,
                woff, voff, 0, 0,
            ))

        def emit_conv1x1(
            src: int, dst: int, h: int, w: int, w_kn: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, in_tile: bool = False, out_tile: bool = False, res_buf: Optional[int] = None,
        ) -> None:
            cin, cout = w_kn.shape[0], w_kn.shape[1]
            woff = add_w(_linear_cg_items(w_kn, c_blk))
            voff = add_vec(b)
            flags = CF_1X1 | (CF_IN_TILE if in_tile else 0) | (CF_OUT_TILE if out_tile else 0) | (CF_ADD_RES if res_buf is not None else 0)
            ops.append((
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                h, w, cin // TILE, h, w, cout // TILE, c_blk,
                woff, voff, 0, 0,
            ))

        def emit_resblock(
            rb: VAEResBlockWeights, src: int, dst: int, tmp: int, short_tmp: int,
            h: int, w: int, c_blk_in: int, c_blk_out: int,
        ) -> None:
            cin = rb.conv1_w.shape[1]
            cout = rb.conv1_w.shape[0]
            if rb.short_w is not None:
                # 1x1 shortcut: [Cout, Cin] -> [Cin, Cout]
                emit_conv1x1(src, short_tmp, h, w, rb.short_w.t().contiguous(), rb.short_b, c_blk_in)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3(tmp, dst, h, w, h, w, rb.conv1_w, rb.conv1_b, c_blk_in)
            emit_rms(dst, tmp, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3(tmp, dst, h, w, h, w, rb.conv2_w, rb.conv2_b, c_blk_out, res_buf=res_id)

        # ---- Build exact 45-op Wan2.2 2D VAE Encoder schedule ----
        # 1. conv_in: PIX [112, 224, 32] -> B0 [112, 224, 160]
        emit_conv3x3(BUF_PIX, BUF_B0, 112, 224, 112, 224, v.conv_in_w, v.conv_in_b, c_blk=5)

        # 2. 4 DownBlocks (rotate active buffer cleanly so OP_AVGDOWN NEVER reads & writes the same buffer!)
        res_cblks = [
            (5, 5, 5),   # Block 0: 160->160, 160->160, down 160->160
            (5, 2, 2),   # Block 1: 160->320 (cblk=5), 320->320 (cblk=2), down 320->320 (cblk=2)
            (2, 2, 2),   # Block 2: 320->640 (cblk=2), 640->640 (cblk=2), down 640->640 (cblk=2)
            (2, 2, 2),   # Block 3: 640->640 (cblk=2)
        ]
        cur_h, cur_w = 112, 224
        cur_buf = BUF_B0
        for bi, db in enumerate(v.down_blocks):
            cb0, cb1, cbd = res_cblks[bi]
            # Pick 3 distinct scratch buffers different from cur_buf (x_copy)
            free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
            # Res0: src=cur_buf (preserved as x_copy!), dst=s1, tmp=s2, short_tmp=s3
            emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_h, cur_w, cb0 if db.in_dim != db.out_dim else cb1, cb1)
            # Res1: src=s1, dst=s2, tmp=s3, short_tmp=s3 (in==out so no shortcut)
            emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_h, cur_w, cb1, cb1)
            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                emit_conv3x3(s2, s1, cur_h, cur_w, nh, nw, db.down_w, db.down_b, c_blk=cbd, stride2=True)
                # AvgDown3D(x_copy=cur_buf) + main=s1 -> s3 (100% disjoint from cur_buf & s1!)
                ops.append((
                    OP_AVGDOWN, db.factor_t, s1, s3, cur_buf,
                    cur_h, cur_w, db.in_dim // TILE, nh, nw, db.out_dim // TILE, 0,
                    0, 0, db.factor_s, 0,
                ))
                cur_h, cur_w = nh, nw
                cur_buf = s3
            else:
                # Block 3: factor_t=1, factor_s=1 -> s3 = s2 + cur_buf (disjoint!)
                ops.append((
                    OP_AVGDOWN, 1, s2, s3, cur_buf,
                    cur_h, cur_w, db.in_dim // TILE, cur_h, cur_w, db.out_dim // TILE, 0,
                    0, 0, 1, 0,
                ))
                cur_buf = s3

        # 3. MidBlock at 14x28, C=640: cur_buf -> mid_res0 -> s1 -> mid_attn(+s1) -> s2 -> mid_res1 -> s1
        free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 14, 28, 2, 2)
        emit_rms(s1, s2, 14, 28, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 14, 28, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=3, out_tile=True)
        ops.append((OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 14, 28, 20, 14, 28, 20, 0, 0, 0, 0, 0))
        emit_conv1x1(BUF_MOUT, s2, 14, 28, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=2, in_tile=True, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 14, 28, 2, 2)

        # 4. Head + Fused QuantConv/Std/Patchify: s1 -> norm_out+silu -> s2 -> conv_out(640->96) -> s3 -> VTOK [128, 3072]
        emit_rms(s1, s2, 14, 28, 640, v.norm_out_g, silu=True)
        emit_conv3x3(s2, s3, 14, 28, 14, 28, v.conv_out_w, v.conv_out_b, c_blk=1)
        woff_patch = add_w(_linear_cg_items(v.fused_patch_w, c_blk=4))
        voff_patch = add_vec(v.fused_patch_b)
        ops.append((
            OP_PATCH, CF_OUT_TILE, s3, BUF_VTOK, 0,
            14, 28, 12, 7, 14, 96, 4,
            woff_patch, voff_patch, 0, 0,
        ))

        self.n_ops = len(ops)
        assert self.n_ops <= 64, self.n_ops

        # Upload weight arena (bf16 8-bank striped), VEC tiles, MidAttn mask, OpTable, constants, and scratch
        arena_t = pack_direct_regions(regions, dtype=torch.bfloat16)
        self.w_arena = registry.register("fv/w_arena", upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat16))
        self.vec = registry.register(
            "fv/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        # MidAttn col-392..415 mask tile (tile 12 covers cols 384..415 -> valid 0..7, masked 8..31)
        msk = torch.zeros(TILE, TILE, dtype=torch.float32)
        msk[:, 8:] = C.MASK_NEG
        self.mid_msk = registry.register(
            "fv/mid_msk",
            ttnn.from_torch(msk.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()  # [n_ops, 16] uint32 = 64B/page
        self.optab = registry.register(
            "fv/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = consts if consts is not None else registry.register("fv/consts", make_shared_constants(device))

        # DRAM scratch buffers (all fixed-address persistent!)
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

        # Max ROW_MAJOR scratch size: 25088 pixels * 160 bf16 = 4,014,080 elements (8.03 MB each; page_size is set dynamically per op!)
        self.b0 = alloc_rm("fv/b0", 25088, 160)
        self.b1 = alloc_rm("fv/b1", 25088, 160)
        self.b2 = alloc_rm("fv/b2", 25088, 160)
        self.b3 = alloc_rm("fv/b3", 25088, 160)
        self.bqkv = alloc_tile("fv/bqkv", 13 * TILE, 60 * TILE)
        self.bmout = alloc_tile("fv/bmout", 13 * TILE, 20 * TILE)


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

        # CB_W (720 KB) is aliased by CB_Q..CB_MSK (dummy 1-page descriptors; re-pointed at runtime into CB_W!)
        # Wait: instead of allocating separate L1 for CB_Q..CB_MSK, give them a single multi-format alias on CB_W?
        # Even cleaner: give CB_W + CB_Q..CB_MSK ONE shared CBDescriptor of size W_CAP * T16!
        # Note: CB_MF needs UnpackToDestFp32; CB_PF is FPU operand (Default)!
        modes[CB_MF] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cb_w_alias = ttnn.CBDescriptor(
            total_size=W_CAP * T16,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_W, data_format=ttnn.bfloat16, page_size=T16),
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
        defines = [("FW_NCOL", str(self.ncol))]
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
            sh.w_arena, sh.vec, sh.mid_msk, sh.consts, sh.optab,
        ]
        ttnn.generic_op(io, self.build_descriptor(pix_patch, video_tokens))
        return video_tokens
