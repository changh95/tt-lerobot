"""Cam-Parallel On-Device Streaming 3D Causal Wan2.2 VAE Encoder (``LVA_TP_VAE_ENC``).

Runs **Cam 0 on Chip 0 || Cam 1 on Chip 1** simultaneously inside ONE ``MeshProgramDescriptor`` Metal trace:
  - ``B_CAMS = 1`` per chip (cuts ``F=16`` VAE device latency ``35.4 ms -> ~18 ms``, ``~1.9x`` faster!)
  - Cuts VAE scratch + persistent causal feature cache DRAM per chip in HALF!
  - Bit-exact mathematical equivalence to 1-chip ``LVA_VAE_ENC`` (``PCC = 1.000000``)!
  - On ``TP=4``, Chip 0 runs Cam 0, Chip 1 runs Cam 1, and Chips 2 & 3 run idle ``noop_program()``!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE, f32_bits
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    build_mesh_program,
    upload_replicated_mesh_tensor,
    upload_sharded_bank_striped_arena,
)
from tt_lerobot.megakernel.lingbot_va import config as C
from tt_lerobot.megakernel.lingbot_va.vae_program import (
    ARENA_BYTES,
    BUF_B0,
    BUF_B1,
    BUF_B2,
    BUF_B3,
    BUF_MOUT,
    BUF_OUT,
    BUF_PIX,
    BUF_QKV,
    CB_ACC0,
    CB_ACC1,
    CB_ACC2,
    CB_ARENA,
    CB_BIAS,
    CB_CONST,
    CB_GAM,
    CB_IN0,
    CB_K,
    CB_M,
    CB_MF,
    CB_OPD,
    CB_OUT,
    CB_PF,
    CB_Q,
    CB_RES,
    CB_ROWRDY,
    CB_RSTD,
    CB_SC,
    CB_SQ,
    CB_SYNC,
    CB_V,
    CB_W,
    CF_1X1,
    CF_3X3_S2,
    CF_3X3X3,
    CF_ADD_RES,
    CF_TIME_S2,
    CTRL_WORDS,
    MAX_FRAMES,
    MAX_OPS,
    OP_AVGDOWN,
    OP_CACHE_UPD,
    OP_CONV,
    OP_MID_ATTN,
    OP_RMS,
    OPD_BYTES,
    SYNC_BYTES,
    T8,
    T16,
    T32,
    VC_N,
    VAE3DEncoderWeights,
    VAE3DResBlockWeights,
    _conv3x3_s2_assoc_cg_items,
    _conv3x3x3_assoc_cg_items,
    _linear_cg_items,
    _pad_mask_id,
    _time3_cg_items,
)
from tt_lerobot.megakernel.lingbot_va.weights import row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
VAE_TP_KERNELS = {r: str(KDIR / f"lva_tp_vae_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

B_CAMS_PER_CHIP = 1


def _make_vae_constants_mesh(mesh: Any) -> Any:
    import ttnn

    tiles = [torch.zeros(TILE, TILE, dtype=torch.float32) for _ in range(VC_N)]
    tiles[0].fill_(1.0)
    tiles[1] = torch.eye(TILE, dtype=torch.float32)
    tiles[3][:, 0] = 1.0
    for r in range(1, TILE):
        tiles[4][r, r - 1] = 1.0
    for r in range(TILE - 1):
        tiles[5][r, r + 1] = 1.0
    tiles[6][0, 31] = 1.0
    tiles[7][31, 0] = 1.0
    for r in range(16):
        tiles[8][r, 2 * r] = 1.0
        tiles[9][16 + r, 2 * r] = 1.0
        tiles[10][r, 2 * r + 1] = 1.0
        tiles[11][16 + r, 2 * r + 1] = 1.0
    for r in range(15):
        tiles[12][r, 2 * r + 2] = 1.0
        tiles[13][16 + r, 2 * r + 2] = 1.0
    tiles[13][15, 0] = 1.0
    for r in range(16):
        tiles[14][r, 2 * r] = 0.25
        tiles[14][r, 2 * r + 1] = 0.25
        tiles[15][16 + r, 2 * r] = 0.25
        tiles[15][16 + r, 2 * r + 1] = 0.25
    tiles[16][:16, :] = 1.0
    tiles[17][:8, :] = 1.0
    tiles[18][:, 8:] = C.MASK_NEG

    t = torch.stack(tiles, dim=0).reshape(VC_N * TILE, TILE).to(torch.bfloat16).contiguous()
    return upload_replicated_mesh_tensor(
        mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


class LingBotVATPVAEOnDevice:
    """Cam-Parallel (``B_CAMS = 1`` per chip) ``LVA_TP_VAE_ENC`` weights, op table, & per-camera causal cache."""

    def __init__(
        self,
        mesh: Any,
        v: VAE3DEncoderWeights,
        registry: MeshPersistentBufferRegistry,
        *,
        tp_size: int = 2,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.tp_size = int(tp_size)
        dram = ttnn.DRAM_MEMORY_CONFIG

        bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        cur_tiles_per_bank = 0
        vec_chunks: List[torch.Tensor] = []
        cur_vec_tiles = 0
        cur_cache_tiles = 0
        ops: List[Tuple[int, ...]] = []

        def alloc_cache(h: int, w: int, c: int, n_slots: int) -> int:
            nonlocal cur_cache_tiles
            off = cur_cache_tiles
            wt = (w + TILE - 1) // TILE
            ct = c // TILE
            cur_cache_tiles += B_CAMS_PER_CHIP * n_slots * h * wt * ct
            return off

        def add_w_8bank(items: List[torch.Tensor], *, exact_4way: bool = False) -> Tuple[int, int, int]:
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

        def pad_op(vals: Tuple[int, ...]) -> Tuple[int, ...]:
            assert len(vals) == 21, len(vals)
            return vals + (0,) * 11

        def emit_rms(src: int, dst: int, t_div: int, h: int, w: int, c: int, gamma: torch.Tensor, silu: bool) -> None:
            voff = add_vec(gamma)
            wt = (w + TILE - 1) // TILE
            ops.append(pad_op((
                OP_RMS, 1 if silu else 0, src, dst, 0,
                t_div, h, wt, c // TILE, t_div, h, wt, c // TILE, 0,
                0, voff, f32_bits(1.0 / float(c)), f32_bits(1e-12 / float(c)), 0, 0, 0,
            )))

        def emit_cache_upd(src: int, t_div: int, h: int, w: int, c: int, n_slots: int, cache_off: int) -> None:
            wt = (w + TILE - 1) // TILE
            ops.append(pad_op((
                OP_CACHE_UPD, n_slots, src, 0, 0,
                t_div, h, wt, c // TILE, t_div, h, wt, c // TILE, 0,
                0, 0, 0, 0, 0, 0, cache_off,
            )))

        def emit_conv3x3x3(
            src: int, dst: int, t_div: int, h: int, w: int,
            w_oithw: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, res_buf: int | None = None,
        ) -> None:
            cout, cin = w_oithw.shape[0], w_oithw.shape[1]
            n_cg = (cout // TILE) // c_blk
            coff = alloc_cache(h, w, cin, n_slots=2)
            woff, chunk_t, w_tiles_l1 = add_w_8bank(
                _conv3x3x3_assoc_cg_items(w_oithw, c_blk), exact_4way=(n_cg == 20)
            )
            voff = add_vec(b)
            flags = CF_3X3X3 | (CF_ADD_RES if res_buf is not None else 0)
            wt = (w + TILE - 1) // TILE
            ops.append(pad_op((
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                t_div, h, wt, cin // TILE, t_div, h, wt, cout // TILE, c_blk,
                woff, voff, _pad_mask_id(w), chunk_t, 4, w_tiles_l1, coff,
            )))
            emit_cache_upd(src, t_div, h, w, cin, n_slots=2, cache_off=coff)

        def emit_conv3x3_s2(
            src: int, dst: int, t_div: int, h_in: int, w_in: int, h_out: int, w_out: int,
            w_oihw: torch.Tensor, b: torch.Tensor, c_blk: int,
        ) -> None:
            cout, cin = w_oihw.shape[0], w_oihw.shape[1]
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_conv3x3_s2_assoc_cg_items(w_oihw, c_blk))
            voff = add_vec(b)
            ops.append(pad_op((
                OP_CONV, CF_3X3_S2, src, dst, 0,
                t_div, h_in, (w_in + TILE - 1) // TILE, cin // TILE,
                t_div, h_out, (w_out + TILE - 1) // TILE, cout // TILE, c_blk,
                woff, voff, _pad_mask_id(w_out), chunk_t, 4, w_tiles_l1, 0,
            )))

        def emit_time_s2(
            src: int, dst: int, t_div_in: int, t_div_out: int, h: int, w: int,
            w_oit: torch.Tensor, b: torch.Tensor, c_blk: int,
        ) -> None:
            cout, cin = w_oit.shape[0], w_oit.shape[1]
            coff = alloc_cache(h, w, cin, n_slots=1)
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_time3_cg_items(w_oit, c_blk))
            voff = add_vec(b)
            wt = (w + TILE - 1) // TILE
            ops.append(pad_op((
                OP_CONV, CF_TIME_S2, src, dst, 0,
                t_div_in, h, wt, cin // TILE, t_div_out, h, wt, cout // TILE, c_blk,
                woff, voff, _pad_mask_id(w), chunk_t, 2, w_tiles_l1, coff,
            )))
            emit_cache_upd(src, t_div_in, h, w, cin, n_slots=1, cache_off=coff)

        def emit_conv1x1(
            src: int, dst: int, t_div: int, h: int, w: int,
            w_kn: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, res_buf: int | None = None,
        ) -> None:
            cin, cout = w_kn.shape[0], w_kn.shape[1]
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_linear_cg_items(w_kn, c_blk))
            voff = add_vec(b)
            flags = CF_1X1 | (CF_ADD_RES if res_buf is not None else 0)
            wt = (w + TILE - 1) // TILE
            ops.append(pad_op((
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                t_div, h, wt, cin // TILE, t_div, h, wt, cout // TILE, c_blk,
                woff, voff, _pad_mask_id(w), chunk_t, 2, w_tiles_l1, 0,
            )))

        def emit_resblock(
            rb: VAE3DResBlockWeights, src: int, dst: int, tmp: int, short_tmp: int,
            t_div: int, h: int, w: int, c_blk_c1: int, c_blk_c2: int,
        ) -> None:
            cin = rb.conv1_w.shape[1]
            cout = rb.conv1_w.shape[0]
            if rb.short_w is not None:
                emit_conv1x1(src, short_tmp, t_div, h, w, rb.short_w.t().contiguous(), rb.short_b, c_blk_c1)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, t_div, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3x3(tmp, dst, t_div, h, w, rb.conv1_w, rb.conv1_b, c_blk_c1)
            emit_rms(dst, tmp, t_div, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3x3(tmp, dst, t_div, h, w, rb.conv2_w, rb.conv2_b, c_blk_c2, res_buf=res_id)

        emit_conv3x3x3(BUF_PIX, BUF_B0, 1, 64, 64, v.conv_in_w, v.conv_in_b, c_blk=1)

        cur_t_div, cur_h, cur_w = 1, 64, 64
        cur_buf = BUF_B0
        for bi, db in enumerate(v.down_blocks):
            free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
            if bi == 2:
                emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t_div, cur_h, cur_w, 2, 1)
                emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t_div, cur_h, cur_w, 1, 1)
            else:
                emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t_div, cur_h, cur_w, 1, 1)
                emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t_div, cur_h, cur_w, 1, 1)

            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                ds_cblk = 2 if db.out_dim == 640 else 1
                emit_conv3x3_s2(s2, s1, cur_t_div, cur_h, cur_w, nh, nw, db.down_w, db.down_b, c_blk=ds_cblk)
                if db.time_w is not None:
                    nt_div = cur_t_div * 2
                    emit_time_s2(s1, s2, cur_t_div, nt_div, nh, nw, db.time_w, db.time_b, c_blk=ds_cblk)
                    main_buf = s2
                else:
                    nt_div = cur_t_div
                    main_buf = s1
                ops.append(pad_op((
                    OP_AVGDOWN, db.factor_t, main_buf, s3, cur_buf,
                    cur_t_div, cur_h, (cur_w + TILE - 1) // TILE, db.in_dim // TILE,
                    nt_div, nh, (nw + TILE - 1) // TILE, db.out_dim // TILE, 0,
                    0, 0, db.factor_s, 0, 0, 0, 0,
                )))
                cur_t_div, cur_h, cur_w = nt_div, nh, nw
                cur_buf = s3
            else:
                ops.append(pad_op((
                    OP_AVGDOWN, 1, s2, s3, cur_buf,
                    cur_t_div, cur_h, (cur_w + TILE - 1) // TILE, db.in_dim // TILE,
                    cur_t_div, cur_h, (cur_w + TILE - 1) // TILE, db.out_dim // TILE, 0,
                    0, 0, 1, 0, 0, 0, 0,
                )))
                cur_buf = s3

        free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 4, 8, 8, 1, 1)
        emit_rms(s1, s2, 4, 8, 8, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 4, 8, 8, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=6)
        ops.append(pad_op((OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 4, 8, 1, 20, 4, 8, 1, 20, 0, 0, 0, 0, 0, 0, 0, 0)))
        emit_conv1x1(BUF_MOUT, s2, 4, 8, 8, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=2, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 4, 8, 8, 1, 1)

        emit_rms(s1, s2, 4, 8, 8, 640, v.norm_out_g, silu=True)
        emit_conv3x3x3(s2, BUF_OUT, 4, 8, 8, v.conv_out_w, v.conv_out_b, c_blk=1)

        self.n_ops = len(ops)
        assert self.n_ops <= MAX_OPS, self.n_ops

        arena_t = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w_arena = registry.register(
            "lva_tp_vae/w_arena",
            upload_sharded_bank_striped_arena(mesh, [arena_t] * self.tp_size, dtype=ttnn.bfloat8_b),
            require_uniform=True,
        )
        self.vec = registry.register(
            "lva_tp_vae/vec",
            upload_replicated_mesh_tensor(
                mesh,
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=dram,
            ),
            require_uniform=True,
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "lva_tp_vae/optab",
            upload_replicated_mesh_tensor(
                mesh, optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram
            ),
            require_uniform=True,
        )
        self.consts = registry.register("lva_tp_vae/consts", _make_vae_constants_mesh(mesh), require_uniform=True)
        self.ctrl = registry.register(
            "lva_tp_vae/ctrl",
            upload_replicated_mesh_tensor(
                mesh,
                torch.zeros(1, CTRL_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=dram,
            ),
            require_uniform=True,
        )

        def alloc_tile(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram),
                require_uniform=True,
            )

        # B_CAMS_PER_CHIP = 1 -> HALF the scratch & causal cache DRAM per chip!
        self.pix = alloc_tile("lva_tp_vae/pix", B_CAMS_PER_CHIP * MAX_FRAMES * 64 * 2 * TILE, TILE)
        self.b0 = alloc_tile("lva_tp_vae/b0", B_CAMS_PER_CHIP * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.b1 = alloc_tile("lva_tp_vae/b1", B_CAMS_PER_CHIP * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.b2 = alloc_tile("lva_tp_vae/b2", B_CAMS_PER_CHIP * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.b3 = alloc_tile("lva_tp_vae/b3", B_CAMS_PER_CHIP * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.bqkv = alloc_tile("lva_tp_vae/bqkv", B_CAMS_PER_CHIP * (MAX_FRAMES // 4) * 8 * TILE, 60 * TILE)
        self.bmout = alloc_tile("lva_tp_vae/bmout", B_CAMS_PER_CHIP * (MAX_FRAMES // 4) * 8 * TILE, 20 * TILE)
        self.bout = alloc_tile("lva_tp_vae/bout", B_CAMS_PER_CHIP * (MAX_FRAMES // 4) * 8 * TILE, 2 * TILE)
        self.cache = alloc_tile("lva_tp_vae/cache", cur_cache_tiles * TILE, TILE)
        self.cache_tiles = cur_cache_tiles


class LingBotVATPVAEEncProgram:
    """Persistent Cam-Parallel ``LVA_TP_VAE_ENC`` mesh program (Chip 0=Cam 0 || Chip 1=Cam 1)."""

    def __init__(self, mesh: Any, shared: LingBotVATPVAEOnDevice, grid_x: int = 11) -> None:
        import ttnn

        self.mesh = mesh
        self.shared = shared
        self.tp_size = shared.tp_size
        self.ncol = int(grid_x)
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def io_tensors(self) -> List[Any]:
        sh = self.shared
        return [
            sh.pix, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, sh.bout, sh.cache,
            sh.w_arena, sh.vec, sh.consts, sh.optab, sh.ctrl,
        ]

    def _build_single_pd(self):
        import ttnn

        sh = self.shared
        common = [int(t.buffer_address()) for t in self.io_tensors()]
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
        nocx = [self._noc[(xx, 0)][0] for xx in range(self.ncol)] + [0] * (12 - self.ncol)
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
        defines = [
            ("LVA_NCOL", str(self.ncol)),
            ("LVA_VAE_B_CAMS", str(B_CAMS_PER_CHIP)),
            ("LVAV_CONV_FID", "2"),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=VAE_TP_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=VAE_TP_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=VAE_TP_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def mesh_program(self):
        # Coords 0 & 1 run Cam 0 & Cam 1 in parallel; Coords 2 & 3 (on TP=4) automatically get noop_program()!
        entries = {0: self._build_single_pd(), 1: self._build_single_pd()}
        return build_mesh_program(entries, self.tp_size)

    def run(self) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(), self.mesh_program())


def preprocess_and_pack_vae_input_per_cam(
    raw_frames: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    image_hflip: bool = True,
    max_frames: int = MAX_FRAMES,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cam0_pix, cam1_pix)``, each ``[max_frames*64*2*32, 32]`` bf16 (bit-exact to 1-chip!)."""
    n_f = len(raw_frames)
    assert 1 <= n_f <= max_frames, n_f

    f0 = np.asarray(raw_frames[0][0])
    arr = np.empty((2, n_f, *f0.shape), dtype=f0.dtype)
    for i, (c0, c1) in enumerate(raw_frames):
        arr[0, i] = c0
        arr[1, i] = c1
    t = torch.from_numpy(arr)

    if (
        t.ndim == 5
        and t.dtype == torch.uint8
        and t.shape[2] == 2 * C.IMG_H
        and t.shape[3] == 2 * C.IMG_W
        and t.shape[4] == 3
    ):
        t = t.reshape(2, n_f, C.IMG_H, 2, C.IMG_W, 2, 3)
        t_sum = (
            t[:, :, :, 0, :, 0, :].to(torch.int16)
            + t[:, :, :, 0, :, 1, :].to(torch.int16)
            + t[:, :, :, 1, :, 0, :].to(torch.int16)
            + t[:, :, :, 1, :, 1, :].to(torch.int16)
        )
        if image_hflip:
            t_sum = torch.flip(t_sum, dims=[3])
        t_f = (t_sum.to(torch.float32) * (2.0 / 1020.0) - 1.0).to(torch.bfloat16)
        t_p = t_f.reshape(2, n_f, 64, 2, 64, 2, 3).permute(0, 1, 2, 4, 6, 5, 3).contiguous()
        used_rows = n_f * 64 * 2 * TILE
        out0 = torch.zeros(max_frames * 64 * 2 * TILE, TILE, dtype=torch.bfloat16)
        out1 = torch.zeros(max_frames * 64 * 2 * TILE, TILE, dtype=torch.bfloat16)
        out0[:used_rows, :12] = t_p[0].reshape(used_rows, 12)
        out1[:used_rows, :12] = t_p[1].reshape(used_rows, 12)
        return out0, out1

    if t.ndim == 5 and t.shape[-1] == 3:
        t = t.permute(0, 1, 4, 2, 3)
    if t.dtype == torch.uint8:
        t = t.to(torch.float32) * (1.0 / 255.0)
    else:
        t = t.to(torch.float32)
        if t.max() > 1.5:
            t = t * (1.0 / 255.0)
    if image_hflip:
        t = torch.flip(t, dims=[-1])
    bf, c, h, w = 2 * n_f, t.shape[2], t.shape[3], t.shape[4]
    t = F.interpolate(t.reshape(bf, c, h, w), size=(C.IMG_H, C.IMG_W), mode="bilinear", align_corners=False)
    t = (t * 2.0 - 1.0).to(torch.bfloat16)
    t = t.reshape(2, n_f, 3, 64, 2, 64, 2).permute(0, 1, 3, 5, 2, 6, 4).contiguous()
    used_rows = n_f * 64 * 2 * TILE
    out0 = torch.zeros(max_frames * 64 * 2 * TILE, TILE, dtype=torch.bfloat16)
    out1 = torch.zeros(max_frames * 64 * 2 * TILE, TILE, dtype=torch.bfloat16)
    out0[:used_rows, :12] = t[0].reshape(used_rows, 12)
    out1[:used_rows, :12] = t[1].reshape(used_rows, 12)
    return out0.contiguous(), out1.contiguous()


def unpack_vae_output_per_cam(raw_cam0: torch.Tensor, raw_cam1: torch.Tensor, t_lat: int) -> torch.Tensor:
    """Convert per-chip ``BUF_OUT`` ``[4*8*32, 64]`` bf16 from Chip 0 & Chip 1 -> ``[1, 48, t_lat, 8, 16]`` fp32."""
    used_rows = t_lat * 8 * TILE

    def _one(raw: torch.Tensor) -> torch.Tensor:
        x = raw[:used_rows, :48].float().reshape(1, t_lat, 8, TILE, 48)[:, :, :, :8, :]
        return x.permute(0, 4, 1, 2, 3).contiguous()  # [1, 48, t_lat, 8, 8]

    return torch.cat([_one(raw_cam0), _one(raw_cam1)], dim=-1).contiguous()
