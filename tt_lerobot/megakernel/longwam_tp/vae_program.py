# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (``LW_VAE_ENC_TP``) mesh host driver (Phase 2: 1-Row H-Halo Spatial-Height-Parallel TP=2 + Replicated fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE, f32_bits
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    SenderSpec,
    allocate_tp_epoch_counters,
    build_mesh_program,
    sender_specs_for_tp,
    setup_tp_fabric_connections,
    upload_replicated_mesh_tensor,
    upload_sharded_bank_striped_arena,
)
from tt_lerobot.megakernel.longwam import config as C
from tt_lerobot.megakernel.longwam.mk_vae.program import (
    ARENA_BYTES,
    BUF_B0,
    BUF_B1,
    BUF_B2,
    BUF_B3,
    BUF_MOUT,
    BUF_PIX,
    BUF_QKV,
    BUF_VTOK,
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
    OP_AVGDOWN,
    OP_CONV,
    OP_MID_ATTN,
    OP_PATCH4,
    OP_RMS,
    OPD_BYTES,
    T8,
    T16,
    T32,
    VC_N,
    _conv3x3_s2_assoc_cg_items,
    _conv3x3x3_assoc_cg_items,
    _linear_cg_items,
    _pad_mask_id,
    _time3_cg_items,
)
from tt_lerobot.megakernel.longwam.weights import (
    LongWAMFoldedWeights,
    VAE3DResBlockWeights,
    row_bcast_tiles,
)
from .config import LongWAMTPCompiledPreset

KDIR = Path(__file__).resolve().parent / "kernels"
LV_TP_KERNELS = {r: str(KDIR / f"lv_tp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

BUF_HALO = 8
OP_HALO_EXCH = 6
OP_ALLGATHER_H = 7
CF_H_SHARDED = 8
VAE_TP_MAX_OPS = 96
VAE_TP_SYNC_BYTES = 64 * 16 + VAE_TP_MAX_OPS * 128  # 13,312 B (matches lv_tp_defs.hpp!)


def make_shared_constants_mesh(mesh: Any) -> Any:
    """4 constant bf16 tiles replicated on every mesh chip: [CST_ONES, CST_IDENT, CST_ZERO, CST_E0]."""
    import ttnn

    ones = torch.ones(TILE, TILE)
    ident = torch.eye(TILE)
    zero = torch.zeros(TILE, TILE)
    e0 = torch.zeros(TILE, TILE)
    e0[:, 0] = 1.0
    t = torch.stack([ones, ident, zero, e0], dim=0).reshape(4 * TILE, TILE).to(torch.bfloat16).contiguous()
    return upload_replicated_mesh_tensor(
        mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def make_vae_constants_mesh(mesh: Any) -> Any:
    """20 constant bf16 tiles replicated on every mesh chip for Stage 1."""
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
    tiles[17][:24, :] = 1.0
    tiles[18][:28, :] = 1.0
    tiles[19][:, 28:] = C.MASK_NEG

    t = torch.stack(tiles, dim=0).reshape(VC_N * TILE, TILE).to(torch.bfloat16).contiguous()
    return upload_replicated_mesh_tensor(
        mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


class LongWAMTPVAEWeightsOnDevice:
    """Packed Stage 1 (``LW_VAE_ENC_TP``) weights, op table, & H-sharded/replicated scratch on mesh."""

    def __init__(
        self,
        mesh: Any,
        weights: LongWAMFoldedWeights,
        registry: MeshPersistentBufferRegistry,
        *,
        tp_size: int = 2,
        ncol: int = 11,
        vae_tp: bool = False,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.tp_size = int(tp_size)
        self.ncol = int(ncol)
        self.vae_tp = bool(vae_tp and self.tp_size in (2, 4))
        v = weights.vae
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.sender_specs: List[SenderSpec] = (
            sender_specs_for_tp(2, wf_y=9, x0=self.ncol - 3) if self.vae_tp else []
        )
        self.tp_counters = (
            registry.register(
                "lv_tp/counters",
                allocate_tp_epoch_counters(mesh, self.sender_specs),
                require_uniform=True,
            )
            if self.vae_tp
            else None
        )

        bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        cur_tiles_per_bank = 0
        vec_chunks: List[torch.Tensor] = []
        cur_vec_tiles = 0
        ops: List[Tuple[int, ...]] = []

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

        def emit_halo(src: int, t: int, h_loc: int, w: int, c_in_t: int) -> None:
            wt = (w + TILE - 1) // TILE
            emit_op(OP_HALO_EXCH, 0, src, BUF_HALO, 0, t, h_loc, wt, c_in_t, t, 1, wt, c_in_t)

        def emit_allgather_h(src: int, dst: int, t: int, h_loc: int, w: int, c_t: int) -> None:
            wt = (w + TILE - 1) // TILE
            emit_op(OP_ALLGATHER_H, 0, src, dst, 0, t, h_loc, wt, c_t, t, 2 * h_loc, wt, c_t)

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
            *, res_buf: Optional[int] = None, sharded: bool = False,
        ) -> None:
            cout, cin = w_oithw.shape[0], w_oithw.shape[1]
            c_in_t, c_out_t = cin // TILE, cout // TILE
            if sharded and src != BUF_PIX:
                emit_halo(src, t, h, w, c_in_t)
            n_cg = c_out_t // c_blk
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_conv3x3x3_assoc_cg_items(w_oithw, c_blk), exact_4way=(n_cg == 20))
            voff = add_vec(b)
            flags = CF_3X3X3 | (CF_ADD_RES if res_buf is not None else 0) | (CF_H_SHARDED if sharded else 0)
            wt = (w + TILE - 1) // TILE
            emit_op(
                OP_CONV, flags, src, dst, 0 if res_buf is None else res_buf,
                t, h, wt, c_in_t, t, h, wt, c_out_t,
                c_blk, woff, voff, _pad_mask_id(w), chunk_t, ring_s, w_tiles_l1,
            )

        def emit_spatial_s2(
            src: int, dst: int, t: int, h_in: int, w_in: int,
            w_oihw: torch.Tensor, b: torch.Tensor, c_blk: int,
            *, sharded: bool = False,
        ) -> None:
            cout, cin = w_oihw.shape[0], w_oihw.shape[1]
            if sharded:
                emit_halo(src, t, h_in, w_in, cin // TILE)
            woff, chunk_t, w_tiles_l1 = add_w_8bank(_conv3x3_s2_assoc_cg_items(w_oihw, c_blk))
            voff = add_vec(b)
            h_out, w_out = h_in // 2, w_in // 2
            flags = CF_3X3_S2 | (CF_H_SHARDED if sharded else 0)
            emit_op(
                OP_CONV, flags, src, dst, 0,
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
            *, sharded: bool = False,
        ) -> None:
            cin = rb.conv1_w.shape[1]
            cout = rb.conv1_w.shape[0]
            if rb.short_w is not None:
                emit_conv1x1(src, short_tmp, t, h, w, rb.short_w.t().contiguous(), rb.short_b, cb1)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, t, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3x3(tmp, dst, t, h, w, rb.conv1_w, rb.conv1_b, cb1, rs1, sharded=sharded)
            emit_rms(dst, tmp, t, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3x3(tmp, dst, t, h, w, rb.conv2_w, rb.conv2_b, cb2, rs2, res_buf=res_id, sharded=sharded)

        cur_t, cur_h, cur_w = 13, (56 if self.vae_tp else 112), 224
        emit_conv3x3x3(BUF_PIX, BUF_B0, cur_t, cur_h, cur_w, v.conv_in_w, v.conv_in_b, c_blk=1, ring_s=4, sharded=self.vae_tp)

        blk_specs = [
            (1, 4, 1, 4, 1, 0),
            (2, 4, 1, 3, 2, 2),
            (2, 3, 1, 2, 2, 2),
            (1, 4, 1, 4, 0, 0),
        ]
        cur_buf = BUF_B0

        for bi, db in enumerate(v.down_blocks):
            is_sh = self.vae_tp
            cb1, rs1, cb2, rs2, cb_sd, cb_td = blk_specs[bi]
            free = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free[0], free[1], free[2]
            emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t, cur_h, cur_w, cb1, rs1, cb2, rs2, sharded=is_sh)
            emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t, cur_h, cur_w, cb2, rs2, cb2, rs2, sharded=is_sh)
            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                emit_spatial_s2(s2, s1, cur_t, cur_h, cur_w, db.down_w, db.down_b, c_blk=cb_sd, sharded=is_sh)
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

        free = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free[0], free[1], free[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 4, cur_h, 28, 1, 4, 1, 4, sharded=self.vae_tp)
        # Reunite full 4 x 14 x 28 right before MidBlock Spatial Self-Attention (1.15 MB AllGather!)
        if self.vae_tp:
            emit_allgather_h(s1, s3, 4, cur_h, 28, 20)
            s1, s3 = s3, s1
            cur_h *= 2
        emit_rms(s1, s2, 4, 14, 28, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 4, 14, 28, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=6)
        emit_op(OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 4, 14, 1, 20, 4, 14, 1, 20)
        emit_conv1x1(BUF_MOUT, s2, 4, 14, 28, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=2, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 4, 14, 28, 1, 4, 1, 4)

        emit_rms(s1, s2, 4, 14, 28, 640, v.norm_out_g, silu=True)
        emit_conv3x3x3(s2, s3, 4, 14, 28, v.conv_out_w, v.conv_out_b, c_blk=1, ring_s=4)
        woff_patch, chunk_patch, _ = add_w_8bank(_linear_cg_items(v.fused_patch_w, c_blk=4))
        voff_patch = add_vec(v.fused_patch_b)
        emit_op(
            OP_PATCH4, 0, s3, BUF_VTOK, 0,
            4, 14, 1, 12, 4, 7, 1, 96,
            4, woff_patch, voff_patch, 0, chunk_patch,
        )

        self.n_ops = len(ops)
        assert self.n_ops <= VAE_TP_MAX_OPS, f"Too many VAE ops: {self.n_ops} > {VAE_TP_MAX_OPS}"

        arena_t = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w_arena = registry.register(
            "lv_tp/w_arena",
            upload_sharded_bank_striped_arena(mesh, [arena_t] * self.tp_size, dtype=ttnn.bfloat8_b),
            require_uniform=True,
        )
        del arena_t

        self.vec = registry.register(
            "lv_tp/vec",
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
            "lv_tp/optab",
            upload_replicated_mesh_tensor(
                mesh, optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram
            ),
            require_uniform=True,
        )
        self.consts = registry.register(
            "lv_tp/vae_consts", make_vae_constants_mesh(mesh), require_uniform=True
        )

        def alloc_tile(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram),
                require_uniform=True,
            )

        # H-sharded VAE halves all 4 peak activation buffers (saves 208 MB/chip DRAM!)
        peak_sp = 392 if self.vae_tp else 784
        self.b0 = alloc_tile("lv_tp/b0", 13 * peak_sp * TILE, 5 * TILE)
        self.b1 = alloc_tile("lv_tp/b1", 13 * peak_sp * TILE, 5 * TILE)
        self.b2 = alloc_tile("lv_tp/b2", 13 * peak_sp * TILE, 5 * TILE)
        self.b3 = alloc_tile("lv_tp/b3", 13 * peak_sp * TILE, 5 * TILE)
        self.bqkv = alloc_tile("lv_tp/bqkv", 4 * 14 * TILE, 60 * TILE)
        self.bmout = alloc_tile("lv_tp/bmout", 4 * 14 * TILE, 20 * TILE)
        self.halo = alloc_tile("lv_tp/halo", 2 * 13 * 40 * TILE, TILE)


class LongWAMTPVAEEncProgram:
    """Persistent Stage 1 multi-chip mesh ``ttnn.generic_op`` program."""

    def __init__(
        self,
        mesh: Any,
        shared: LongWAMTPVAEWeightsOnDevice,
        preset: LongWAMTPCompiledPreset,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.shared = shared
        self.preset = preset
        self.tp_size = preset.tp_size
        self.ncol = preset.grid_x
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_mesh_descriptor(self, pix_patch: Any, clean_tokens: Any) -> Any:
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
            int(sh.halo.buffer_address()),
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
                total_size=VAE_TP_SYNC_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_SYNC, data_format=ttnn.uint32, page_size=VAE_TP_SYNC_BYTES)],
            ),
        ]

        acc_ct = list(ttnn.TensorAccessorArgs(sh.b0).get_compile_time_args())
        spec_by_xy = {(sp.core_x, sp.core_y): sp for sp in sh.sender_specs}
        cnt_addr = int(sh.tp_counters.buffer_address()) if sh.tp_counters is not None else 0

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        nocx = [self._noc[(xx, 0)][0] if xx < self.ncol else 0 for xx in range(12)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [
            ("LW_NCOL", str(self.ncol)),
            ("LW_TP_SIZE", "2" if sh.vae_tp else str(self.tp_size)),
            ("LW_VAE_TP", "1" if sh.vae_tp else "0"),
            ("LV_CONV_FID", "2"),
        ]
        if sh.vae_tp:
            defines = [*list(ttnn.get_fabric_kernel_defines()), ("FT_STATEFUL_NONBLOCK", "1"), *defines]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor

        entries: Dict[int, Any] = {}
        for c in range(self.tp_size):
            my_half = (c & 1) if sh.vae_tp else c
            ct = [sh.n_ops, int(my_half), *acc_ct]
            rt_n = ttnn.RuntimeArgs()
            rt_b = ttnn.RuntimeArgs()
            rt_t = ttnn.RuntimeArgs()
            for x in range(self.ncol):
                for y in range(10):
                    sp = spec_by_xy.get((x, y))
                    if sp is not None:
                        psp = sh.sender_specs[sp.peer_sender_idx]
                        px, py = self._noc[(psp.core_x, psp.core_y)]
                    else:
                        px, py = 0, 0
                    ca = [
                        x, y, y * self.ncol + x, hubx, huby,
                        min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                        *nocx, *nocy,
                        cnt_addr, px, py,
                    ]
                    rt_n[x][y] = list(ca)
                    rt_b[x][y] = list(ca)
                    rt_t[x][y] = list(ca)

            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=LV_TP_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_n, common_runtime_args=common, defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LV_TP_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_b, common_runtime_args=common, defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LV_TP_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_t, common_runtime_args=common, defines=defines,
                    config=cc,
                ),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
            pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            if sh.vae_tp:
                from tt_lerobot.megakernel.fabric_tp.mesh import call_setup_fabric_connection, fabric_node_id

                # Dual-pair intra-board H-halo: (0 <-> 1) and (2 <-> 3) run 2-chip H-halo in parallel!
                src_n = fabric_node_id(self.mesh, c)
                dst_n = fabric_node_id(self.mesh, c ^ 1)
                for sp in sh.sender_specs:
                    core = ttnn.CoreCoord(sp.core_x, sp.core_y)
                    fargs = list(call_setup_fabric_connection(self.mesh, src_n, dst_n, sp.link, pd, core))
                    pd.kernels[1].runtime_args[sp.core_x][sp.core_y].extend(fargs)
            entries[c] = pd

        mpd = build_mesh_program(entries, self.tp_size)
        self._desc[key] = mpd
        return mpd

    def run(self, pix_patch: Any, clean_tokens: Any) -> Any:
        import ttnn

        sh = self.shared
        io = [
            pix_patch, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, clean_tokens, sh.halo,
            sh.w_arena, sh.vec, sh.consts, sh.optab,
        ]
        if sh.tp_counters is not None:
            io.append(sh.tp_counters)
        ttnn.generic_op(io, self.build_mesh_descriptor(pix_patch, clean_tokens))
        return clean_tokens
