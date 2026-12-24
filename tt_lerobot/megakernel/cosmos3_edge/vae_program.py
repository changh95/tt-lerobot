"""Stage 0 (``C3E_VAE_ENC``) host driver: On-device Blackhole Wan2.2 2D VAE Encoder + Fused Quant/Std/Patchify.

Replaces the ~120 ms Host CPU ``AutoencoderKLWan.encode()`` with a ~3.3 ms persistent ``ttnn.generic_op``
adapted from FastWAM's 100% ``TILE_LAYOUT`` + Associative FPU Shift + 8-bank bfp8 mcast architecture:
  - Input:  ``pix_patch`` ``[96 * 160, 32]`` bf16 ``TILE_LAYOUT`` (480 tiles = 983 KB, patch_size=2 unshuffle)
  - Output: ``cond_lat``  ``[10 * 32, 64]`` fp32 ``TILE_LAYOUT`` (normalized ``[1, 48, 1, 10, 20]``)
            AND merges the 50 clean 2x2 patches (rows 0..49) directly in-place into ``gen_shared.x_vid``!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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
from .weights import Cosmos3EdgeFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
CV_KERNELS = {r: str(KDIR / f"cv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match cv_defs.hpp
OP_DONE, OP_CONV, OP_RMS, OP_AVGDOWN, OP_MID_ATTN, OP_QUANT, OP_PATCH_XVID = 0, 1, 2, 3, 4, 5, 6
CF_3X3_S1, CF_3X3_S2, CF_1X1 = 0, 1, 2
CF_ADD_RES = 4
BUF_PIX, BUF_B0, BUF_B1, BUF_B2, BUF_B3, BUF_QKV, BUF_MOUT, BUF_LAT, BUF_XVID = 0, 1, 2, 3, 4, 5, 6, 7, 8

VC_M16, VC_M8, VC_M20, VC_MSK20 = 16, 17, 18, 19
VC_N = 20

CB_IN0, CB_W, CB_BIAS, CB_RES, CB_OUT, CB_GAM, CB_SQ, CB_RSTD, CB_ACC = 0, 1, 2, 3, 4, 5, 6, 7, 8
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_OUT32, CB_ARENA = 9, 10, 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_OPD, CB_ROWRDY, CB_SYNC = 18, 19, 20, 21

ARENA_BYTES = 14 * 69_632  # 974,848 B (exact multiple of T8, T16, T32)
OPD_BYTES = 256
SYNC_BYTES = 64 * 16 + 64 * 64  # 5120 B
T8, T16, T32 = 1088, 2048, 4096

PATCH_H, PATCH_W = C.CANVAS_H // 2, C.CANVAS_W // 2  # 96, 160


@dataclass
class _VAEResBlock:
    norm1_g: torch.Tensor
    conv1_w: torch.Tensor
    conv1_b: torch.Tensor
    norm2_g: torch.Tensor
    conv2_w: torch.Tensor
    conv2_b: torch.Tensor
    short_w: Optional[torch.Tensor]
    short_b: Optional[torch.Tensor]


@dataclass
class _VAEDownBlock:
    in_dim: int
    out_dim: int
    factor_t: int
    factor_s: int
    resnets: List[_VAEResBlock]
    down_w: Optional[torch.Tensor]
    down_b: Optional[torch.Tensor]


def patchify_canvas_for_bh_vae(pixel_values_videos_gen: torch.Tensor) -> torch.Tensor:
    """``[1, 3, 1, 192, 320]`` float32 -> ``[96 * 160, 32]`` bf16 (exact Wan2.2 ``patch_size=2`` unshuffle)."""
    x = pixel_values_videos_gen.reshape(1, 3, 1, PATCH_H, 2, PATCH_W, 2)
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    x = x.reshape(12, PATCH_H * PATCH_W).transpose(0, 1).contiguous()  # [15360, 12]
    out = torch.zeros(PATCH_H * PATCH_W, TILE, dtype=torch.bfloat16)
    out[:, :12] = x.to(torch.bfloat16)
    return out


def make_c3e_vae_constants(device):
    """20 constant bf16 tiles for ``C3E_VAE_ENC`` (shift/decimate/avg/mask matrices for 96x160 -> 12x20)."""
    import ttnn

    tiles = [torch.zeros(TILE, TILE, dtype=torch.float32) for _ in range(VC_N)]
    tiles[0].fill_(1.0)  # VC_ONES
    tiles[1] = torch.eye(TILE, dtype=torch.float32)  # VC_IDENT
    # tiles[2] = VC_ZERO
    tiles[3][:, 0] = 1.0  # VC_E0

    for r in range(1, TILE):
        tiles[4][r, r - 1] = 1.0  # VC_S_DN
    for r in range(TILE - 1):
        tiles[5][r, r + 1] = 1.0  # VC_S_UP
    tiles[6][0, 31] = 1.0  # VC_E_0_31
    tiles[7][31, 0] = 1.0  # VC_E_31_0
    for r in range(16):
        tiles[8][r, 2 * r] = 1.0       # VC_D_EV0
        tiles[9][16 + r, 2 * r] = 1.0  # VC_D_EV1
        tiles[10][r, 2 * r + 1] = 1.0       # VC_D_OD0
        tiles[11][16 + r, 2 * r + 1] = 1.0  # VC_D_OD1
    for r in range(15):
        tiles[12][r, 2 * r + 2] = 1.0       # VC_D2_A
        tiles[13][16 + r, 2 * r + 2] = 1.0  # VC_D2_B
    tiles[13][15, 0] = 1.0
    for r in range(16):
        tiles[14][r, 2 * r] = 0.25
        tiles[14][r, 2 * r + 1] = 0.25
        tiles[15][16 + r, 2 * r] = 0.25
        tiles[15][16 + r, 2 * r + 1] = 0.25
    # Padding row masks for Cosmos3-Edge widths: W=80 (rem 16), W=40 (rem 8), W=20 (rem 20)
    tiles[VC_M16][:16, :] = 1.0
    tiles[VC_M8][:8, :] = 1.0
    tiles[VC_M20][:20, :] = 1.0
    # MidAttn col mask: cols 0..19 valid, 20..31 = MASK_NEG (-1e4)
    tiles[VC_MSK20][:, 20:] = C.MASK_NEG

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
    if rem == 8:
        return VC_M8
    if rem == 20:
        return VC_M20
    raise ValueError(f"Unsupported width remainder {rem} for W={w}")


def _conv3x3_assoc_cg_items(w_oihw: torch.Tensor, c_blk: int, *, stride2: bool) -> List[torch.Tensor]:
    cout, cin, kh, kw = w_oihw.shape
    assert kh == 3 and kw == 3 and cout % (c_blk * TILE) == 0 and cin % TILE == 0
    c_in_t = cin // TILE
    c_out_t = cout // TILE
    n_cg = c_out_t // c_blk
    dx_order = (0, 1, 2) if stride2 else (1, 0, 2)
    wt = [[w_tiles(w_oihw[:, :, dy, dx].t().contiguous()) for dx in range(3)] for dy in range(3)]
    items = []
    for cg in range(n_cg):
        c0 = cg * c_blk
        dy_blocks = []
        for dy in range(3):
            cat_dx = torch.cat([wt[dy][dx][:, c0 : c0 + c_blk] for dx in dx_order], dim=1)
            dy_blocks.append(cat_dx.reshape(c_in_t * 3 * c_blk, TILE, TILE))
        items.append(torch.cat(dy_blocks, dim=0).contiguous())
    return items


def _linear_cg_items(w_kn: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
    wt = w_tiles(w_kn)
    n_t = wt.shape[1]
    assert n_t % c_blk == 0
    n_cg = n_t // c_blk
    return [wt[:, cg * c_blk : (cg + 1) * c_blk].reshape(-1, TILE, TILE).contiguous() for cg in range(n_cg)]


class C3EVAEWeightsOnDevice:
    """Packed Stage 0 (``C3E_VAE_ENC``) 8-bank chunk-striped bfp8 weights, op table, & TILE_LAYOUT scratch."""

    def __init__(
        self,
        device,
        weights: Cosmos3EdgeFoldedWeights,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        dram = ttnn.DRAM_MEMORY_CONFIG
        sd = weights.vae_encoder_state_dict
        cfg = weights.vae_config
        latents_mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32)  # [48]
        latents_std = torch.tensor(cfg["latents_std"], dtype=torch.float32)    # [48]

        def get(k: str) -> torch.Tensor:
            return sd[k].to(torch.bfloat16).contiguous()

        def get_c3d_2d(k: str) -> torch.Tensor:
            return get(k)[:, :, -1, :, :].contiguous()

        def load_res(prefix: str) -> _VAEResBlock:
            sw_k = f"{prefix}.conv_shortcut.weight"
            if sw_k in sd:
                sw = get(sw_k)[:, :, 0, 0, 0].contiguous()
                sb = get(f"{prefix}.conv_shortcut.bias")
            else:
                sw, sb = None, None
            return _VAEResBlock(
                norm1_g=get(f"{prefix}.norm1.gamma").reshape(-1),
                conv1_w=get_c3d_2d(f"{prefix}.conv1.weight"),
                conv1_b=get(f"{prefix}.conv1.bias"),
                norm2_g=get(f"{prefix}.norm2.gamma").reshape(-1),
                conv2_w=get_c3d_2d(f"{prefix}.conv2.weight"),
                conv2_b=get(f"{prefix}.conv2.bias"),
                short_w=sw,
                short_b=sb,
            )

        conv_in_w = torch.zeros(160, 32, 3, 3, dtype=torch.bfloat16)
        conv_in_w[:, :12, :, :] = get_c3d_2d("encoder.conv_in.weight")
        conv_in_b = get("encoder.conv_in.bias")

        down_specs = [
            (0, 160, 160, 1, 2, True),
            (1, 160, 320, 2, 2, True),
            (2, 320, 640, 2, 2, True),
            (3, 640, 640, 1, 1, False),
        ]
        down_blocks: List[_VAEDownBlock] = []
        for idx, ind, outd, ft, fs, has_down in down_specs:
            pfx = f"encoder.down_blocks.{idx}"
            resnets = [load_res(f"{pfx}.resnets.{r}") for r in range(2)]
            if has_down:
                dw = get(f"{pfx}.downsampler.resample.1.weight")
                db = get(f"{pfx}.downsampler.resample.1.bias")
            else:
                dw, db = None, None
            down_blocks.append(_VAEDownBlock(ind, outd, ft, fs, resnets, dw, db))

        mid_res0 = load_res("encoder.mid_block.resnets.0")
        mid_attn_norm_g = get("encoder.mid_block.attentions.0.norm.gamma").reshape(-1)
        qkv_w_raw = get("encoder.mid_block.attentions.0.to_qkv.weight")[:, :, 0, 0].float()
        qkv_b_raw = get("encoder.mid_block.attentions.0.to_qkv.bias").float()
        inv_sqrt_640 = 1.0 / math.sqrt(640.0)
        qkv_w_raw[:640] *= inv_sqrt_640
        qkv_b_raw[:640] *= inv_sqrt_640
        mid_attn_qkv_w = qkv_w_raw.t().contiguous().to(torch.bfloat16)
        mid_attn_qkv_b = qkv_b_raw.to(torch.bfloat16)
        mid_attn_proj_w = get("encoder.mid_block.attentions.0.proj.weight")[:, :, 0, 0].t().contiguous()
        mid_attn_proj_b = get("encoder.mid_block.attentions.0.proj.bias")
        mid_res1 = load_res("encoder.mid_block.resnets.1")

        norm_out_g = get("encoder.norm_out.gamma").reshape(-1)
        conv_out_w = get_c3d_2d("encoder.conv_out.weight")  # [96, 640, 3, 3]
        conv_out_b = get("encoder.conv_out.bias")

        # Fused quant_conv(96->48) + (mu - mean)/std -> padded [96, 64] linear + [64] bias!
        q_w = get("quant_conv.weight")[:48, :, 0, 0, 0].float()  # [48, 96]
        q_b = get("quant_conv.bias")[:48].float()               # [48]
        quant_w_pad = torch.zeros(96, 64, dtype=torch.bfloat16)
        quant_w_pad[:, :48] = (q_w / latents_std[:, None]).t().to(torch.bfloat16)
        quant_b_pad = torch.zeros(64, dtype=torch.bfloat16)
        quant_b_pad[:48] = ((q_b - latents_mean) / latents_std).to(torch.bfloat16)

        bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        cur_tiles_per_bank = 0
        vec_chunks: List[torch.Tensor] = []
        cur_vec_tiles = 0
        ops: List[Tuple[int, ...]] = []

        def add_w_8bank(items: List[torch.Tensor]) -> Tuple[int, int]:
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
            rb: _VAEResBlock, src: int, dst: int, tmp: int, short_tmp: int,
            h: int, w: int, c_blk_out: int,
        ) -> None:
            cin, cout = rb.conv1_w.shape[1], rb.conv1_w.shape[0]
            if rb.short_w is not None:
                emit_conv1x1(src, short_tmp, h, w, rb.short_w.t().contiguous(), rb.short_b, c_blk_out)
                res_id = short_tmp
            else:
                res_id = src
            emit_rms(src, tmp, h, w, cin, rb.norm1_g, silu=True)
            emit_conv3x3(tmp, dst, h, w, h, w, rb.conv1_w, rb.conv1_b, c_blk_out)
            emit_rms(dst, tmp, h, w, cout, rb.norm2_g, silu=True)
            emit_conv3x3(tmp, dst, h, w, h, w, rb.conv2_w, rb.conv2_b, c_blk_out, res_buf=res_id)

        # ---- Build exact 46-op Wan2.2 2D VAE Encoder schedule for 192x320 -> 10x20x48 + x_vid merge ----
        # 1. conv_in: PIX [96, 5t, 1t] -> B0 [96, 5t, 5t]
        emit_conv3x3(BUF_PIX, BUF_B0, 96, 160, 96, 160, conv_in_w, conv_in_b, c_blk=1)

        # 2. 4 DownBlocks: 96x160 -> 48x80 -> 24x40 -> 12x20 -> 12x20
        block_cblk = [1, 2, 2, 2]
        cur_h, cur_w = 96, 160
        cur_buf = BUF_B0
        for bi, db in enumerate(down_blocks):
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

        # 3. MidBlock at 12x20 (W_t=1), C=640 (20t)
        free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
        emit_resblock(mid_res0, cur_buf, s1, s2, s3, 12, 20, 2)
        emit_rms(s1, s2, 12, 20, 640, mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 12, 20, mid_attn_qkv_w, mid_attn_qkv_b, c_blk=6)
        ops.append((OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 12, 1, 20, 12, 1, 20, 0, 0, 0, 0, 0))
        emit_conv1x1(BUF_MOUT, s2, 12, 20, mid_attn_proj_w, mid_attn_proj_b, c_blk=2, res_buf=s1)
        emit_resblock(mid_res1, s2, s1, s3, cur_buf, 12, 20, 2)

        # 4. Head: norm_out + conv_out(640->96)
        emit_rms(s1, s2, 12, 20, 640, norm_out_g, silu=True)
        emit_conv3x3(s2, s3, 12, 20, 12, 20, conv_out_w, conv_out_b, c_blk=1)

        # 5. Op 44: Fused quant_conv(96->48) + standardize -> BUF_LAT [10*32, 64] fp32!
        #    Pack quant_w_pad [96, 64] (6 bf16 tiles) in VEC for full bf16/HiFi4 accuracy!
        q_w_tiles = w_tiles(quant_w_pad).reshape(6, TILE, TILE)  # K-major [3, 2, 32, 32]
        q_woff = cur_vec_tiles
        vec_chunks.append(q_w_tiles)
        cur_vec_tiles += 6
        q_boff = add_vec(quant_b_pad)
        ops.append((OP_QUANT, 0, s3, BUF_LAT, 0, 10, 1, 3, 10, 1, 2, 2, q_woff, q_boff, VC_M20, 0))

        # 6. Op 45: Pack 50 clean 2x2 patches (rows 0..49) from BUF_LAT directly into BUF_XVID!
        ops.append((OP_PATCH_XVID, 0, BUF_LAT, BUF_XVID, 0, 10, 1, 2, 2, 1, 6, 0, 0, 0, 0, 0))

        self.n_ops = len(ops)
        assert self.n_ops <= 64, self.n_ops

        arena_t = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w_arena = registry.register("cv/w_arena", upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat8_b))
        self.vec = registry.register(
            "cv/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "cv/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = registry.register("cv/consts", make_c3e_vae_constants(device))

        def alloc_tile(name: str, rows: int, cols: int, dtype=None):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([rows, cols]), dtype or ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                ),
            )

        # Level 0 max: 96 * 5 = 480 tile rows x 5 channel tiles = 2,400 tiles = 4.92 MB each!
        self.b0 = alloc_tile("cv/b0", 480 * TILE, 5 * TILE)
        self.b1 = alloc_tile("cv/b1", 480 * TILE, 5 * TILE)
        self.b2 = alloc_tile("cv/b2", 480 * TILE, 5 * TILE)
        self.b3 = alloc_tile("cv/b3", 480 * TILE, 5 * TILE)
        self.bqkv = alloc_tile("cv/bqkv", 12 * TILE, 60 * TILE)
        self.bmout = alloc_tile("cv/bmout", 12 * TILE, 20 * TILE)
        self.pix_patch = alloc_tile("cv/pix_patch", PATCH_H * PATCH_W, TILE)
        self.cond_lat = alloc_tile("cv/cond_lat", 10 * TILE, 2 * TILE, dtype=ttnn.float32)


class C3EVAEProgram:
    """Persistent Stage 0 ``ttnn.generic_op`` program (Wan2.2 2D VAE Encoder + Fused Quant/Std/Patchify)."""

    def __init__(self, device, shared: C3EVAEWeightsOnDevice, ncol: int = 11) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.ncol = int(ncol)
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_descriptor(self, pix_patch, cond_lat, x_vid, *, patch_xvid: bool = True):
        import ttnn

        sh = self.shared
        n_ops = sh.n_ops if patch_xvid else (sh.n_ops - 1)
        common = [
            int(pix_patch.buffer_address()),
            int(sh.b0.buffer_address()),
            int(sh.b1.buffer_address()),
            int(sh.b2.buffer_address()),
            int(sh.b3.buffer_address()),
            int(sh.bqkv.buffer_address()),
            int(sh.bmout.buffer_address()),
            int(cond_lat.buffer_address()),
            int(x_vid.buffer_address()),
            int(sh.w_arena.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.consts.buffer_address()),
            int(sh.optab.buffer_address()),
        ]
        key = (n_ops, *common)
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
            ttnn.CBFormatDescriptor(buffer_index=CB_OUT32, data_format=ttnn.float32, page_size=T32),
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

        ct = [n_ops] + list(ttnn.TensorAccessorArgs(sh.b0).get_compile_time_args())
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
        defines = [("C3E_NCOL", str(self.ncol)), ("CV_CONV_FID", "2")]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=CV_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CV_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CV_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, pix_patch, cond_lat, x_vid, *, patch_xvid: bool = True):
        import ttnn

        sh = self.shared
        io = [
            pix_patch, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, cond_lat, x_vid,
            sh.w_arena, sh.vec, sh.consts, sh.optab,
        ]
        ttnn.generic_op(io, self.build_descriptor(pix_patch, cond_lat, x_vid, patch_xvid=patch_xvid))
        return cond_lat
