"""On-device Blackhole Streaming 3D Causal Wan2.2 VAE Encoder (``LVA_VAE_ENC``).

Replaces Host CPU PyTorch ``WanVAEStreamingWrapper`` (~1,210 ms/chunk for F=16) with ONE persistent
``ttnn.generic_op`` Metal trace (~10–15 ms for F=16, ~2 ms for F=1) using:
  - Row-Aligned TILE_LAYOUT + Associative FPU Horizontal Shift
  - 2D Multicast (8-bank vertical bfp8 weight mcast + horizontal input mcast across cgs)
  - Persistent DRAM Causal Feature Cache (``BUF_CACHE``) across streaming chunks
  - Runtime ``CTRL_BUF = [n_frames, is_first]`` -> ONE single Metal trace handles F=1, 4, 8, 12, 16!
  - Exact fp32 folding of ``quant_conv[:48]`` + ``(mu - latents_mean) / latents_std`` into ``conv_out``!
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import resolve_frozen_wan_path, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
VAE_KERNELS = {r: str(KDIR / f"lva_vae_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match lva_vae_defs.hpp
OP_DONE, OP_CONV, OP_RMS, OP_AVGDOWN, OP_MID_ATTN, OP_CACHE_UPD = 0, 1, 2, 3, 4, 5
CF_3X3X3, CF_3X3_S2, CF_TIME_S2, CF_1X1 = 0, 1, 2, 3
CF_ADD_RES = 4
BUF_PIX, BUF_B0, BUF_B1, BUF_B2, BUF_B3, BUF_QKV, BUF_MOUT, BUF_OUT, BUF_CACHE = 0, 1, 2, 3, 4, 5, 6, 7, 8

VC_M16, VC_M8, VC_MSK8 = 16, 17, 18
VC_N = 19

CB_IN0, CB_W, CB_RES, CB_OUT, CB_GAM, CB_SQ, CB_RSTD = 0, 1, 2, 3, 4, 5, 6
CB_ACC0, CB_ACC1, CB_ACC2 = 7, 8, 9
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_ARENA = 10, 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_BIAS, CB_OPD, CB_ROWRDY, CB_SYNC = 18, 19, 20, 21, 22

ARENA_BYTES = 16 * 69_632  # 1,114,112 B (1088 KB = 1024*T8 = 544*T16 = 272*T32)
OPD_BYTES = 256
MAX_OPS = 96
SYNC_BYTES = 64 * 16 + MAX_OPS * 128  # 13,312 B
CTRL_WORDS = 64
MAX_FRAMES = 16
B_CAMS = 2
T8, T16, T32 = 1088, 2048, 4096


@dataclass
class VAE3DResBlockWeights:
    norm1_g: torch.Tensor
    conv1_w: torch.Tensor  # [Cout, Cin, 3, 3, 3]
    conv1_b: torch.Tensor
    norm2_g: torch.Tensor
    conv2_w: torch.Tensor  # [Cout, Cout, 3, 3, 3]
    conv2_b: torch.Tensor
    short_w: Optional[torch.Tensor]  # [Cout, Cin]
    short_b: Optional[torch.Tensor]


@dataclass
class VAE3DDownBlockWeights:
    in_dim: int
    out_dim: int
    factor_t: int
    factor_s: int
    resnets: List[VAE3DResBlockWeights]
    down_w: Optional[torch.Tensor]  # [Cout, Cout, 3, 3]
    down_b: Optional[torch.Tensor]
    time_w: Optional[torch.Tensor]  # [Cout, Cout, 3]
    time_b: Optional[torch.Tensor]


@dataclass
class VAE3DEncoderWeights:
    conv_in_w: torch.Tensor  # [160, 32, 3, 3, 3] (12 ch padded to 32)
    conv_in_b: torch.Tensor  # [160]
    down_blocks: List[VAE3DDownBlockWeights]
    mid_res0: VAE3DResBlockWeights
    mid_attn_norm_g: torch.Tensor  # [640]
    mid_attn_qkv_w: torch.Tensor   # [640, 1920] (Q pre-scaled by 1/sqrt(640))
    mid_attn_qkv_b: torch.Tensor   # [1920]
    mid_attn_proj_w: torch.Tensor  # [640, 640]
    mid_attn_proj_b: torch.Tensor  # [640]
    mid_res1: VAE3DResBlockWeights
    norm_out_g: torch.Tensor       # [640]
    # Exact folded conv_out + quant_conv[:48] + (mu - mean) / std, padded 48 -> 64!
    conv_out_w: torch.Tensor       # [64, 640, 3, 3, 3]
    conv_out_b: torch.Tensor       # [64]


def load_wan_vae3d_encoder_weights(wan_pretrained_path: str) -> VAE3DEncoderWeights:
    """Load & fold Wan2.2 3D VAE encoder + quant_conv[:48] + standardization (cloning out of file mmap)."""
    wan_dir = resolve_frozen_wan_path(wan_pretrained_path)
    vpath = Path(wan_dir) / "vae"
    cfg = json.loads((vpath / "config.json").read_text())
    latents_mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32)  # [48]
    latents_inv_std = 1.0 / torch.tensor(cfg["latents_std"], dtype=torch.float32)  # [48]

    sf_path = vpath / "diffusion_pytorch_model.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def load_res(prefix: str) -> VAE3DResBlockWeights:
            sw_k = f"{prefix}.conv_shortcut.weight"
            if sw_k in keys:
                sw = get_bf16(sw_k)[:, :, 0, 0, 0].contiguous()
                sb = get_bf16(f"{prefix}.conv_shortcut.bias")
            else:
                sw, sb = None, None
            return VAE3DResBlockWeights(
                norm1_g=get_bf16(f"{prefix}.norm1.gamma").reshape(-1),
                conv1_w=get_bf16(f"{prefix}.conv1.weight"),
                conv1_b=get_bf16(f"{prefix}.conv1.bias"),
                norm2_g=get_bf16(f"{prefix}.norm2.gamma").reshape(-1),
                conv2_w=get_bf16(f"{prefix}.conv2.weight"),
                conv2_b=get_bf16(f"{prefix}.conv2.bias"),
                short_w=sw,
                short_b=sb,
            )

        # conv_in: [160, 12, 3, 3, 3] -> pad Cin 12 -> 32
        cin_raw = get_bf16("encoder.conv_in.weight")
        conv_in_w = torch.zeros(160, 32, 3, 3, 3, dtype=torch.bfloat16)
        conv_in_w[:, :12, :, :, :] = cin_raw
        conv_in_b = get_bf16("encoder.conv_in.bias")

        # 4 ResidualDownBlocks
        dims = [(160, 160, 1, 2), (160, 320, 2, 2), (320, 640, 2, 2), (640, 640, 1, 1)]
        down_blocks: List[VAE3DDownBlockWeights] = []
        for bi, (in_d, out_d, ft, fs) in enumerate(dims):
            bp = f"encoder.down_blocks.{bi}"
            resnets = [load_res(f"{bp}.resnets.0"), load_res(f"{bp}.resnets.1")]
            dw_k = f"{bp}.downsampler.resample.1.weight"
            dw = get_bf16(dw_k) if dw_k in keys else None
            db = get_bf16(f"{bp}.downsampler.resample.1.bias") if dw is not None else None
            tw_k = f"{bp}.downsampler.time_conv.weight"
            tw = get_bf16(tw_k)[:, :, :, 0, 0].contiguous() if tw_k in keys else None
            tb = get_bf16(f"{bp}.downsampler.time_conv.bias") if tw is not None else None
            down_blocks.append(
                VAE3DDownBlockWeights(
                    in_dim=in_d,
                    out_dim=out_d,
                    factor_t=ft,
                    factor_s=fs,
                    resnets=resnets,
                    down_w=dw,
                    down_b=db,
                    time_w=tw,
                    time_b=tb,
                )
            )

        # MidBlock (pre-scale Q of to_qkv by 1 / sqrt(640))
        mid_res0 = load_res("encoder.mid_block.resnets.0")
        mid_attn_norm_g = get_bf16("encoder.mid_block.attentions.0.norm.gamma").reshape(-1)
        qkv_w_f = get_f32("encoder.mid_block.attentions.0.to_qkv.weight")[:, :, 0, 0]  # [1920, 640]
        qkv_b_f = get_f32("encoder.mid_block.attentions.0.to_qkv.bias")  # [1920]
        q_scale = 1.0 / math.sqrt(640.0)
        qkv_w_f[:640] *= q_scale
        qkv_b_f[:640] *= q_scale
        mid_attn_qkv_w = qkv_w_f.t().contiguous().to(torch.bfloat16)  # [640, 1920]
        mid_attn_qkv_b = qkv_b_f.to(torch.bfloat16)
        mid_attn_proj_w = get_bf16("encoder.mid_block.attentions.0.proj.weight")[:, :, 0, 0].t().contiguous()
        mid_attn_proj_b = get_bf16("encoder.mid_block.attentions.0.proj.bias")
        mid_res1 = load_res("encoder.mid_block.resnets.1")

        # Head + exact fp32 folding of quant_conv[:48] + (mu - mean) * inv_std into conv_out!
        norm_out_g = get_bf16("encoder.norm_out.gamma").reshape(-1)
        w_co = get_f32("encoder.conv_out.weight")  # [96, 640, 3, 3, 3]
        b_co = get_f32("encoder.conv_out.bias")    # [96]
        w_qc = get_f32("quant_conv.weight")[:48, :, 0, 0, 0]  # [48, 96]
        b_qc = get_f32("quant_conv.bias")[:48]                # [48]
        w_eff = latents_inv_std[:, None] * w_qc               # [48, 96]
        w_out_48 = torch.einsum("oc,cithw->oithw", w_eff, w_co)  # [48, 640, 3, 3, 3]
        b_out_48 = latents_inv_std * (w_qc @ b_co + b_qc - latents_mean)  # [48]

        conv_out_w = torch.zeros(64, 640, 3, 3, 3, dtype=torch.bfloat16)
        conv_out_w[:48] = w_out_48.to(torch.bfloat16)
        conv_out_b = torch.zeros(64, dtype=torch.bfloat16)
        conv_out_b[:48] = b_out_48.to(torch.bfloat16)

    return VAE3DEncoderWeights(
        conv_in_w=conv_in_w,
        conv_in_b=conv_in_b,
        down_blocks=down_blocks,
        mid_res0=mid_res0,
        mid_attn_norm_g=mid_attn_norm_g,
        mid_attn_qkv_w=mid_attn_qkv_w,
        mid_attn_qkv_b=mid_attn_qkv_b,
        mid_attn_proj_w=mid_attn_proj_w,
        mid_attn_proj_b=mid_attn_proj_b,
        mid_res1=mid_res1,
        norm_out_g=norm_out_g,
        conv_out_w=conv_out_w,
        conv_out_b=conv_out_b,
    )


def make_vae_constants(device):
    """Build static 19-tile ``CB_CONST`` bf16 tensor for ``LVA_VAE_ENC``."""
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
        tiles[8][r, 2 * r] = 1.0          # VC_D_EV0
        tiles[9][16 + r, 2 * r] = 1.0     # VC_D_EV1
        tiles[10][r, 2 * r + 1] = 1.0     # VC_D_OD0
        tiles[11][16 + r, 2 * r + 1] = 1.0  # VC_D_OD1
    for r in range(15):
        tiles[12][r, 2 * r + 2] = 1.0     # VC_D2_A
        tiles[13][16 + r, 2 * r + 2] = 1.0  # VC_D2_B
    tiles[13][15, 0] = 1.0
    for r in range(16):
        tiles[14][r, 2 * r] = 0.25        # VC_AVG0
        tiles[14][r, 2 * r + 1] = 0.25
        tiles[15][16 + r, 2 * r] = 0.25   # VC_AVG1
        tiles[15][16 + r, 2 * r + 1] = 0.25
    tiles[16][:16, :] = 1.0               # VC_M16 (W=16)
    tiles[17][:8, :] = 1.0                # VC_M8  (W=8)
    tiles[18][:, 8:] = C.MASK_NEG         # VC_MSK8 (MidAttn 8x8)

    t = torch.stack(tiles, dim=0).reshape(VC_N * TILE, TILE).to(torch.bfloat16).contiguous()
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def build_vae_ctrl_tensor(n_frames: int, is_first: bool):
    import ttnn

    w = torch.zeros(CTRL_WORDS, dtype=torch.int32)
    w[0] = int(n_frames)
    w[1] = 1 if is_first else 0
    return ttnn.from_torch(w.reshape(1, CTRL_WORDS).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)


def _pad_mask_id(w: int) -> int:
    rem = w % TILE
    if rem == 0:
        return 0
    if rem == 16:
        return VC_M16
    if rem == 8:
        return VC_M8
    raise ValueError(f"Unsupported width remainder {rem} for W={w}")


def _conv3x3x3_assoc_cg_items(w_oithw: torch.Tensor, c_blk: int) -> List[torch.Tensor]:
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
    wt = w_tiles(w_kn)
    n_t = wt.shape[1]
    assert n_t % c_blk == 0
    n_cg = n_t // c_blk
    return [wt[:, cg * c_blk : (cg + 1) * c_blk].reshape(-1, TILE, TILE).contiguous() for cg in range(n_cg)]


class LingBotVAVAEOnDevice:
    """Packed ``LVA_VAE_ENC`` 8-bank bfp8 weights, op table, persistent causal cache, & TILE_LAYOUT scratch."""

    def __init__(
        self,
        device,
        v: VAE3DEncoderWeights,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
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
            cur_cache_tiles += B_CAMS * n_slots * h * wt * ct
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
            *, res_buf: Optional[int] = None,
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
            *, res_buf: Optional[int] = None,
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

        # ---- Build exact 82-op Streaming 3D Causal Wan2.2 VAE Encoder schedule ----
        # 1. conv_in: PIX [2, T, 64, 2t, 1t] -> B0 [2, T, 64, 2t, 5t], c_blk=1 (n_cg=5)
        emit_conv3x3x3(BUF_PIX, BUF_B0, 1, 64, 64, v.conv_in_w, v.conv_in_b, c_blk=1)

        # 2. 4 ResidualDownBlocks
        #    db0 (64x64, C=160->160): c_blk=1 (n_cg=5)
        #    db1 (32x32, C=160->320): c_blk=1 (n_cg=10)
        #    db2 (16x16, C=320->640): c1 c_blk=2 (n_cg=10), c2/r1 c_blk=1 (n_cg=20 exact 4-way!)
        #    db3 ( 8x8,  C=640->640): c_blk=1 (n_cg=20 exact 4-way!)
        cur_t_div, cur_h, cur_w = 1, 64, 64
        cur_buf = BUF_B0
        for bi, db in enumerate(v.down_blocks):
            free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
            s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
            if bi == 0:
                emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t_div, cur_h, cur_w, 1, 1)
                emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t_div, cur_h, cur_w, 1, 1)
            elif bi == 1:
                emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t_div, cur_h, cur_w, 1, 1)
                emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t_div, cur_h, cur_w, 1, 1)
            elif bi == 2:
                emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t_div, cur_h, cur_w, 2, 1)
                emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t_div, cur_h, cur_w, 1, 1)
            else:
                emit_resblock(db.resnets[0], cur_buf, s1, s2, s3, cur_t_div, cur_h, cur_w, 1, 1)
                emit_resblock(db.resnets[1], s1, s2, s3, s3, cur_t_div, cur_h, cur_w, 1, 1)

            if db.down_w is not None:
                nh, nw = cur_h // 2, cur_w // 2
                ds_cblk = 2 if db.out_dim == 640 else 1  # n_cg=5 (160) or 10 (320, 640)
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

        # 3. MidBlock at 8x8 (W_t=1), C=640 (20t), t_div=4
        free_bufs = [b for b in (BUF_B0, BUF_B1, BUF_B2, BUF_B3) if b != cur_buf]
        s1, s2, s3 = free_bufs[0], free_bufs[1], free_bufs[2]
        emit_resblock(v.mid_res0, cur_buf, s1, s2, s3, 4, 8, 8, 1, 1)
        emit_rms(s1, s2, 4, 8, 8, 640, v.mid_attn_norm_g, silu=False)
        emit_conv1x1(s2, BUF_QKV, 4, 8, 8, v.mid_attn_qkv_w, v.mid_attn_qkv_b, c_blk=6)  # 60/6 = 10 cgs
        ops.append(pad_op((OP_MID_ATTN, 0, BUF_QKV, BUF_MOUT, 0, 4, 8, 1, 20, 4, 8, 1, 20, 0, 0, 0, 0, 0, 0, 0, 0)))
        emit_conv1x1(BUF_MOUT, s2, 4, 8, 8, v.mid_attn_proj_w, v.mid_attn_proj_b, c_blk=2, res_buf=s1)
        emit_resblock(v.mid_res1, s2, s1, s3, cur_buf, 4, 8, 8, 1, 1)

        # 4. Head: norm_out + silu + folded conv_out (640 -> 48 padded to 64 = 2t, n_cg=2) -> BUF_OUT!
        emit_rms(s1, s2, 4, 8, 8, 640, v.norm_out_g, silu=True)
        emit_conv3x3x3(s2, BUF_OUT, 4, 8, 8, v.conv_out_w, v.conv_out_b, c_blk=1)

        self.n_ops = len(ops)
        assert self.n_ops <= MAX_OPS, self.n_ops

        arena_t = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w_arena = registry.register("lva_vae/w_arena", upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat8_b))
        self.vec = registry.register(
            "lva_vae/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "lva_vae/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = registry.register("lva_vae/consts", make_vae_constants(device))
        self.ctrl = registry.register(
            "lva_vae/ctrl",
            ttnn.from_torch(
                torch.zeros(1, CTRL_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
            ),
        )

        def alloc_tile(name: str, rows: int, cols: int):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
            )

        # Max F=16, B=2, H=64, W_t=2 -> 2*16*64*2 = 4096 tile-rows
        self.pix = alloc_tile("lva_vae/pix", B_CAMS * MAX_FRAMES * 64 * 2 * TILE, TILE)
        self.b0 = alloc_tile("lva_vae/b0", B_CAMS * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.b1 = alloc_tile("lva_vae/b1", B_CAMS * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.b2 = alloc_tile("lva_vae/b2", B_CAMS * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.b3 = alloc_tile("lva_vae/b3", B_CAMS * MAX_FRAMES * 64 * 2 * TILE, 5 * TILE)
        self.bqkv = alloc_tile("lva_vae/bqkv", B_CAMS * (MAX_FRAMES // 4) * 8 * TILE, 60 * TILE)
        self.bmout = alloc_tile("lva_vae/bmout", B_CAMS * (MAX_FRAMES // 4) * 8 * TILE, 20 * TILE)
        self.bout = alloc_tile("lva_vae/bout", B_CAMS * (MAX_FRAMES // 4) * 8 * TILE, 2 * TILE)
        self.cache = alloc_tile("lva_vae/cache", cur_cache_tiles * TILE, TILE)
        self.cache_tiles = cur_cache_tiles


class LingBotVAVAEEncProgram:
    """Persistent ``LVA_VAE_ENC`` ``ttnn.generic_op`` program."""

    def __init__(self, device, shared: LingBotVAVAEOnDevice, grid_x: int = 11) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.ncol = int(grid_x)
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))
        self._desc = None

    def io_tensors(self) -> List[Any]:
        sh = self.shared
        return [
            sh.pix, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, sh.bout, sh.cache,
            sh.w_arena, sh.vec, sh.consts, sh.optab, sh.ctrl,
        ]

    def program(self):
        import ttnn

        if self._desc is not None:
            return self._desc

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
        defines = [("LVA_NCOL", str(self.ncol)), ("LVAV_CONV_FID", "2")]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=VAE_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=VAE_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=VAE_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        self._desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        return self._desc

    def run(self) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(), self.program())


def preprocess_and_pack_vae_input(
    raw_frames: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    image_hflip: bool = True,
    max_frames: int = MAX_FRAMES,
) -> torch.Tensor:
    """Fast vectorized camera preprocessing + exact ``_vae_patchify(patch_size=2)`` -> ``[2*max_frames*64*2*32, 32]`` bf16.

    Exact match to ``preprocess_camera_frame`` + ``_vae_patchify(patch_size=2)`` (channel order ``(c, p_w, p_h)``).
    """
    n_f = len(raw_frames)
    assert 1 <= n_f <= max_frames, n_f

    f0 = np.asarray(raw_frames[0][0])
    arr = np.empty((2, n_f, *f0.shape), dtype=f0.dtype)
    for i, (c0, c1) in enumerate(raw_frames):
        arr[0, i] = c0
        arr[1, i] = c1
    t = torch.from_numpy(arr)  # [2, F, H, W, 3] or [2, F, 3, H, W]

    # Exact fast path for uint8 [2, F, 2*IMG_H, 2*IMG_W, 3]: bilinear(align_corners=False) 2x downsample == exact 2x2 avg!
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
        # [2, F, 64, 2_ph, 64, 2_pw, 3_c] -> [2, F, 64, 64, 3_c, 2_pw, 2_ph]
        t_p = t_f.reshape(2, n_f, 64, 2, 64, 2, 3).permute(0, 1, 2, 4, 6, 5, 3).contiguous()
        out_flat = torch.zeros(2 * max_frames * 64 * 2 * TILE, TILE, dtype=torch.bfloat16)
        used_rows = 2 * n_f * 64 * 2 * TILE
        out_flat[:used_rows, :12] = t_p.reshape(used_rows, 12)
        return out_flat

    if t.ndim == 5 and t.shape[-1] == 3:
        t = t.permute(0, 1, 4, 2, 3)  # [2, F, 3, H, W]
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
    t = (t * 2.0 - 1.0).to(torch.bfloat16)  # [2*F, 3, 128, 128] bf16

    # Exact _vae_patchify(patch_size=2): channels = (c, p_w, p_h) -> [2, F, 64, 64, 12]
    t = t.reshape(2, n_f, 3, 64, 2, 64, 2)
    t = t.permute(0, 1, 3, 5, 2, 6, 4).contiguous()  # [2, F, 64(H), 64(W), 3(c), 2(pw), 2(ph)]
    t = t.reshape(2, n_f, 64, 2, TILE, 12)           # [2, F, 64, 2(W_t), 32, 12]

    # Flatten [2*max_frames*64*2*32, 32] matching page = ((cam * n_f + f) * 64 + y) * 2 + tx!
    out_flat = torch.zeros(2 * max_frames * 64 * 2 * TILE, TILE, dtype=torch.bfloat16)
    used_rows = 2 * n_f * 64 * 2 * TILE
    out_flat[:used_rows, :12] = t.reshape(used_rows, 12)
    return out_flat.contiguous()


def unpack_vae_output(raw_out_bf16: torch.Tensor, t_lat: int) -> torch.Tensor:
    """Convert ``BUF_OUT`` ``[2*4*8*32, 64]`` bf16 -> ``[1, 48, t_lat, 8, 16]`` fp32."""
    used_rows = 2 * t_lat * 8 * TILE
    x = raw_out_bf16[:used_rows, :48].float()  # [2*t_lat*8*32, 48]
    x = x.reshape(2, t_lat, 8, TILE, 48)[:, :, :, :8, :]  # [2, t_lat, 8(H), 8(W), 48(C)]
    x = x.permute(0, 4, 1, 2, 3).contiguous()             # [2, 48, t_lat, 8, 8]
    return torch.cat([x[0:1], x[1:2]], dim=-1).contiguous()  # [1, 48, t_lat, 8, 16]
