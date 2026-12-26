"""EO-1 (`lerobot/eo1-base`) architecture constants, Compiled vs Runtime presets, and exact preprocessing.

Matches unmodified LeRobot v0.7.1 ``EO1Policy`` on ``lerobot/eo1-base`` (lossless conversion of
``IPEC-COMMUNITY/EO-1-3B`` — 3.8B unified Qwen2.5-VL-3B + 2-layer MLP Flow-Matching VLA):
  - Stage 1 (``EO1_VISION``): Folded PatchEmbed (588->608 -> 1280, exact uint8->bf16) + 32L Qwen2.5-VL ViT
    (2 cameras x 16 row tiles = 32 row tiles = 8 bands x 4 rows/band, H=1280, 16 heads, HD=80->96 A|B|C 2D RoPE,
    28 window-attn blocks + 4 per-camera full-attn blocks {7,15,23,31}, SwiGLU 3420->3520) + 2x2 Merger
    (ln_q, 5120 -> exact erf GELU -> 5120 -> 2048 RM [257, 2048], with row 256 reserved for state_proj!).
  - Stage 2 (``EO1_PREFIX``): Direct Token + Vision + State scatter-embed + 36L Qwen2.5-VL-3B causal prefill
    (H=2048, I=11008->11264, H_Q=16, H_KV=2, HD=128, 50/50 West/East exact 150.0 pages/bank 8-bank bfp8 arena,
    mRoPE + exact fp64 DC-shifted k_bias tables D_l) -> 36 compact bf16 (K_all, V_all) caches.
  - Stage 3 (``EO1_DENOISE_LOOP``): Zero-global-barrier persistent multi-step (N=1..16 via 64B DRAM ctrl_buf,
    zero trace recapture!) 36L Qwen2.5-VL-3B flow-matching action denoising loop (chunk_size=16 -> RT=1 tile,
    SHARING the exact same 3.01 GB 36L 8-bank bfp8 backbone arena with Stage 2 via continuous depth-4 trid
    streaming!) + folded action_in_proj/time_mlp + folded final_norm/action_out_proj + exact fp32 Euler update
    (NOISE_AT_ONE: t = 1 -> 0, dt = -1/N, x_t <- x_t + dt * v_t).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ Default Hugging Face repo
DEFAULT_REPO = "lerobot/eo1-base"

# ------------------------------------------------------------------ Stage 1: Qwen2.5-VL-3B ViT (32L + 2x2 Merger)
V_DEPTH = 32
V_HIDDEN = 1280
V_D = V_HIDDEN // TILE  # 40
V_HEADS = 16
V_HD_RAW = 80
V_HD_PAD = 96
V_HD = V_HD_PAD // TILE  # 3
V_DCTX = V_HEADS * V_HD  # 48 (1536)
V_NQKV = 3 * V_DCTX  # 144 (4608)
V_MLP_RAW = 3420
V_MLP_PAD = 3520  # 110 tiles = 11 cols * 10 tiles/col
V_I = V_MLP_PAD // TILE  # 110
V_PATCH = 14
V_TEMPORAL_PATCH = 2
V_MERGE = 2
V_WINDOW = 112
V_FULLATT_BLOCKS = (7, 15, 23, 31)
V_FULLATT_MASK = sum(1 << b for b in V_FULLATT_BLOCKS)
V_OUT_HIDDEN = 2048
V_OUT_D = V_OUT_HIDDEN // TILE  # 64
V_MERG_IN = V_HIDDEN * (V_MERGE ** 2)  # 5120
V_MERG_D = V_MERG_IN // TILE  # 160
V_ROPE_THETA = 10000.0
V_NORM_EPS = 1e-6
V_Q_SCALE = 1.0 / math.sqrt(float(V_HD_RAW))

V_KP_RAW = 3 * V_PATCH * V_PATCH  # 588 (folded temporal_patch=2)
V_KP = 19  # 588 padded to 608 = 19 tiles

# Dynamic multi-resolution 2-camera Vision capacity:
# image_max_pixels = 100352 = 128 * 28 * 28 -> <= 512 patches (16 tiles) and <= 128 merged tokens (4 tiles) per cam!
NUM_CAMERAS = 2
V_M_PER_CAM = 16  # 512 patches/cam
V_M = NUM_CAMERAS * V_M_PER_CAM  # 32 row tiles = 1024 rows = 8 bands x 4 rows/band
V_NB = 8
V_RPB = 4
V_MERG_PER_CAM = V_M_PER_CAM // (V_MERGE ** 2)  # 4 row tiles = 128 merged tokens/cam
V_M_MERG = NUM_CAMERAS * V_MERG_PER_CAM  # 8 row tiles = 256 merged rows
V_IMG_OUT_ROWS = V_M_MERG * TILE + 1  # 257 rows: 0..127 cam0, 128..255 cam1, 256 state_proj!
STATE_EMBED_ROW = V_M_MERG * TILE  # 256

# ------------------------------------------------------------------ Stage 2 & 3: Shared 36L Qwen2.5-VL-3B Backbone
L_DEPTH = 36
L_HIDDEN = 2048
L_D = L_HIDDEN // TILE  # 64 (= 32 pairs of ct=2)
L_DP = L_D // 2  # 32 pairs
L_HQ = 16
L_HKV = 2
L_GQA = L_HQ // L_HKV  # 8
L_HD_RAW = 128
L_HD = L_HD_RAW // TILE  # 4
L_NQ = L_HQ * L_HD  # 64
L_NKV = L_HKV * L_HD  # 8
L_NQKV = L_NQ + 2 * L_NKV  # 80 (= 20 head-quads of ct=4)
L_NQKV_Q = L_NQKV // 4  # 20
L_MLP_RAW = 11008
L_MLP_PAD = 11264  # 352 tiles = 11 * 32 = 16 * 22 = 32 * 11
L_I = L_MLP_PAD // TILE  # 352
L_GU_Q = L_I // 2  # 176 quads of ct=4 ([up(2q), gate(2q), up(2q+1), gate(2q+1)])
L_VOCAB = 151936
L_ROPE_THETA = 1_000_000.0
L_MROPE_SECTION = (16, 24, 24)
L_NORM_EPS = 1e-6
L_Q_SCALE = 1.0 / math.sqrt(float(L_HD_RAW))

# ------------------------------------------------------------------ Flow-Matching Action Head
CHUNK_SIZE = 16
N_ACTION_STEPS = 16
MAX_STATE_DIM = 32
MAX_ACTION_DIM = 32
DEFAULT_ENV_ACTION_DIM = 7
DEFAULT_NUM_STEPS = 10
MAX_NUM_STEPS = 16
MIN_PERIOD = 4e-3
MAX_PERIOD = 4.0

# ------------------------------------------------------------------ Preprocessing & Token IDs
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
RESCALE_FACTOR = 0.00392156862745098
IMAGE_MIN_PIXELS = 64 * 28 * 28  # 50176
IMAGE_MAX_PIXELS = 128 * 28 * 28  # 100352

SYSTEM_MESSAGE = "You are a helpful physical assistant."
IMAGE_TOKEN_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653
PAD_TOKEN_ID = 151643
ACTION_START_TOKEN = "<|action_start|>"
DEFAULT_ACTION_TOKEN = "<|action_pad|>"
ACTION_END_TOKEN = "<|action_end|>"
STATE_START_TOKEN = "<|state_start|>"
DEFAULT_STATE_TOKEN = "<|state_pad|>"
STATE_END_TOKEN = "<|state_end|>"
TASK_VLA_TOKEN = "<|vla|>"
EO1_SPECIAL_TOKENS = [
    ACTION_START_TOKEN,
    DEFAULT_ACTION_TOKEN,
    ACTION_END_TOKEN,
    STATE_START_TOKEN,
    DEFAULT_STATE_TOKEN,
    STATE_END_TOKEN,
    TASK_VLA_TOKEN,
]
IMG_SENTINEL_BIT = 0x80000000

# Supported compiled prompt buckets (prefix length up to act_start, multiple of 32):
#   256 (PT=8):  NB=8, RPB=1 (88 compute cores! Covers 2x 256x256 cams [162 img tok] + up to 94 text/state tokens!)
#   384 (PT=12): NB=6, RPB=2 (66 compute cores! Covers 2x max-res cams [256 img tok] + 128 text tokens!)
#   512 (PT=16): NB=8, RPB=2 (88 compute cores! Covers 2x max-res cams + 256 text tokens!)
SUPPORTED_PROMPT_BUCKETS = (256, 384, 512)
SUPPORTED_ACTION_BUCKETS = (32,)


@dataclass(frozen=True)
class EO1CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        return int(self.prompt_bucket)

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE  # 8, 12, or 16

    @property
    def rpb_lm(self) -> int:
        return 1 if self.pt <= 8 else 2

    @property
    def nb_lm(self) -> int:
        return (self.pt + self.rpb_lm - 1) // self.rpb_lm  # 8 for PT=8, 6 for PT=12, 8 for PT=16


def make_preset(
    *,
    num_cameras: int = NUM_CAMERAS,
    prompt_bucket: int = 256,
    action_row_bucket: int = 32,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 3,
    att_fidelity: int = 3,
) -> EO1CompiledPreset:
    if num_cameras != NUM_CAMERAS:
        raise ValueError(f"EO1 compiled vision expects num_cameras={NUM_CAMERAS}, got {num_cameras}")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return EO1CompiledPreset(
        name=f"c{num_cameras}_b{prompt_bucket}_s{action_row_bucket}",
        grid_x=int(grid_x),
        grid_y=int(grid_y),
        num_cameras=int(num_cameras),
        prompt_bucket=int(prompt_bucket),
        action_row_bucket=int(action_row_bucket),
        mm_fidelity=int(mm_fidelity),
        att_fidelity=int(att_fidelity),
    )


@dataclass
class EO1RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via fixed-address DRAM buffers (zero trace recapture)."""

    num_steps: int = DEFAULT_NUM_STEPS
    dt: float = -1.0 / float(DEFAULT_NUM_STEPS)
    prompt_bucket: int = 256
    seed: Optional[int] = 0


def choose_bucket(n_tokens: int, buckets: Sequence[int] = SUPPORTED_PROMPT_BUCKETS) -> int:
    for b in buckets:
        if n_tokens <= b:
            return int(b)
    raise ValueError(f"Prefix length {n_tokens} exceeds largest bucket {buckets[-1]}")


# ------------------------------------------------------------------ Exact Vision Resize & Dynamic Geometry
def smart_resize(
    height: int,
    width: int,
    factor: int = V_PATCH * V_MERGE,
    min_pixels: int = IMAGE_MIN_PIXELS,
    max_pixels: int = IMAGE_MAX_PIXELS,
) -> Tuple[int, int]:
    """Exact match to ``transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize``."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be < 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height / beta / factor) * factor
        w_bar = math.ceil(width / beta / factor) * factor
    return int(h_bar), int(w_bar)


@lru_cache(maxsize=16)
def build_single_cam_vision_geometry(grid_h: int, grid_w: int) -> Dict[str, Any]:
    """Exact Qwen2.5-VL single-camera window index, masks, & A|B|C 2D RoPE padded into 16 row tiles."""
    assert grid_h % V_MERGE == 0 and grid_w % V_MERGE == 0
    n_patch = grid_h * grid_w
    assert n_patch <= V_M_PER_CAM * TILE, (grid_h, grid_w, n_patch)
    mgh, mgw = grid_h // V_MERGE, grid_w // V_MERGE
    n_merged = mgh * mgw
    win = V_WINDOW // V_MERGE // V_PATCH  # 4

    idx = torch.arange(n_merged).reshape(1, mgh, mgw)
    pad_h = win - mgh % win
    pad_w = win - mgw % win
    nh, nw = (mgh + pad_h) // win, (mgw + pad_w) // win
    ip = F.pad(idx, (0, pad_w, 0, pad_h), "constant", -100)
    ip = ip.reshape(1, nh, win, nw, win).permute(0, 1, 3, 2, 4).reshape(1, nh * nw, win, win)
    seqlens = (ip != -100).sum([2, 3]).reshape(-1)
    ip_flat = ip.reshape(-1)
    window_index = ip_flat[ip_flat != -100]  # [n_merged]
    cu_raw = [0] + (seqlens.cumsum(0) * (V_MERGE ** 2)).tolist()
    cu_window = [cu_raw[0]]
    for c in cu_raw[1:]:
        if c != cu_window[-1]:
            cu_window.append(c)

    unit = V_MERGE ** 2  # 4
    patch_perm = (window_index[:, None] * unit + torch.arange(unit)[None]).reshape(-1)  # [n_patch]
    reverse = torch.argsort(window_index)  # [n_merged]: raster -> window_merged

    # Window IDs per query/key row inside [0 .. 511]
    nw_real = len(cu_window) - 1
    rows_cap = V_M_PER_CAM * TILE  # 512
    wq = torch.empty(rows_cap, dtype=torch.long)
    for i, (a, b) in enumerate(zip(cu_window[:-1], cu_window[1:])):
        wq[a:b] = i
    wk = wq.clone()
    # Pad query rows attend the LAST window (nw_real - 1) so partial tile & pad tiles stay contiguous!
    wq[n_patch:] = nw_real - 1
    # Pad key rows are masked for all queries
    wk[n_patch:] = -1

    # Per query-tile window spans [k0, k1) (camera-local 0..15) and mask tiles
    q_spans: List[Tuple[int, int]] = []
    mask_tiles: List[torch.Tensor] = []
    q_mask_base: List[int] = []
    last_lo, last_hi = cu_window[-2], cu_window[-1]
    last_k0, last_k1 = last_lo // TILE, (last_hi + TILE - 1) // TILE
    for m in range(V_M_PER_CAM):
        if m * TILE >= n_patch:
            k0, k1 = last_k0, last_k1
        else:
            ws = sorted(set(int(w) for w in wq[m * TILE : (m + 1) * TILE]))
            lo = min(cu_window[w] for w in ws)
            hi = max(cu_window[w + 1] for w in ws)
            k0, k1 = lo // TILE, (hi + TILE - 1) // TILE
        assert k1 - k0 <= 5, (grid_h, grid_w, m, k0, k1)
        q_spans.append((k0, k1))
        q_mask_base.append(len(mask_tiles))
        for j in range(k0, k1):
            a = wq[m * TILE : (m + 1) * TILE][:, None]
            b = wk[j * TILE : (j + 1) * TILE][None, :]
            mask_tiles.append(torch.where(a == b, 0.0, -1e4))

    # Full-attention key mask tiles [16, 32, 32]: 0.0 on valid keys < n_patch, -1e4 on pad keys >= n_patch
    fmask_list: List[torch.Tensor] = []
    for kt in range(V_M_PER_CAM):
        kidx = torch.arange(kt * TILE, (kt + 1) * TILE)
        valid_k = (kidx < n_patch)[None, :].expand(TILE, TILE)
        fmask_list.append(torch.where(valid_k, 0.0, -1e4))
    full_masks = torch.stack(fmask_list, dim=0).to(torch.bfloat16).contiguous()  # [16, 32, 32]

    # Exact A|B|C 2D ViT RoPE [16, 5, 32, 32] bf16: [cos_ab, -sin_ab, +sin_ab, cos_c, sin_c_signed]
    hpos = torch.arange(grid_h).unsqueeze(1).expand(-1, grid_w)
    hpos = hpos.reshape(mgh, V_MERGE, mgw, V_MERGE).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(grid_w).unsqueeze(0).expand(grid_h, -1)
    wpos = wpos.reshape(mgh, V_MERGE, mgw, V_MERGE).permute(0, 2, 1, 3).flatten()
    pos_ids = torch.stack([hpos, wpos], dim=-1)  # [n_patch, 2]
    half = V_HD_RAW // 2  # 40
    inv_freq = 1.0 / (V_ROPE_THETA ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    full_ang = torch.outer(torch.arange(max(grid_h, grid_w), dtype=torch.float32), inv_freq)
    rot_raster = full_ang[pos_ids].flatten(1)  # [n_patch, 40]
    rot_win = rot_raster.reshape(n_merged, unit, half)[window_index].reshape(n_patch, half)

    cos_ab = torch.zeros(rows_cap, TILE, dtype=torch.float32)
    sin_ab = torch.zeros(rows_cap, TILE, dtype=torch.float32)
    cos_c = torch.zeros(rows_cap, TILE, dtype=torch.float32)
    sin_c_s = torch.zeros(rows_cap, TILE, dtype=torch.float32)
    c40, s40 = rot_win.cos(), rot_win.sin()
    cos_ab[:n_patch] = c40[:, :32]
    sin_ab[:n_patch] = s40[:, :32]
    cos_c[:n_patch, 0:8] = c40[:, 32:40]
    cos_c[:n_patch, 8:16] = c40[:, 32:40]
    sin_c_s[:n_patch, 0:8] = -s40[:, 32:40]
    sin_c_s[:n_patch, 8:16] = s40[:, 32:40]
    rope_5 = torch.stack(
        [
            cos_ab.reshape(V_M_PER_CAM, TILE, TILE),
            (-sin_ab).reshape(V_M_PER_CAM, TILE, TILE),
            sin_ab.reshape(V_M_PER_CAM, TILE, TILE),
            cos_c.reshape(V_M_PER_CAM, TILE, TILE),
            sin_c_s.reshape(V_M_PER_CAM, TILE, TILE),
        ],
        dim=1,
    ).to(torch.bfloat16).contiguous()  # [16, 5, 32, 32]

    return {
        "grid_h": grid_h,
        "grid_w": grid_w,
        "n_patch": n_patch,
        "n_merged": n_merged,
        "window_index": window_index,
        "patch_perm": patch_perm,
        "reverse": reverse,
        "q_spans": q_spans,
        "q_mask_base": q_mask_base,
        "win_masks": torch.stack(mask_tiles, dim=0).to(torch.bfloat16).contiguous(),
        "full_masks": full_masks,
        "rope_5": rope_5,
    }


@lru_cache(maxsize=16)
def build_two_cam_vision_tables(
    gh0: int, gw0: int, gh1: int, gw1: int
) -> Dict[str, Any]:
    """Pack Stage 1 dynamic Vision tables for 2 cameras into fixed-size device-ready buffers.

    Returns:
      - ``rope_packed``: ``[32 * 5 * 32, 32]`` bf16 TILE
      - ``win_masks_packed``: ``[160 * 32, 32]`` bf16 TILE (zero-padded fixed capacity = 32 * 5 = 160 tiles!)
      - ``full_masks_packed``: ``[32 * 32, 32]`` bf16 TILE (cam 0: 0..15, cam 1: 16..31)
      - ``att_meta_i32``: ``[4, 16]`` int32 RM (per group grp in 0..3: [wk0, wk1, qsp[0..7], ...])
      - ``cam0``, ``cam1``: single-camera geometry dicts
    """
    g0 = build_single_cam_vision_geometry(gh0, gw0)
    g1 = build_single_cam_vision_geometry(gh1, gw1)

    rope_packed = torch.cat([g0["rope_5"], g1["rope_5"]], dim=0).reshape(V_M * 5 * TILE, TILE).contiguous()
    full_masks_packed = torch.cat([g0["full_masks"], g1["full_masks"]], dim=0).reshape(V_M * TILE, TILE).contiguous()

    # Concatenate window masks into fixed-size [160, 32, 32] buffer
    wm0 = g0["win_masks"]
    wm1 = g1["win_masks"]
    off1 = wm0.shape[0]
    win_buf = torch.zeros(V_M * 5, TILE, TILE, dtype=torch.bfloat16)
    win_buf[:off1] = wm0
    win_buf[off1 : off1 + wm1.shape[0]] = wm1

    # 4 attention groups (grp 0,1 = cam 0 rows 0..7, 8..15; grp 2,3 = cam 1 rows 16..23, 24..31)
    att_meta = torch.zeros(4, 16, dtype=torch.int32)
    for grp in range(4):
        cam = grp >> 1
        g = g0 if cam == 0 else g1
        cam_k0 = cam * V_M_PER_CAM
        m_off = 0 if cam == 0 else off1
        rq0 = (grp & 1) * 8
        spans = g["q_spans"][rq0 : rq0 + 8]
        mbases = g["q_mask_base"][rq0 : rq0 + 8]
        wk0 = cam_k0 + min(a for a, _ in spans)
        wk1 = cam_k0 + max(b for _, b in spans)
        att_meta[grp, 0] = wk0
        att_meta[grp, 1] = wk1
        for rq in range(8):
            k0 = cam_k0 + spans[rq][0]
            k1 = cam_k0 + spans[rq][1]
            mb = m_off + mbases[rq]
            packed = (k0 & 0xFF) | ((k1 & 0xFF) << 8) | ((mb & 0xFFFF) << 16)
            att_meta[grp, 2 + rq] = np.int32(np.uint32(packed))

    return {
        "rope_packed": rope_packed,
        "win_masks_packed": win_buf.reshape(-1, TILE).contiguous(),
        "full_masks_packed": full_masks_packed,
        "att_meta_i32": att_meta.contiguous(),
        "cam0": g0,
        "cam1": g1,
    }


def make_vision_abc_perm_and_prope() -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(abc_perm [80], p_rope [32, 32] fp32)`` for Qwen2.5-VL ViT A|B|C 2D RoPE."""
    abc_perm = torch.cat([torch.arange(0, 32), torch.arange(40, 72), torch.arange(32, 40), torch.arange(72, 80)])
    p_rope = torch.zeros(TILE, TILE, dtype=torch.float32)
    for j in range(8):
        p_rope[8 + j, j] = 1.0
        p_rope[j, 8 + j] = 1.0
    return abc_perm, p_rope


# ------------------------------------------------------------------ Exact Qwen2.5-VL-3B mRoPE & k_bias D_l Tables
def compute_eo1_mrope_positions(
    input_ids: Sequence[int],
    grid_thw: Sequence[Tuple[int, int, int]],
) -> torch.Tensor:
    """Exact match to ``Qwen2_5_VLModel.get_rope_index`` for 1 sample -> ``[3, seq_len]`` int64."""
    mm_types = [1 if int(tid) == IMAGE_TOKEN_ID else 0 for tid in input_ids]
    seq_len = len(input_ids)
    pos_list: List[torch.Tensor] = []
    img_iter = iter(grid_thw)
    cur_pos = 0
    i = 0
    while i < seq_len:
        mt = mm_types[i]
        j = i + 1
        while j < seq_len and mm_types[j] == mt:
            j += 1
        if mt == 0:
            tlen = j - i
            pos_list.append(torch.arange(tlen, dtype=torch.int64).view(1, -1).expand(3, -1) + cur_pos)
            cur_pos += tlen
        else:
            gt, gh, gw = next(img_iter)
            mgh, mgw = int(gh) // V_MERGE, int(gw) // V_MERGE
            assert j - i == int(gt) * mgh * mgw, (j - i, gt, mgh, mgw)
            t_idx = torch.zeros(mgh * mgw, dtype=torch.int64)
            h_idx = torch.arange(mgh, dtype=torch.int64).view(-1, 1).expand(mgh, mgw).flatten()
            w_idx = torch.arange(mgw, dtype=torch.int64).view(1, -1).expand(mgh, mgw).flatten()
            pos_list.append(torch.stack([t_idx, h_idx, w_idx], dim=0) + cur_pos)
            cur_pos += max(mgh, mgw)
        i = j
    return torch.cat(pos_list, dim=1)  # [3, seq_len]


def mrope_cos_sin_signed(pos_3_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact fp32 ``(cos_full, sin_signed)`` of shape ``[L, 128]`` matching Qwen2.5-VL mRoPE."""
    inv_freq = 1.0 / (L_ROPE_THETA ** (torch.arange(0, L_HD_RAW, 2, dtype=torch.int64).float() / float(L_HD_RAW)))
    freqs = pos_3_l.float()[:, :, None] * inv_freq[None, None, :]  # [3, L, 64]
    emb = torch.cat([freqs, freqs], dim=-1)  # [3, L, 128]
    c_raw, s_raw = emb.cos(), emb.sin()
    sec = list(L_MROPE_SECTION) * 2
    cos_full = torch.cat([m[i % 3] for i, m in enumerate(c_raw.split(sec, dim=-1))], dim=-1)
    sin_raw = torch.cat([m[i % 3] for i, m in enumerate(s_raw.split(sec, dim=-1))], dim=-1)
    sin_signed = torch.cat([-sin_raw[:, :64], sin_raw[:, 64:]], dim=-1)
    return cos_full.contiguous(), sin_signed.contiguous()


def build_lm_prefix_and_act_rope_ktab(
    pos_3_full: torch.Tensor,
    prefix_len: int,
    bucket: int,
    k_biases_36_2_128: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Build exact per-request prefix & action mRoPE + shared-mu DC-shifted k_bias tables!

    Because Qwen2.5-VL-3B ``k_proj.bias`` reaches ``~92.5``, we compute ``T_l = RoPE(b_k)`` in fp64,
    compute ONE shared DC offset ``mu_l = mean_{t < prefix_len}(T_l[t])`` per ``(layer, kv_head)``, and
    subtract the **exact same** ``mu_l`` from BOTH ``D_prefix = T_prefix - mu_l`` AND ``D_act = T_act - mu_l``!
    Softmax is mathematically invariant to subtracting ``mu_l`` across ALL keys ``[prefix | action]``,
    eliminating DC precision loss across all 36 layers x N Euler steps!
    """
    pt = bucket // TILE
    # 1. Prefix positions padded to bucket [3, bucket]
    pos_pref = torch.zeros(3, bucket, dtype=torch.int64)
    pos_pref[:, :prefix_len] = pos_3_full[:, :prefix_len]
    cos_p, sin_p = mrope_cos_sin_signed(pos_pref)  # [bucket, 128] fp32

    # Pack prefix RoPE: page r*8 + {cos(0..3), sin_signed(4..7)} -> [PT * 8 * 32, 32] bf16
    cp_t = cos_p.reshape(pt, TILE, L_HD, TILE).permute(0, 2, 1, 3)
    sp_t = sin_p.reshape(pt, TILE, L_HD, TILE).permute(0, 2, 1, 3)
    pref_rope_bf16 = torch.cat([cp_t, sp_t], dim=1).reshape(pt * 8 * TILE, TILE).to(torch.bfloat16).contiguous()

    # 2. Action positions [3, 32] (rows 0..15 = action chunk, 16..31 = 0)
    pos_act = torch.zeros(3, TILE, dtype=torch.int64)
    pos_act[:, :CHUNK_SIZE] = pos_3_full[:, prefix_len : prefix_len + CHUNK_SIZE]
    cos_a, sin_a = mrope_cos_sin_signed(pos_act)  # [32, 128] fp32
    ca_t = cos_a.reshape(1, TILE, L_HD, TILE).permute(0, 2, 1, 3)
    sa_t = sin_a.reshape(1, TILE, L_HD, TILE).permute(0, 2, 1, 3)
    act_rope_bf16 = torch.cat([ca_t, sa_t], dim=1).reshape(8 * TILE, TILE).to(torch.bfloat16).contiguous()

    # 3. Exact fp64 RoPE'd k_bias tables D_prefix [36, 2, PT, 4, 32, 32] & D_act [36, 2, 4, 32, 32]
    #    Vectorized over all 36 layers x 2 KV heads in ~0.8 ms!
    kb = k_biases_36_2_128.double()  # [36, 2, 128]
    kb_sw = torch.cat([kb[..., 64:], kb[..., :64]], dim=-1)  # [36, 2, 128]
    cp64, sp64 = cos_p.double(), sin_p.double()  # [bucket, 128]
    ca64, sa64 = cos_a.double(), sin_a.double()  # [32, 128]

    # T_pref: [36, 2, bucket, 128]
    T_pref = kb[:, :, None, :] * cp64[None, None, :, :] + kb_sw[:, :, None, :] * sp64[None, None, :, :]
    mu = T_pref[:, :, :prefix_len, :].mean(dim=2, keepdim=True)  # [36, 2, 1, 128]
    D_pref = (T_pref - mu).to(torch.bfloat16)  # [36, 2, bucket, 128]
    D_pref_tiles = (
        D_pref.reshape(L_DEPTH, L_HKV, pt, TILE, L_HD, TILE)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .reshape(-1, TILE)
    )  # [36 * 2 * PT * 4 * 32, 32]

    # T_act: [36, 2, 32, 128]
    T_act = kb[:, :, None, :] * ca64[None, None, :, :] + kb_sw[:, :, None, :] * sa64[None, None, :, :]
    D_act = (T_act - mu).to(torch.bfloat16)  # [36, 2, 32, 128]
    D_act_tiles = (
        D_act.reshape(L_DEPTH, L_HKV, TILE, L_HD, TILE)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(-1, TILE)
    )  # [36 * 2 * 4 * 32, 32]

    # 4. Denoise combined key mask [32, (PT + 1) * 32] bf16:
    #    tiles 0..PT-1: prefix validity mask (0.0 on valid < prefix_len, -1e4 on pad)
    #    tile PT:       CAUSAL action mask (j <= i for i, j < 16 -> 0.0, else -1e4; pad rows i >= 16 attend j = 0)
    nkt = pt + 1
    den_mask = torch.full((TILE, nkt * TILE), -1e4, dtype=torch.float32)
    den_mask[:, :prefix_len] = 0.0
    for i in range(CHUNK_SIZE):
        den_mask[i, pt * TILE : pt * TILE + i + 1] = 0.0
    den_mask[CHUNK_SIZE:, pt * TILE] = 0.0  # pad query rows attend valid key -> 0 NaNs!
    den_mask_bf16 = den_mask.to(torch.bfloat16).contiguous()

    return {
        "pref_rope": pref_rope_bf16,
        "act_rope": act_rope_bf16,
        "pref_ktab": D_pref_tiles,
        "act_ktab": D_act_tiles,
        "den_mask": den_mask_bf16,
        "mu_f32": mu.squeeze(2).float().contiguous(),  # [36, 2, 128] (for verifying K_exact = K_cache + mu)
    }


def create_sinusoidal_time_embedding(
    t: float,
    dimension: int = L_HIDDEN,
    min_period: float = MIN_PERIOD,
    max_period: float = MAX_PERIOD,
) -> torch.Tensor:
    """Exact fp64 match to ``lerobot.policies.common.vla_utils.create_sinusoidal_pos_embedding``."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = (1.0 / period) * (2.0 * math.pi)
    sin_input = float(t) * scaling_factor
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)  # [dimension] fp64


# ------------------------------------------------------------------ Fast Exact EO-1 Host Preprocessor
class EO1Preprocessor:
    """Fast, exact host preprocessor matching unmodified LeRobot v0.7.1 ``EO1Policy`` bit-for-bit."""

    def __init__(
        self,
        *,
        tokenizer_dir: str | Path,
        state_proj_w: torch.Tensor,
        state_proj_b: torch.Tensor,
        k_biases_36_2_128: torch.Tensor,
        env_action_dim: int = DEFAULT_ENV_ACTION_DIM,
        image_min_pixels: int = IMAGE_MIN_PIXELS,
        image_max_pixels: int = IMAGE_MAX_PIXELS,
    ) -> None:
        from tokenizers import Tokenizer

        self.tokenizer_dir = str(tokenizer_dir)
        self._tok = Tokenizer.from_file(os.path.join(self.tokenizer_dir, "tokenizer.json"))
        self._tok.add_special_tokens(EO1_SPECIAL_TOKENS)
        self.state_token_id = int(self._tok.token_to_id(DEFAULT_STATE_TOKEN))
        self.action_token_id = int(self._tok.token_to_id(DEFAULT_ACTION_TOKEN))
        self.state_proj_w = state_proj_w.float().contiguous()  # [2048, 32]
        self.state_proj_b = state_proj_b.float().contiguous()  # [2048]
        self.k_biases = k_biases_36_2_128.float().contiguous()  # [36, 2, 128]
        self.env_action_dim = int(env_action_dim)
        self.image_min_pixels = int(image_min_pixels)
        self.image_max_pixels = int(image_max_pixels)

        # Reusable host staging buffers
        self._pix_buf = torch.zeros(V_M * TILE, V_KP * TILE, dtype=torch.bfloat16)
        self._tok_cache: Dict[Tuple[str, int, int], List[int]] = {}
        self._rope_cache: Dict[Tuple[int, int, int, int, int, int], Dict[str, torch.Tensor]] = {}

    def preprocess_images(
        self, images: Sequence[np.ndarray | torch.Tensor]
    ) -> Tuple[torch.Tensor, Tuple[Tuple[int, int, int], Tuple[int, int, int]], Dict[str, Any]]:
        """2 RGB images -> ``(pix_bf16 [1024, 608], image_grid_thw, vision_tables)``.

        Uses exact PIL ``BICUBIC`` resize matching ``Qwen2VLImageProcessor`` to ``2e-7`` and packs raw
        uint8 ``0..255`` values directly into exact bf16 (rescale/mean/std folded in fp64 into PatchEmbed!).
        """
        if len(images) != NUM_CAMERAS:
            raise ValueError(f"Expected {NUM_CAMERAS} camera images, got {len(images)}")

        arrs: List[np.ndarray] = []
        grids: List[Tuple[int, int, int]] = []
        for img in images:
            if isinstance(img, torch.Tensor):
                t = img.detach().cpu()
                if t.ndim == 4:
                    t = t[0]
                if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
                    t = t.permute(1, 2, 0)
                if t.dtype != torch.uint8:
                    tf = t.float()
                    if tf.numel() > 0 and float(tf.max()) <= 1.0:
                        tf = tf.clamp(0.0, 1.0) * 255.0
                    t = tf.round().clamp(0.0, 255.0).to(torch.uint8)
                arr = np.ascontiguousarray(t.numpy())
            else:
                arr = np.ascontiguousarray(img)
                if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                    arr = np.ascontiguousarray(arr.transpose(1, 2, 0))
                if arr.dtype != np.uint8:
                    af = arr.astype(np.float32)
                    if af.size > 0 and float(af.max()) <= 1.0:
                        af = np.clip(af, 0.0, 1.0) * 255.0
                    arr = np.clip(np.round(af), 0.0, 255.0).astype(np.uint8)
            h, w, c = arr.shape
            if c != 3:
                raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
            rh, rw = smart_resize(h, w, min_pixels=self.image_min_pixels, max_pixels=self.image_max_pixels)
            if (h, w) != (rh, rw):
                arr = np.array(Image.fromarray(arr).resize((rw, rh), resample=Image.Resampling.BICUBIC), dtype=np.uint8, copy=True)
            else:
                arr = np.array(arr, dtype=np.uint8, copy=True)
            arrs.append(arr)
            grids.append((1, rh // V_PATCH, rw // V_PATCH))

        vtables = build_two_cam_vision_tables(grids[0][1], grids[0][2], grids[1][1], grids[1][2])
        self._pix_buf.zero_()
        for cam, (arr, (_, gh, gw)) in enumerate(zip(arrs, grids)):
            g = vtables[f"cam{cam}"]
            # [rh, rw, 3] -> [3, gh//2, 2, 14, gw//2, 2, 14] -> [n_patch, 588] in raster 2x2-merged order
            x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, rh, rw] uint8
            p = (
                x.view(3, gh // V_MERGE, V_MERGE, V_PATCH, gw // V_MERGE, V_MERGE, V_PATCH)
                .permute(1, 4, 2, 5, 0, 3, 6)
                .reshape(g["n_patch"], V_KP_RAW)
            )
            r0 = cam * V_M_PER_CAM * TILE
            self._pix_buf[r0 : r0 + g["n_patch"], :V_KP_RAW].copy_(
                p.index_select(0, g["patch_perm"]).to(torch.bfloat16)
            )

        return self._pix_buf, (grids[0], grids[1]), vtables

    def project_state_bf16(self, state: Optional[Sequence[float] | np.ndarray | torch.Tensor]) -> torch.Tensor:
        """Exact fp32 ``state_proj(pad_vector(state, 32))`` -> ``[1, 2048]`` bf16 RM row."""
        s = torch.zeros(MAX_STATE_DIM, dtype=torch.float32)
        if state is not None:
            if isinstance(state, torch.Tensor):
                st = state.detach().float().cpu().reshape(-1)
            else:
                st = torch.from_numpy(np.asarray(state, dtype=np.float32).reshape(-1))
            n = min(st.numel(), MAX_STATE_DIM)
            s[:n] = st[:n]
        emb = F.linear(s.unsqueeze(0), self.state_proj_w, self.state_proj_b)  # [1, 2048] fp32
        return emb.to(torch.bfloat16).contiguous()

    def tokenize_prompt(
        self,
        instruction: str,
        n_merged_0: int,
        n_merged_1: int,
    ) -> List[int]:
        """Exact match to ``EO1PrepareModelMessagesStep`` + ``EO1QwenProcessorStep`` rollout prompt."""
        key = (str(instruction), int(n_merged_0), int(n_merged_1))
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached
        full_prompt = (
            f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
            f"<|im_start|>user\n"
            f"<|vision_start|>{'<|image_pad|>' * n_merged_0}<|vision_end|>"
            f"<|vision_start|>{'<|image_pad|>' * n_merged_1}<|vision_end|>"
            f"{STATE_START_TOKEN}{DEFAULT_STATE_TOKEN}{STATE_END_TOKEN}"
            f"{instruction}{TASK_VLA_TOKEN}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"{ACTION_START_TOKEN}{DEFAULT_ACTION_TOKEN * CHUNK_SIZE}{ACTION_END_TOKEN}<|im_end|>\n"
        )
        ids = list(self._tok.encode(full_prompt, add_special_tokens=True).ids)
        if len(self._tok_cache) >= 512:
            self._tok_cache.clear()
        self._tok_cache[key] = ids
        return ids

    def build_prefix_and_denoise_inputs(
        self,
        instruction: str,
        grid_thw: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
        vtables: Dict[str, Any],
        *,
        prompt_bucket: Optional[int] = None,
        available_buckets: Sequence[int] = SUPPORTED_PROMPT_BUCKETS,
    ) -> Dict[str, Any]:
        """Build exact Stage 2 & Stage 3 device inputs (tokens, RoPE, DC-shifted k_bias tables, masks)."""
        g0, g1 = vtables["cam0"], vtables["cam1"]
        ids = self.tokenize_prompt(instruction, g0["n_merged"], g1["n_merged"])
        prefix_len = ids.index(self.action_token_id)
        bkt = choose_bucket(prefix_len, available_buckets) if prompt_bucket is None else int(prompt_bucket)
        if bkt not in available_buckets:
            raise ValueError(f"Requested prompt_bucket={bkt} not in {list(available_buckets)}")
        if prefix_len > bkt:
            raise ValueError(f"Prefix length {prefix_len} exceeds prompt_bucket={bkt}")

        # Build [1, bucket] uint32 token stream with image & state sentinels pointing directly into C_IMG_OUT!
        tok_u32 = np.full((bkt,), PAD_TOKEN_ID, dtype=np.uint32)
        rev0 = g0["reverse"].numpy().astype(np.uint32)
        rev1 = g1["reverse"].numpy().astype(np.uint32) + np.uint32(V_MERG_PER_CAM * TILE)
        img_seen = 0
        n_m0 = int(g0["n_merged"])
        for i in range(prefix_len):
            tid = int(ids[i])
            if tid == IMAGE_TOKEN_ID:
                if img_seen < n_m0:
                    tok_u32[i] = np.uint32(IMG_SENTINEL_BIT) | rev0[img_seen]
                else:
                    tok_u32[i] = np.uint32(IMG_SENTINEL_BIT) | rev1[img_seen - n_m0]
                img_seen += 1
            elif tid == self.state_token_id:
                tok_u32[i] = np.uint32(IMG_SENTINEL_BIT | STATE_EMBED_ROW)
            else:
                tok_u32[i] = np.uint32(tid)
        assert img_seen == n_m0 + int(g1["n_merged"]), (img_seen, n_m0, g1["n_merged"])

        # Cache mRoPE & D_l k_bias tables keyed by (gh0, gw0, gh1, gw1, prefix_len, bucket)!
        rkey = (grid_thw[0][1], grid_thw[0][2], grid_thw[1][1], grid_thw[1][2], prefix_len, bkt)
        rk = self._rope_cache.get(rkey)
        if rk is None:
            pos_3 = compute_eo1_mrope_positions(ids, grid_thw)
            rk = build_lm_prefix_and_act_rope_ktab(pos_3, prefix_len, bkt, self.k_biases)
            if len(self._rope_cache) >= 64:
                self._rope_cache.clear()
            self._rope_cache[rkey] = rk

        return {
            "tokens": torch.from_numpy(tok_u32.view(np.int32).reshape(1, bkt).copy()),
            "bucket": bkt,
            "prefix_len": prefix_len,
            **rk,
        }
