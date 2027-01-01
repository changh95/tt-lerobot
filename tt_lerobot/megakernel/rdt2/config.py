"""RDT2-FM architecture constants, Compiled vs Runtime presets, and fast exact preprocessing.

Matches ``robotics-diffusion-transformer/RDT2-FM`` on the ``robotics-diffusion-transformer/RDT2-VQ``
Qwen2.5-VL-7B backbone:
  - Stage 1 (``RDT2_VISION``): Folded PatchEmbed (588->608 -> 1280, exact uint8->bf16) + 32L Qwen2.5-VL ViT
    (1512->1536 window-order patches, H=1280, 16 heads, HD=80->96 A|B|C 2D RoPE, window attn on 28 blocks +
    full attn on blocks {7,15,23,31}, SwiGLU 3420->3520) + 2x2 Merger (ln_q, 5120 -> GELU -> 5120 -> 3584).
  - Stage 2 (``RDT2_PREFIX``): Direct Token+Vision scatter-embed + 13 full layers + Layer-13 K/V of
    Qwen2.5-VL-7B (H=3584, I=18944->19008, H_Q=28, H_KV=4, HD=128, mRoPE, exact k_bias T/D tables, fp32 L1
    residual stream) -> 14 per-layer K/V caches [L, 512].
  - Stage 3 (``RDT2_EXPERT``): Zero-global-barrier 14L RDT DiT Action Expert (H=1024, 8 Q / 4 KV heads,
    HD=128, SwiGLU 2816, 24 actions + 4 registers = 28 -> 32 rows, permanent L1 fp32 residual & L1-resident
    bfp8 Cross-KV across all N=1..16 Euler steps, 64B DRAM ctrl_buf for zero-recapture runtime num_steps).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ pinned Hugging Face repos
VLM_REPO = "robotics-diffusion-transformer/RDT2-VQ"
VLM_REVISION = "ec7e7f3aa4259224481c3cbd5816cc3f35354bec"
EXPERT_REPO = "robotics-diffusion-transformer/RDT2-FM"
EXPERT_REVISION = "f803808e3f79c77bba8bb4f3326e83d04e60783a"
NORMALIZER_REPO = "robotics-diffusion-transformer/RVQActionTokenizer"
NORMALIZER_REVISION = "a6a614ae049cc3b9fa6bd4f5fadaeee3375d4dec"
NORMALIZER_FILE = "umi_normalizer_wo_downsample_indentity_rot.pt"
PROCESSOR_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
PROCESSOR_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"

# ------------------------------------------------------------------ Stage 1: Qwen2.5-VL ViT (32L + 2x2 Merger)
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
V_MLP_PAD = 3520  # 110 tiles = 11 cols * 10 tiles/col (100% uniform on 11x10!)
V_I = V_MLP_PAD // TILE  # 110
V_PATCH = 14
V_TEMPORAL_PATCH = 2
V_MERGE = 2
V_WINDOW = 112
V_FULLATT_BLOCKS = (7, 15, 23, 31)
V_FULLATT_MASK = sum(1 << b for b in V_FULLATT_BLOCKS)
V_OUT_HIDDEN = 3584
V_OUT_D = V_OUT_HIDDEN // TILE  # 112
V_MERG_IN = V_HIDDEN * (V_MERGE ** 2)  # 5120
V_MERG_D = V_MERG_IN // TILE  # 160
V_ROPE_THETA = 10000.0
V_NORM_EPS = 1e-6
V_Q_SCALE = 1.0 / math.sqrt(float(V_HD_RAW))

V_KP_RAW = 3 * V_PATCH * V_PATCH  # 588 (folded temporal_patch=2)
V_KP = 19  # 588 padded to 608 = 19 tiles
V_IMG_H = 392
V_IMG_W = 756
V_GRID_H = V_IMG_H // V_PATCH  # 28
V_GRID_W = V_IMG_W // V_PATCH  # 54
V_N_PATCH = V_GRID_H * V_GRID_W  # 1512
V_M = 48  # 1512 padded to 1536 = 48 row tiles = 8 bands * 6 rows/band (exact!)
V_NB = 8
V_RPB = 6
V_N_IMG = V_N_PATCH // (V_MERGE ** 2)  # 378
V_M_MERG = V_M // (V_MERGE ** 2)  # 12 row tiles (384 rows)

# ------------------------------------------------------------------ Stage 2: Qwen2.5-VL-7B Prefix (13 full + L13 KV)
L_HIDDEN = 3584
L_D = L_HIDDEN // TILE  # 112 (28 quads of ct=4)
L_FULL_LAYERS = 13  # layers 0..12 full; layer 13 K/V only
L_KV_LAYERS = 14  # layers 0..13
L_HQ = 28
L_HKV = 4
L_GQA = L_HQ // L_HKV  # 7
L_HD_RAW = 128
L_HD = L_HD_RAW // TILE  # 4
L_NQ = L_HQ * L_HD  # 112
L_NKV = L_HKV * L_HD  # 16
L_NQKV = L_NQ + 2 * L_NKV  # 144 (36 heads * 4)
L_MLP_RAW = 18944
L_MLP_PAD = 19008  # 594 tiles = 11 cols * 54 tiles = 33 pieces * 18 tiles (100% uniform on 11x10!)
L_I = L_MLP_PAD // TILE  # 594
L_VOCAB = 152064
L_ROPE_THETA = 1_000_000.0
L_MROPE_SECTION = (16, 24, 24)
L_NORM_EPS = 1e-6
L_Q_SCALE = 1.0 / math.sqrt(float(L_HD_RAW))

# ------------------------------------------------------------------ Stage 3: RDT2-FM Action Expert (14L DiT)
E_HIDDEN = 1024
E_D = E_HIDDEN // TILE  # 32
E_DEPTH = 14
E_HQ = 8
E_HKV = 4
E_GQA = E_HQ // E_HKV  # 2
E_HD_RAW = 128
E_HD = E_HD_RAW // TILE  # 4
E_NQ = E_HQ * E_HD  # 32
E_NKV = E_HKV * E_HD  # 16
E_NQKV = E_NQ + 2 * E_NKV  # 64
E_FFN = 2816
E_I = E_FFN // TILE  # 88 (= 11 * 8 exact!)
E_FINAL_MLP = 4096
E_F1 = E_FINAL_MLP // TILE  # 128 (= 64 * 2 exact!)
E_REGISTERS = 4
E_HORIZON = 24
E_TOKENS = E_HORIZON + E_REGISTERS  # 28
E_ACTION_DIM = 20
E_STATE_DIM = 20
E_NORM_EPS = 1e-5
E_Q_SCALE = 1.0 / math.sqrt(float(E_HD_RAW))
E_FREQ_DIM = 256
E_MAX_PERIOD = 10000.0
E_MOD_VECS_PER_STEP = E_DEPTH * 9 + 2  # 128 vectors of dim 1024
DEFAULT_NUM_STEPS = 5
MAX_NUM_STEPS = 16
ACTION_RATE_HZ = 30

# ------------------------------------------------------------------ Preprocessing / Prompt constants
CAMERA_ORDER = ("left_stereo", "right_stereo")
CAMERA_HW = (384, 384)
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
RESCALE_FACTOR = 0.00392156862745098
MIN_PIXELS = 3136
MAX_PIXELS = 12845056
SYSTEM_PROMPT = "You are a helpful assistant."
PROMPT_SUFFIX = "<|im_start|>assistant\n<|quad_start|>"
IMAGE_TOKEN_ID = 151655
VISION_START_ID = 151652
PAD_TOKEN_ID = 151643
IMAGE_START = 15  # 15 head tokens before 378 image tokens
PROMPT_FIXED_TOKENS = 400
IMG_SENTINEL_BIT = 0x80000000
SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>|]*\|>")

SUPPORTED_PROMPT_BUCKETS = (416, 448, 512)
SUPPORTED_ACTION_BUCKETS = (32,)

ACTION_LAYOUT = {
    "right_arm": {"position_m": [0, 3], "rotation_6d": [3, 9], "gripper_width_m": [9, 10]},
    "left_arm": {"position_m": [10, 13], "rotation_6d": [13, 19], "gripper_width_m": [19, 20]},
}
ACTION_UNITS = {
    "position": "metres, end-effector position relative to the current end-effector pose",
    "rotation": "6-D rotation representation (unitless), relative to the current end-effector pose",
    "gripper": "metres (gripper width)",
}


@dataclass(frozen=True)
class RDT2CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        return int(self.prompt_bucket)

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE  # 13, 14, or 16

    @property
    def rpb_lm(self) -> int:
        return 2

    @property
    def nb_lm(self) -> int:
        return (self.pt + 1) // 2  # 7 for 416/448, 8 for 512

    @property
    def mt_lm(self) -> int:
        return self.nb_lm * 2  # 14 for 416/448, 16 for 512


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 416,
    action_row_bucket: int = 32,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> RDT2CompiledPreset:
    if num_cameras not in (2, 3):
        raise ValueError(f"RDT2-FM supports 2 or 3 cameras, got num_cameras={num_cameras}")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return RDT2CompiledPreset(
        name=f"c{num_cameras}_b{prompt_bucket}_s{action_row_bucket}",
        grid_x=grid_x,
        grid_y=grid_y,
        num_cameras=num_cameras,
        prompt_bucket=prompt_bucket,
        action_row_bucket=action_row_bucket,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
    )


@dataclass
class RDT2RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via fixed-address DRAM buffers (zero trace recapture)."""

    num_steps: int = DEFAULT_NUM_STEPS
    dt: float = 1.0 / float(DEFAULT_NUM_STEPS)
    prompt_bucket: int = 416
    seed: Optional[int] = 0


# ------------------------------------------------------------------ exact Vision geometry & RoPE tables
def smart_resize(
    height: int,
    width: int,
    factor: int = V_PATCH * V_MERGE,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> Tuple[int, int]:
    if height < factor or width < factor:
        raise ValueError(f"height:{height} and width:{width} must be >= factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be < 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height / beta / factor) * factor
        w_bar = math.ceil(width / beta / factor) * factor
    return h_bar, w_bar


@lru_cache(maxsize=2)
def build_vision_geometry() -> Dict[str, Any]:
    """Static Qwen2.5-VL 2-camera (392x756 -> 28x54 = 1512 patches) window index, spans, masks, & A|B|C RoPE."""
    gh, gw = V_GRID_H, V_GRID_W  # 28, 54
    mgh, mgw = gh // V_MERGE, gw // V_MERGE  # 14, 27
    win = V_WINDOW // V_MERGE // V_PATCH  # 4

    idx = torch.arange(mgh * mgw).reshape(1, mgh, mgw)
    pad_h = win - mgh % win
    pad_w = win - mgw % win
    nh, nw = (mgh + pad_h) // win, (mgw + pad_w) // win
    ip = F.pad(idx, (0, pad_w, 0, pad_h), "constant", -100)
    ip = ip.reshape(1, nh, win, nw, win).permute(0, 1, 3, 2, 4).reshape(1, nh * nw, win, win)
    seqlens = (ip != -100).sum([2, 3]).reshape(-1)
    ip_flat = ip.reshape(-1)
    window_index = ip_flat[ip_flat != -100]  # [378]
    cu_raw = [0] + (seqlens.cumsum(0) * (V_MERGE ** 2)).tolist()
    cu_window = [cu_raw[0]]
    for c in cu_raw[1:]:
        if c != cu_window[-1]:
            cu_window.append(c)

    unit = V_MERGE ** 2  # 4
    patch_perm = (window_index[:, None] * unit + torch.arange(unit)[None]).reshape(-1)  # [1512]
    reverse = torch.argsort(window_index)  # [378]: raster_img_idx -> window_merged_idx

    # Window IDs per query/key row (0..1535)
    nw_real = len(cu_window) - 1
    wq = torch.empty(V_M * TILE, dtype=torch.long)
    for i, (a, b) in enumerate(zip(cu_window[:-1], cu_window[1:])):
        wq[a:b] = i
    wk = wq.clone()
    wq[V_N_PATCH:] = nw_real - 1
    wk[V_N_PATCH:] = -1  # pad keys masked for all queries

    # Per query-tile window spans [k0, k1) and packed mask tiles (0.0 valid, -1e4 masked)
    q_spans: List[Tuple[int, int]] = []
    mask_tiles_list: List[torch.Tensor] = []
    q_mask_base: List[int] = []
    for m in range(V_M):
        ws = sorted(set(int(w) for w in wq[m * TILE : (m + 1) * TILE]))
        lo = min(cu_window[w] for w in ws)
        hi = max(cu_window[w + 1] for w in ws)
        k0, k1 = lo // TILE, (hi + TILE - 1) // TILE
        assert k1 - k0 <= 5, (m, k0, k1)
        q_spans.append((k0, k1))
        q_mask_base.append(len(mask_tiles_list))
        for j in range(k0, k1):
            a = wq[m * TILE : (m + 1) * TILE][:, None]
            b = wk[j * TILE : (j + 1) * TILE][None, :]
            t = torch.where(a == b, 0.0, -1e4)
            mask_tiles_list.append(t)
    win_masks = torch.stack(mask_tiles_list, dim=0).to(torch.bfloat16).contiguous()  # [N_mask, 32, 32]

    # 2D ViT RoPE in exact A|B|C head layout:
    #   A = dims 0..31, B = dims 40..71, C = [dims 32..39 | dims 72..79 | zeros x 16]
    #   RoPE(A) = A * cos_AB - B * sin_AB, RoPE(B) = B * cos_AB + A * sin_AB
    #   RoPE(C) = C * cos_C + (C @ P_ROPE) * sin_C_signed
    hpos = torch.arange(gh).unsqueeze(1).expand(-1, gw)
    hpos = hpos.reshape(mgh, V_MERGE, mgw, V_MERGE).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(gw).unsqueeze(0).expand(gh, -1)
    wpos = wpos.reshape(mgh, V_MERGE, mgw, V_MERGE).permute(0, 2, 1, 3).flatten()
    pos_ids = torch.stack([hpos, wpos], dim=-1)  # [1512, 2]
    half = V_HD_RAW // 2  # 40
    inv_freq = 1.0 / (V_ROPE_THETA ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    full_ang = torch.outer(torch.arange(max(gh, gw), dtype=torch.float32), inv_freq)
    rot_raster = full_ang[pos_ids].flatten(1)  # [1512, 40]
    rot_win = rot_raster.reshape(V_N_IMG, unit, half)[window_index].reshape(V_N_PATCH, half)

    cos_ab = torch.zeros(V_M * TILE, TILE, dtype=torch.float32)
    sin_ab = torch.zeros(V_M * TILE, TILE, dtype=torch.float32)
    cos_c = torch.zeros(V_M * TILE, TILE, dtype=torch.float32)
    sin_c_signed = torch.zeros(V_M * TILE, TILE, dtype=torch.float32)
    c40, s40 = rot_win.cos(), rot_win.sin()
    cos_ab[:V_N_PATCH] = c40[:, :32]
    sin_ab[:V_N_PATCH] = s40[:, :32]
    cos_c[:V_N_PATCH, 0:8] = c40[:, 32:40]
    cos_c[:V_N_PATCH, 8:16] = c40[:, 32:40]
    sin_c_signed[:V_N_PATCH, 0:8] = -s40[:, 32:40]
    sin_c_signed[:V_N_PATCH, 8:16] = s40[:, 32:40]
    # Pack [48, 4, 32, 32] -> page = r * 4 + {0: cos_ab, 1: sin_ab, 2: cos_c, 3: sin_c_signed}
    rope_cs = torch.stack(
        [
            cos_ab.reshape(V_M, TILE, TILE),
            sin_ab.reshape(V_M, TILE, TILE),
            cos_c.reshape(V_M, TILE, TILE),
            sin_c_signed.reshape(V_M, TILE, TILE),
        ],
        dim=1,
    ).contiguous()  # [48, 4, 32, 32] fp32

    # P_ROPE: swaps cols 0..7 <-> cols 8..15 (so (C @ P_ROPE)[0:8] = C[8:16], (C @ P_ROPE)[8:16] = C[0:8])
    p_rope = torch.zeros(TILE, TILE, dtype=torch.float32)
    for j in range(8):
        p_rope[8 + j, j] = 1.0
        p_rope[j, 8 + j] = 1.0

    # Q/K head column permutation from plain 80 -> A|B|C (96)
    abc_perm = torch.cat([torch.arange(0, 32), torch.arange(40, 72), torch.arange(32, 40), torch.arange(72, 80)])

    return {
        "window_index": window_index,
        "patch_perm": patch_perm,
        "patch_perm_np": patch_perm.numpy(),
        "reverse": reverse,
        "reverse_np": reverse.numpy(),
        "cu_window": cu_window,
        "q_spans": q_spans,
        "q_mask_base": q_mask_base,
        "win_masks": win_masks,
        "rope_cs": rope_cs,
        "p_rope": p_rope,
        "abc_perm": abc_perm,
    }


def build_lm_bucket_mrope(bucket: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact mRoPE ``(cos_full, sin_signed)`` of shape ``[bucket, 128]`` fp32 (static per bucket!).

    Matches Qwen2.5-VL ``get_rope_index`` for 2 wrist cameras (15 head tokens, 378 image tokens, text+pads):
      ``out[:64] = x[:64]*cos[:64] + x[64:]*sin_signed[:64]``  (``sin_signed[:64] = -sin``)
      ``out[64:] = x[64:]*cos[64:] + x[:64]*sin_signed[64:]``  (``sin_signed[64:] = +sin``)
    """
    mgh, mgw = V_GRID_H // V_MERGE, V_GRID_W // V_MERGE  # 14, 27
    pos_head = torch.arange(IMAGE_START).view(1, -1).expand(3, -1)
    t_idx = torch.zeros(mgh * mgw, dtype=torch.int64)
    h_idx = torch.arange(mgh, dtype=torch.int64).view(-1, 1).expand(mgh, mgw).flatten()
    w_idx = torch.arange(mgw, dtype=torch.int64).view(1, -1).expand(mgh, mgw).flatten()
    pos_img = torch.stack([t_idx, h_idx, w_idx], dim=0) + IMAGE_START
    tail_len = bucket - IMAGE_START - V_N_IMG
    tail_start = int(pos_img.max().item()) + 1  # 15 + 26 + 1 = 42
    pos_tail = torch.arange(tail_len, dtype=torch.int64).view(1, -1).expand(3, -1) + tail_start
    pos_ids = torch.cat([pos_head, pos_img, pos_tail], dim=1)  # [3, bucket]

    inv_freq = 1.0 / (L_ROPE_THETA ** (torch.arange(0, L_HD_RAW, 2, dtype=torch.int64).float() / float(L_HD_RAW)))
    freqs = pos_ids[:, :, None].float() * inv_freq[None, None, :]  # [3, bucket, 64]
    emb = torch.cat([freqs, freqs], dim=-1)  # [3, bucket, 128]
    c_raw, s_raw = emb.cos(), emb.sin()
    sec = list(L_MROPE_SECTION) * 2
    cos_full = torch.cat([m[i % 3] for i, m in enumerate(c_raw.split(sec, dim=-1))], dim=-1)
    sin_raw = torch.cat([m[i % 3] for i, m in enumerate(s_raw.split(sec, dim=-1))], dim=-1)
    sin_signed = torch.cat([-sin_raw[:, :64], sin_raw[:, 64:]], dim=-1)
    return cos_full.contiguous(), sin_signed.contiguous()


def build_lm_k_bias_tables(
    kbias_4_128: torch.Tensor,
    cos_full: torch.Tensor,
    sin_signed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 RoPE'd k_proj bias tables ``(T_l, D_l)`` of shape ``[4, L, 128]`` fp32.

    ``T_l = RoPE(b_k)`` (added to K_cache) and ``D_l = T_l - mean_j(T_l)`` (added to K_score for softmax).
    """
    L = cos_full.shape[0]
    bb = kbias_4_128.double()[:, None, :].expand(-1, L, -1)  # [4, L, 128]
    swapped = torch.cat([bb[..., 64:], bb[..., :64]], dim=-1)
    T = bb * cos_full.double()[None] + swapped * sin_signed.double()[None]
    D = T - T.mean(dim=1, keepdim=True)
    return T.float().contiguous(), D.float().contiguous()


def choose_bucket(n_tokens: int, buckets: Sequence[int] = SUPPORTED_PROMPT_BUCKETS) -> int:
    for b in buckets:
        if n_tokens <= b:
            return int(b)
    raise ValueError(f"Prompt of {n_tokens} tokens exceeds largest bucket {buckets[-1]} (never truncated)")


# ------------------------------------------------------------------ Fast Exact Host Preprocessor
class RDT2Preprocessor:
    """Fast, exact host preprocessor & postprocessor matching official ``thu-ml/RDT2`` bit-for-bit."""

    def __init__(
        self,
        *,
        processor_dir: str | Path,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        action_dim: Optional[int] = None,
        num_cameras: int = 2,
    ) -> None:
        from tokenizers import Tokenizer

        self.processor_dir = str(processor_dir)
        self._tok = Tokenizer.from_file(os.path.join(self.processor_dir, "tokenizer.json"))
        self.action_dim = int(action_scale.numel()) if action_dim is None else int(action_dim)
        if not 1 <= self.action_dim <= TILE:
            raise ValueError(f"action_dim={self.action_dim} outside 1..{TILE}")
        self.num_cameras = int(num_cameras)
        if self.num_cameras not in (2, 3):
            raise ValueError(f"num_cameras={self.num_cameras} must be 2 or 3")
        self.action_scale = action_scale.detach().float().cpu().numpy().reshape(1, self.action_dim)
        self.action_offset = action_offset.detach().float().cpu().numpy().reshape(1, self.action_dim)
        self.inv_action_scale = (1.0 / self.action_scale).astype(np.float32)

        self.vgeom = build_vision_geometry()
        self._patch_perm = self.vgeom["patch_perm"]
        self._reverse_u32 = self.vgeom["reverse"].numpy().astype(np.uint32) | np.uint32(IMG_SENTINEL_BIT)

        # Pre-allocate reusable staging buffers for zero-alloc hot path
        self._pix_buf = torch.zeros(V_M * TILE, V_KP * TILE, dtype=torch.bfloat16)
        self._tok_cache: Dict[str, Tuple[int, ...]] = {}
        self._pmask_cache: Dict[Tuple[int, int], torch.Tensor] = {}

        # Pre-tokenize fixed prompt head (0..14) and tail suffix tokens once!
        head_str = (
            "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n<|vision_start|>"
        )
        tail_str = "<|im_end|>\n" + PROMPT_SUFFIX
        self._head_ids = tuple(self._tok.encode(head_str, add_special_tokens=True).ids)
        self._v_end_id = self._tok.encode("<|vision_end|>", add_special_tokens=True).ids
        self._tail_ids = tuple(self._tok.encode(tail_str, add_special_tokens=True).ids)
        assert len(self._head_ids) == IMAGE_START, len(self._head_ids)

    def preprocess_images_to_patches(self, images: Sequence[np.ndarray]) -> torch.Tensor:
        """2 (UMI) or 3 (RoboTwin) RGB uint8 images -> ``[1536, 608]`` bf16 window-order raw patches.

        Because uint8 integers 0..255 are 100% EXACT in bfloat16 and normalization is folded in fp64 into
        ``patch_embed``, this skips per-pixel float normalization while matching official RDT2 bit-for-bit!
        """
        if len(images) != self.num_cameras:
            raise ValueError(f"Expected exactly {self.num_cameras} camera images, got {len(images)}")
        for im in images:
            if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3:
                raise ValueError("Expected HxWx3 uint8 RGB camera arrays")
        h0 = images[0].shape[0]
        if any(im.shape[0] != h0 for im in images[1:]):
            raise ValueError(f"Incompatible camera shapes {[im.shape for im in images]}")

        # Fast CHW concat + official uint8 bicubic antialias resize to (392, 756)
        cat = np.concatenate(tuple(images), axis=1)
        x = torch.from_numpy(cat).permute(2, 0, 1).contiguous().unsqueeze(0)  # [1, 3, H, W] uint8
        if self.num_cameras == 2:
            rh, rw = smart_resize(x.shape[2], x.shape[3])
            if (rh, rw) != (V_IMG_H, V_IMG_W):
                raise ValueError(f"Resized geometry {(rh, rw)} != required {(V_IMG_H, V_IMG_W)}")
        else:
            rh, rw = V_IMG_H, V_IMG_W
        if (x.shape[2], x.shape[3]) != (rh, rw):
            x = F.interpolate(x, size=(rh, rw), mode="bicubic", antialias=True, align_corners=False)
        # x[0]: [3, 392, 756] uint8 -> patches [1512, 588] in window order, exact bf16!
        p = (
            x[0]
            .view(3, V_GRID_H // V_MERGE, V_MERGE, V_PATCH, V_GRID_W // V_MERGE, V_MERGE, V_PATCH)
            .permute(1, 4, 2, 5, 0, 3, 6)
            .reshape(V_N_PATCH, V_KP_RAW)
        )
        self._pix_buf[:V_N_PATCH, :V_KP_RAW].copy_(p.index_select(0, self._patch_perm).to(torch.bfloat16))
        return self._pix_buf

    def tokenize(self, instruction: str) -> Tuple[int, ...]:
        s = str(instruction)
        if not s.strip():
            raise ValueError("Instruction must be non-empty")
        if SPECIAL_TOKEN_RE.search(s):
            raise ValueError("Instruction must not contain special-token syntax <|...|>")
        cached = self._tok_cache.get(s)
        if cached is not None:
            return cached
        full_prompt = (
            "<|im_start|>system\n"
            + SYSTEM_PROMPT
            + "<|im_end|>\n<|im_start|>user\n<|vision_start|>"
            + "<|image_pad|>" * V_N_IMG
            + "<|vision_end|>"
            + s
            + "<|im_end|>\n"
            + PROMPT_SUFFIX
        )
        ids = tuple(self._tok.encode(full_prompt, add_special_tokens=True).ids)
        if len(self._tok_cache) >= 512:
            self._tok_cache.clear()
        self._tok_cache[s] = ids
        return ids

    def build_tokens_and_mask(
        self,
        instruction: str,
        *,
        prompt_bucket: Optional[int] = None,
        available_buckets: Sequence[int] = SUPPORTED_PROMPT_BUCKETS,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return ``(tok_i32 [1, B], exp_pmask [32, B] bf16, bucket, num_tokens)``."""
        ids = self.tokenize(instruction)
        n_tok = len(ids)
        bkt = choose_bucket(n_tok, available_buckets) if prompt_bucket is None else int(prompt_bucket)
        if bkt not in available_buckets:
            raise ValueError(f"Requested prompt_bucket={bkt} not in resident buckets {list(available_buckets)}")
        if n_tok > bkt:
            raise ValueError(f"Prompt length {n_tok} exceeds requested prompt_bucket={bkt}")

        tok_u32 = np.full((bkt,), PAD_TOKEN_ID, dtype=np.uint32)
        tok_u32[:n_tok] = np.asarray(ids, dtype=np.uint32)
        # Replace positions 15..392 with exact inverse-window image token sentinels!
        tok_u32[IMAGE_START : IMAGE_START + V_N_IMG] = self._reverse_u32

        pmask = self._pmask_cache.get((bkt, n_tok))
        if pmask is None:
            m = torch.full((TILE, bkt), -1e4, dtype=torch.bfloat16)
            m[:, :n_tok] = 0.0
            pmask = m.contiguous()
            self._pmask_cache[(bkt, n_tok)] = pmask

        return torch.from_numpy(tok_u32.view(np.int32).reshape(1, bkt).copy()), pmask, bkt, n_tok

    def unnormalize_actions(self, nsample: torch.Tensor | np.ndarray) -> np.ndarray:
        """Exact LinearNormalizer inverse: ``(x - offset) / scale`` -> ``(24, action_dim)`` float32."""
        arr = nsample.detach().float().cpu().numpy() if isinstance(nsample, torch.Tensor) else np.asarray(nsample, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        arr = arr[:E_HORIZON, : self.action_dim]
        return ((arr - self.action_offset) * self.inv_action_scale).astype(np.float32, copy=False)
