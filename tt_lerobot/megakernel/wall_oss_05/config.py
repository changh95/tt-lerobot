"""Wall-OSS-0.5 architecture constants, Compiled vs Runtime presets, and fast exact preprocessing.

Matches official LeRobot v0.7.1 ``lerobot/wall-oss-0.5`` (4.1B Qwen2.5-VL-3B + Hard-Routed 2-Expert MoT
Flow-Matching VLA):
  - Stage 1 (``W05_VISION``): Folded PatchEmbed (588->608 -> 1280, exact uint8->bf16) + 32L Qwen2.5-VL-3B ViT
    (2 x 448x448 -> 2 x 1024 = 2048 window-order patches = 64 exact row tiles = 8 bands x 8 rows, ZERO
    padding rows, ZERO partial windows, ZERO attention mask tiles; H=1280, 16 heads, HD=80->96 A|B|C 2D RoPE,
    window attn on 28 blocks + full attn on blocks {7,15,23,31}, SwiGLU 3420->3520) + 2x2 Merger
    (ln_q, 5120 -> erf GELU -> 5120 -> 2048 RM [512, 2048]).
  - Stage 2 (``W05_PREFIX``): On-device multimodal scatter-embed + 35 full layers + Layer-35 K/V of
    Qwen2.5-VL-3B VLM pathway (``token_type=0``, H=2048, I=11008->11264, H_Q=16, H_KV=2, GQA=8:1, HD=128,
    mRoPE, exact fp64 k_bias T/D tables, permanent L1 fp32 residual & 2-half L1-resident W_DOWN) ->
    36 per-layer compact bfp8 K/V caches [L, MAX_PT*32, 256].
  - Stage 3 (``W05_EXPERT``): Zero-global-barrier 64-core continuous depth-4 trid 8-bank bfp8 36L Action Expert
    (``token_type=1``, H=1024, I=2048, H_Q=16, H_KV=2, GQA=8:1 dedup KV, HD=128, chunk_size=32 -> RT=1 tile,
    causal action self-attention + full prefix attention, algebraically folded w1+w2 action/time embedding,
    permanent L1 fp32 residual & Euler x_t, fixed 128B DRAM ctrl_buf for zero-recapture runtime num_steps 1..16).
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

# ------------------------------------------------------------------ Hugging Face repo & model contract
REPO_ID = "lerobot/wall-oss-0.5"
CAMERA_KEYS = (
    "observation.images.face_view",
    "observation.images.right_wrist_view",
)
CAMERA_SLOTS = ("face_view", "right_wrist_view")
CAMERA_LABELS = {
    "face_view": "front view",
    "right_wrist_view": "right wrist view",
    "left_wrist_view": "left wrist view",
}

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
V_MLP_PAD = 3520  # 110 tiles = 11 cols * 10 tiles/col (100% uniform on 11x10!)
V_I = V_MLP_PAD // TILE  # 110
V_DN_K0 = 50  # Half 0: cols 0..4 (5 * 10 = 50 tiles)
V_DN_K1 = 60  # Half 1: cols 5..10 (6 * 10 = 60 tiles)
V_PATCH = 14
V_TEMPORAL_PATCH = 2
V_MERGE = 2
V_WINDOW = 112
V_FULLATT_BLOCKS = (7, 15, 23, 31)
V_FULLATT_MASK = sum(1 << b for b in V_FULLATT_BLOCKS)
V_OUT_HIDDEN = 2048
V_OUT_D = V_OUT_HIDDEN // TILE  # 64 (= 16 quads of ct=4)
V_MERG_IN = V_HIDDEN * (V_MERGE ** 2)  # 5120
V_MERG_D = V_MERG_IN // TILE  # 160 (= 40 quads of ct=4)
V_ROPE_THETA = 10000.0
V_NORM_EPS = 1e-6
V_Q_SCALE = 1.0 / math.sqrt(float(V_HD_RAW))

V_KP_RAW = 3 * V_PATCH * V_PATCH  # 588 (folded temporal_patch=2)
V_KP = 19  # 588 padded to 608 = 19 tiles
V_IMG_H = 448
V_IMG_W = 448
V_GRID_H = V_IMG_H // V_PATCH  # 32
V_GRID_W = V_IMG_W // V_PATCH  # 32
V_N_PATCH_CAM = V_GRID_H * V_GRID_W  # 1024 (exact multiple of 32 & 64!)
V_N_CAM = 2
V_N_PATCH = V_N_CAM * V_N_PATCH_CAM  # 2048
V_M_CAM = V_N_PATCH_CAM // TILE  # 32 row tiles / camera
V_M = V_N_PATCH // TILE  # 64 row tiles total = 8 bands * 8 rows/band (ZERO padding!)
V_NB = 8
V_RPB = 8
V_N_IMG_CAM = V_N_PATCH_CAM // (V_MERGE ** 2)  # 256 merged tokens / camera
V_N_IMG = V_N_CAM * V_N_IMG_CAM  # 512 merged tokens total
V_M_MERG = V_N_IMG // TILE  # 16 row tiles (512 rows = 8 bands * 2 rows/band!)
M_NB = 8
M_RPB = 2

# ------------------------------------------------------------------ Stage 2: 36L Qwen2.5-VL-3B Prefix (token_type=0)
L_HIDDEN = 2048
L_D = L_HIDDEN // TILE  # 64 (= 32 pairs of ct=2)
L_DP = L_D // 2  # 32 pairs of ct=2
L_FULL_LAYERS = 35  # layers 0..34 full; layer 35 K/V only!
L_KV_LAYERS = 36  # layers 0..35
L_HQ = 16
L_HKV = 2
L_GQA = L_HQ // L_HKV  # 8
L_HD_RAW = 128
L_HD = L_HD_RAW // TILE  # 4
L_NQ = L_HQ * L_HD  # 64
L_NKV = L_HKV * L_HD  # 8
L_NQKV = L_NQ + 2 * L_NKV  # 80 (= 20 heads * 4 tiles = 20 heads * 2 ct=2 pairs)
L_MLP_RAW = 11008
L_MLP_PAD = 11264  # 352 tiles = 11 cols * 32 tiles/col (100% uniform on 11x10!)
L_I = L_MLP_PAD // TILE  # 352
L_DN_K0 = 160  # Half 0: cols 0..4 (5 * 32 = 160 = 5 * 32)
L_DN_K1 = 192  # Half 1: cols 5..10 (6 * 32 = 192 = 6 * 32)
L_VOCAB = 155765
L_ROPE_THETA = 1_000_000.0
L_MROPE_SECTION = (16, 24, 24)
L_NORM_EPS = 1e-6
L_Q_SCALE = 1.0 / math.sqrt(float(L_HD_RAW))

# ------------------------------------------------------------------ Stage 3: 36L Hard-Routed MoT Action Expert (token_type=1)
E_HIDDEN = 1024
E_D = E_HIDDEN // TILE  # 32
E_DEPTH = 36
E_HQ = 16
E_HKV = 2
E_GQA = E_HQ // E_HKV  # 8
E_HD_RAW = 128
E_HD = E_HD_RAW // TILE  # 4
E_NQ = E_HQ * E_HD  # 64
E_NKV = E_HKV * E_HD  # 8
E_NQKV = E_NQ + 2 * E_NKV  # 80
E_FFN = 2048
E_I = E_FFN // TILE  # 64 (1 exact tile per core on 64-core 8x8 grid!)
E_CHUNK_SIZE = 32  # RT = 1 exact tile!
E_ACTION_DIM = 26
E_STATE_DIM = 26
E_NORM_EPS = 1e-6
E_Q_SCALE = 1.0 / math.sqrt(float(E_HD_RAW))
E_NOISE_S = 0.999
E_TIME_SHIFT = 1.0
DEFAULT_NUM_STEPS = 10
MAX_NUM_STEPS = 16

# ------------------------------------------------------------------ Preprocessing & Prompt Constants
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
RESCALE_FACTOR = 1.0 / 255.0

IMAGE_TOKEN_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653
PAD_TOKEN_ID = 151643
EOS_TOKEN_ID = 151645
ACTION_TOKEN_ID = 151666
IMG_SENTINEL_BIT = 0x80000000

# Fixed token positions for the two 448x448 cameras (256 tokens each) in Wall-OSS-0.5 flow prompt:
#   [0..21]   (22 tok): "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nObservation: front view: <|vision_start|>"
#   [22..277] (256 tok): face_view image tokens
#   [278..284] (7 tok): "<|vision_end|> right wrist view: <|vision_start|>"
#   [285..540] (256 tok): right_wrist_view image tokens
#   [541..]   (variable): "<|vision_end|>\nInstruction: {task}\nPredict the next action in robot action.\nProprioception: {26 ints}\n<|im_end|>\n<|im_start|>assistant\n"
IMG0_START = 22
IMG0_END = IMG0_START + V_N_IMG_CAM  # 278
IMG1_START = 285
IMG1_END = IMG1_START + V_N_IMG_CAM  # 541
MROPE_POS_DELTA = 2 * (V_N_IMG_CAM - (V_GRID_H // V_MERGE))  # 2 * (256 - 16) = 480

# Compiled prompt buckets (total prefix token capacity, multiple of 32):
#   704 (PT=22): covers all standard instructions (~670..704 prefix tokens)
#   768 (PT=24): covers extra-long multi-sentence instructions (exact 8 bands * 3 rows = 24 tiles!)
SUPPORTED_PROMPT_BUCKETS = (704, 768)
SUPPORTED_ACTION_BUCKETS = (32,)


@dataclass(frozen=True)
class WallOSS05CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        return int(self.prompt_bucket)

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE  # 22 or 24

    @property
    def rpb_lm(self) -> int:
        return 3

    @property
    def nb_lm(self) -> int:
        return (self.pt + self.rpb_lm - 1) // self.rpb_lm  # 8 for both 704 and 768

    @property
    def mt_lm(self) -> int:
        return self.nb_lm * self.rpb_lm  # 24


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 704,
    action_row_bucket: int = 32,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> WallOSS05CompiledPreset:
    if num_cameras != 2:
        raise ValueError(f"Wall-OSS-0.5 requires exactly 2 cameras, got num_cameras={num_cameras}")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return WallOSS05CompiledPreset(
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
class WallOSS05RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via fixed-address DRAM buffers (zero trace recapture)."""

    num_steps: int = DEFAULT_NUM_STEPS
    prompt_bucket: int = 704
    seed: Optional[int] = 0


# ------------------------------------------------------------------ Exact Vision Geometry & RoPE Tables
@lru_cache(maxsize=2)
def build_vision_geometry() -> Dict[str, Any]:
    """Static Qwen2.5-VL-3B 448x448 (32x32=1024 patches/cam, 16 exact 64-patch windows) geometry & A|B|C RoPE."""
    gh, gw = V_GRID_H, V_GRID_W  # 32, 32
    mgh, mgw = gh // V_MERGE, gw // V_MERGE  # 16, 16
    win = V_WINDOW // V_MERGE // V_PATCH  # 4 -> 16/4 = 4 exact windows per side!
    assert mgh % win == 0 and mgw % win == 0

    idx = torch.arange(mgh * mgw).reshape(mgh, mgw)
    nh, nw = mgh // win, mgw // win  # 4, 4
    window_index = idx.reshape(nh, win, nw, win).permute(0, 2, 1, 3).reshape(-1)  # [256]
    unit = V_MERGE ** 2  # 4
    patch_perm = (window_index[:, None] * unit + torch.arange(unit)[None]).reshape(-1)  # [1024]
    reverse = torch.argsort(window_index)  # [256]: raster_img_idx -> window_merged_idx

    # 2D ViT RoPE in exact A|B|C head layout for 1 camera (32 row tiles; cam 1 is identical!)
    hpos = torch.arange(gh).unsqueeze(1).expand(-1, gw)
    hpos = hpos.reshape(mgh, V_MERGE, mgw, V_MERGE).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(gw).unsqueeze(0).expand(gh, -1)
    wpos = wpos.reshape(mgh, V_MERGE, mgw, V_MERGE).permute(0, 2, 1, 3).flatten()
    pos_ids = torch.stack([hpos, wpos], dim=-1)  # [1024, 2]

    half = V_HD_RAW // 2  # 40
    inv_freq = 1.0 / (V_ROPE_THETA ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    full_ang = torch.outer(torch.arange(max(gh, gw), dtype=torch.float32), inv_freq)
    rot_raster = full_ang[pos_ids].flatten(1)  # [1024, 40]
    rot_win = rot_raster.reshape(V_N_IMG_CAM, unit, half)[window_index].reshape(V_N_PATCH_CAM, half)

    cos_ab = torch.zeros(V_M_CAM * TILE, TILE, dtype=torch.float32)
    sin_ab = torch.zeros(V_M_CAM * TILE, TILE, dtype=torch.float32)
    cos_c = torch.zeros(V_M_CAM * TILE, TILE, dtype=torch.float32)
    sin_c_signed = torch.zeros(V_M_CAM * TILE, TILE, dtype=torch.float32)
    c40, s40 = rot_win.cos(), rot_win.sin()
    cos_ab[:, :32] = c40[:, :32]
    sin_ab[:, :32] = s40[:, :32]
    cos_c[:, 0:8] = c40[:, 32:40]
    cos_c[:, 8:16] = c40[:, 32:40]
    sin_c_signed[:, 0:8] = -s40[:, 32:40]
    sin_c_signed[:, 8:16] = s40[:, 32:40]

    # Pack [32, 5, 32, 32] -> page = r * 5 + {0: cos_ab, 1: -sin_ab, 2: +sin_ab, 3: cos_c, 4: sin_c_signed}
    rope_5 = torch.stack(
        [
            cos_ab.reshape(V_M_CAM, TILE, TILE),
            (-sin_ab).reshape(V_M_CAM, TILE, TILE),
            sin_ab.reshape(V_M_CAM, TILE, TILE),
            cos_c.reshape(V_M_CAM, TILE, TILE),
            sin_c_signed.reshape(V_M_CAM, TILE, TILE),
        ],
        dim=1,
    ).contiguous()  # [32, 5, 32, 32] fp32

    # P_ROPE: swaps cols 0..7 <-> cols 8..15 inside tile C
    p_rope = torch.zeros(TILE, TILE, dtype=torch.float32)
    for j in range(8):
        p_rope[8 + j, j] = 1.0
        p_rope[j, 8 + j] = 1.0

    abc_perm = torch.cat([torch.arange(0, 32), torch.arange(40, 72), torch.arange(32, 40), torch.arange(72, 80)])

    return {
        "window_index": window_index,
        "patch_perm": patch_perm,
        "reverse": reverse,
        "rope_5": rope_5,
        "p_rope": p_rope,
        "abc_perm": abc_perm,
    }


def build_lm_bucket_mrope(bucket: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact mRoPE ``(cos_full, sin_signed)`` of shape ``[bucket, 128]`` fp32 (100% static per bucket!).

    Matches ``WallOSS05Model._position_ids`` + ``Qwen2_5_VLRotaryEmbedding`` for 2x 448x448 cameras:
      - ``[0..21]``:    1D positions ``0..21``
      - ``[22..277]``:  2D grid (16x16) offset ``+22`` (max pos = ``37``)
      - ``[278..284]``: 1D positions ``38..44``
      - ``[285..540]``: 2D grid (16x16) offset ``+45`` (max pos = ``60``)
      - ``[541..bucket-1]``: 1D positions ``61 .. bucket-1-480``
    """
    mgh, mgw = V_GRID_H // V_MERGE, V_GRID_W // V_MERGE  # 16, 16
    t_idx = torch.zeros(mgh * mgw, dtype=torch.int64)
    h_idx = torch.arange(mgh, dtype=torch.int64).view(-1, 1).expand(mgh, mgw).flatten()
    w_idx = torch.arange(mgw, dtype=torch.int64).view(1, -1).expand(mgh, mgw).flatten()
    grid_3 = torch.stack([t_idx, h_idx, w_idx], dim=0)  # [3, 256]

    pos_head = torch.arange(IMG0_START, dtype=torch.int64).view(1, -1).expand(3, -1)  # 0..21
    pos_img0 = grid_3 + IMG0_START  # max = 22 + 15 = 37
    mid_len = IMG1_START - IMG0_END  # 7
    mid_off = int(pos_img0.max().item()) + 1  # 38
    pos_mid = torch.arange(mid_len, dtype=torch.int64).view(1, -1).expand(3, -1) + mid_off  # 38..44
    pos_img1 = grid_3 + (mid_off + mid_len)  # +45, max = 60
    tail_len = bucket - IMG1_END
    tail_off = int(pos_img1.max().item()) + 1  # 61
    assert tail_off == IMG1_END - MROPE_POS_DELTA, (tail_off, IMG1_END - MROPE_POS_DELTA)
    pos_tail = torch.arange(tail_len, dtype=torch.int64).view(1, -1).expand(3, -1) + tail_off

    pos_ids = torch.cat([pos_head, pos_img0, pos_mid, pos_img1, pos_tail], dim=1)  # [3, bucket]

    inv_freq = 1.0 / (L_ROPE_THETA ** (torch.arange(0, L_HD_RAW, 2, dtype=torch.int64).float() / float(L_HD_RAW)))
    freqs = pos_ids[:, :, None].float() * inv_freq[None, None, :]  # [3, bucket, 64]
    c_raw, s_raw = freqs.cos(), freqs.sin()
    sec = list(L_MROPE_SECTION)
    c64 = torch.cat([m[i % 3] for i, m in enumerate(c_raw.split(sec, dim=-1))], dim=-1)
    s64 = torch.cat([m[i % 3] for i, m in enumerate(s_raw.split(sec, dim=-1))], dim=-1)
    cos_full = torch.cat([c64, c64], dim=-1)
    sin_signed = torch.cat([-s64, s64], dim=-1)
    return cos_full.contiguous(), sin_signed.contiguous()


def build_action_rope_1d(prefix_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 1D RoPE ``(cos_full, sin_signed)`` of shape ``[32, 128]`` fp32 for the 32 action tokens."""
    pos0 = int(prefix_len) - MROPE_POS_DELTA
    pos = torch.arange(pos0, pos0 + E_CHUNK_SIZE, dtype=torch.float32)  # [32]
    inv_freq = 1.0 / (L_ROPE_THETA ** (torch.arange(0, L_HD_RAW, 2, dtype=torch.int64).float() / float(L_HD_RAW)))
    freqs = pos[:, None] * inv_freq[None, :]  # [32, 64]
    c, s = freqs.cos(), freqs.sin()
    cos_full = torch.cat([c, c], dim=-1)
    sin_signed = torch.cat([-s, s], dim=-1)
    return cos_full.contiguous(), sin_signed.contiguous()


def build_lm_k_bias_tables(
    kbias_2_128: torch.Tensor,
    cos_full: torch.Tensor,
    sin_signed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 RoPE'd k_proj bias tables ``(T_l, D_l)`` of shape ``[2, L, 128]`` fp32.

    ``T_l = RoPE(b_k)`` (added to K_cache) and ``D_l = T_l - mean_j(T_l)`` (added to K_score for softmax).
    """
    L = cos_full.shape[0]
    bb = kbias_2_128.double()[:, None, :].expand(-1, L, -1)  # [2, L, 128]
    swapped = torch.cat([bb[..., 64:], bb[..., :64]], dim=-1)
    T = bb * cos_full.double()[None] + swapped * sin_signed.double()[None]
    D = T - T.mean(dim=1, keepdim=True)
    return T.float().contiguous(), D.float().contiguous()


def inference_times(num_steps: int, s: float = E_NOISE_S, time_shift: float = E_TIME_SHIFT) -> torch.Tensor:
    """Exact match to ``WallOSS05ActionProcessor.inference_times`` -> fp32 ``[num_steps + 1]``."""
    times = torch.linspace(0.0, 1.0, int(num_steps) + 1, dtype=torch.float32)
    if time_shift != 1.0:
        times = time_shift * times / (1.0 + (time_shift - 1.0) * times)
    return times * float(s)


def sinusoidal_time_embedding(timesteps: torch.Tensor, hidden_size: int = E_HIDDEN) -> torch.Tensor:
    """Exact match to ``WallOSS05SinusoidalEmbedding`` -> fp32 ``[N, hidden_size]``."""
    half = hidden_size // 2
    exponent = math.log(10000.0) / float(half - 1)
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-exponent))
    angles = timesteps.float()[:, None] * freqs[None, :]
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


def choose_bucket(n_tokens: int, buckets: Sequence[int] = SUPPORTED_PROMPT_BUCKETS) -> int:
    for b in buckets:
        if n_tokens <= b:
            return int(b)
    raise ValueError(f"Prefix length {n_tokens} exceeds largest bucket {buckets[-1]} (never truncated)")


# ------------------------------------------------------------------ Fast Exact Host Preprocessor & Postprocessor
class WallOSS05Preprocessor:
    """Fast, exact host preprocessor & postprocessor matching official LeRobot ``wall_oss_05`` bit-for-bit."""

    def __init__(
        self,
        *,
        checkpoint_dir: str | Path,
        state_q01: torch.Tensor,
        state_q99: torch.Tensor,
        action_q01: torch.Tensor,
        action_q99: torch.Tensor,
    ) -> None:
        from tokenizers import Tokenizer

        self.checkpoint_dir = str(checkpoint_dir)
        self._tok = Tokenizer.from_file(os.path.join(self.checkpoint_dir, "tokenizer.json"))
        self.state_q01 = state_q01.detach().float().cpu().numpy().reshape(E_STATE_DIM)
        self.state_q99 = state_q99.detach().float().cpu().numpy().reshape(E_STATE_DIM)
        st_denom = self.state_q99 - self.state_q01
        self._state_denom = np.where(st_denom == 0.0, 1.0, st_denom).astype(np.float32)

        self.action_q01 = action_q01.detach().float().cpu().numpy().reshape(1, E_ACTION_DIM)
        self.action_q99 = action_q99.detach().float().cpu().numpy().reshape(1, E_ACTION_DIM)
        self._action_denom = (self.action_q99 - self.action_q01).astype(np.float32)

        self._bins = np.linspace(-1.0, 1.0, 513)[:-1]

        vgeom = build_vision_geometry()
        self._patch_perm = vgeom["patch_perm"]  # [1024]
        rev = vgeom["reverse"].numpy().astype(np.uint32)
        self._rev_cam0_u32 = rev | np.uint32(IMG_SENTINEL_BIT)
        self._rev_cam1_u32 = (rev + np.uint32(V_N_IMG_CAM)) | np.uint32(IMG_SENTINEL_BIT)

        # Pre-tokenize fixed prompt prefix (before img0) and middle (between img0 and img1) once!
        head_str = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nObservation: front view: <|vision_start|>"
        )
        mid_str = "<|vision_end|> right wrist view: <|vision_start|>"
        self._head_ids = np.asarray(self._tok.encode(head_str, add_special_tokens=True).ids, dtype=np.uint32)
        self._mid_ids = np.asarray(self._tok.encode(mid_str, add_special_tokens=True).ids, dtype=np.uint32)
        assert len(self._head_ids) == IMG0_START, len(self._head_ids)
        assert len(self._mid_ids) == IMG1_START - IMG0_END, len(self._mid_ids)

        # Pre-tokenize static prefix head + image sentinels [0..540] once!
        self._fixed_541 = np.empty((IMG1_END,), dtype=np.uint32)
        self._fixed_541[:IMG0_START] = self._head_ids
        self._fixed_541[IMG0_START:IMG0_END] = self._rev_cam0_u32
        self._fixed_541[IMG0_END:IMG1_START] = self._mid_ids
        self._fixed_541[IMG1_START:IMG1_END] = self._rev_cam1_u32

        # Pre-allocate reusable staging buffers
        self._pix_buf = torch.zeros(V_M * TILE, V_KP * TILE, dtype=torch.bfloat16)
        self._pmask_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._act_rope_cache: Dict[int, torch.Tensor] = {}
        self._tail_prefix_cache: Dict[str, np.ndarray] = {}

    def _to_rgb_448_u8(self, img: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(img, torch.Tensor):
            t = img.detach().cpu()
            if t.ndim == 4:
                t = t[-1]
            if t.ndim == 3 and t.shape[0] in (1, 3, 4):
                t = t.permute(1, 2, 0)
            if t.dtype.is_floating_point:
                t = t.clamp(0.0, 1.0).mul(255.0).round()
            arr = t.to(torch.uint8).numpy()
        else:
            arr = np.asarray(img)
            if arr.ndim == 4:
                arr = arr[-1]
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                arr = np.transpose(arr, (1, 2, 0))
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr, 0.0, 1.0) * 255.0
                arr = np.rint(arr).astype(np.uint8)
            elif arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)

        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
        if arr.shape[0] != V_IMG_H or arr.shape[1] != V_IMG_W:
            arr = np.asarray(Image.fromarray(arr).resize((V_IMG_W, V_IMG_H)), dtype=np.uint8)
        return np.ascontiguousarray(arr)

    def preprocess_images_to_patches(self, images: Sequence[np.ndarray | torch.Tensor]) -> torch.Tensor:
        """2 RGB images ``[face_view, right_wrist_view]`` -> ``[2048, 608]`` bf16 window-order raw uint8 patches.

        Since uint8 integers 0..255 are 100% EXACT in bfloat16 and rescale/mean/std are folded in fp64 into
        ``patch_embed``, this matches ``Qwen2VLImageProcessor`` + ``Conv3d`` bit-for-bit with <0.3 ms overhead!
        """
        if len(images) != V_N_CAM:
            raise ValueError(f"Expected exactly {V_N_CAM} camera images, got {len(images)}")
        for ci in range(V_N_CAM):
            arr = self._to_rgb_448_u8(images[ci])  # [448, 448, 3] uint8
            x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, 448, 448] uint8
            # Exact patch order matching Qwen2VLImageProcessor:
            #   (C=3, mgh=16, merge=2, patch=14, mgw=16, merge=2, patch=14) -> (16, 16, 2, 2, 3, 14, 14)
            p = (
                x.view(3, V_GRID_H // V_MERGE, V_MERGE, V_PATCH, V_GRID_W // V_MERGE, V_MERGE, V_PATCH)
                .permute(1, 4, 2, 5, 0, 3, 6)
                .reshape(V_N_PATCH_CAM, V_KP_RAW)
            )
            r0 = ci * V_N_PATCH_CAM
            self._pix_buf[r0 : r0 + V_N_PATCH_CAM, :V_KP_RAW].copy_(
                p.index_select(0, self._patch_perm).to(torch.bfloat16)
            )
        return self._pix_buf

    def discretize_state(self, state: np.ndarray | torch.Tensor | Sequence[float]) -> np.ndarray:
        """Normalize state via q01/q99 (eps=1.0), clamp [-1, 1], zero-pad to 26D, and digitize to 512 bins."""
        arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if arr.size > E_STATE_DIM:
            raise ValueError(f"State dim {arr.size} exceeds max_state_dim={E_STATE_DIM}")
        if arr.size < E_STATE_DIM:
            padded = np.zeros(E_STATE_DIM, dtype=np.float32)
            padded[: arr.size] = arr
            arr = padded
        norm = np.clip(2.0 * (arr - self.state_q01) / self._state_denom - 1.0, -1.0, 1.0)
        return np.asarray(np.digitize(norm, bins=self._bins), dtype=np.int64) - 1

    def build_prefix_inputs(
        self,
        instruction: str,
        state: np.ndarray | torch.Tensor | Sequence[float],
        *,
        prompt_bucket: Optional[int] = None,
        available_buckets: Sequence[int] = SUPPORTED_PROMPT_BUCKETS,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Build exact Stage 2 & Stage 3 host tensors for ``(instruction, state)``.

        Returns:
          - ``tok_i32``: ``[1, bucket]`` int32 (image slots carry ``0x80000000 | img_row`` sentinels!)
          - ``exp_pmask``: ``[32, bucket]`` bf16 (``0.0`` for ``0..prefix_len-1``, ``-1e4`` for pad)
          - ``act_rope``: ``[8 * 32, 32]`` bf16 TILE (4 cos tiles + 4 sin_signed tiles for the 32 action tokens)
          - ``bucket``: selected compiled prompt bucket
          - ``prefix_len``: exact valid prefix token count
        """
        task = str(instruction)
        if not task.strip():
            raise ValueError("Instruction must be non-empty")

        # Tokenize static tail-before-proprio (cached per task!) + dynamic discrete proprio + static suffix
        disc = self.discretize_state(state)
        proprio_str = " ".join(str(int(v)) for v in disc)
        tail_str = (
            f"<|vision_end|>\nInstruction: {task}\n"
            f"Predict the next action in robot action.\n"
            f"Proprioception: {proprio_str}\n"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        tail_ids = np.asarray(self._tok.encode(tail_str, add_special_tokens=True).ids, dtype=np.uint32)
        n_prefix = IMG1_END + len(tail_ids)

        bkt = choose_bucket(n_prefix, available_buckets) if prompt_bucket is None else int(prompt_bucket)
        if bkt not in available_buckets:
            raise ValueError(f"Requested prompt_bucket={bkt} not in resident buckets {list(available_buckets)}")
        if n_prefix > bkt:
            raise ValueError(f"Prefix length {n_prefix} exceeds requested prompt_bucket={bkt}")

        tok_u32 = np.full((bkt,), PAD_TOKEN_ID, dtype=np.uint32)
        tok_u32[:IMG1_END] = self._fixed_541
        tok_u32[IMG1_END:n_prefix] = tail_ids

        pmask = self._pmask_cache.get((bkt, n_prefix))
        if pmask is None:
            m = torch.full((TILE, bkt), -1e4, dtype=torch.bfloat16)
            m[:, :n_prefix] = 0.0
            pmask = m.contiguous()
            self._pmask_cache[(bkt, n_prefix)] = pmask

        act_rope = self._act_rope_cache.get(n_prefix)
        if act_rope is None:
            c, s = build_action_rope_1d(n_prefix)  # [32, 128] fp32
            ct = c.reshape(TILE, L_HD, TILE).permute(1, 0, 2)  # [4, 32, 32]
            st = s.reshape(TILE, L_HD, TILE).permute(1, 0, 2)  # [4, 32, 32]
            act_rope = torch.cat([ct, st], dim=0).reshape(8 * TILE, TILE).to(torch.bfloat16).contiguous()
            if len(self._act_rope_cache) >= 256:
                self._act_rope_cache.clear()
            self._act_rope_cache[n_prefix] = act_rope

        return torch.from_numpy(tok_u32.view(np.int32).reshape(1, bkt).copy()), pmask, act_rope, bkt, n_prefix

    def unnormalize_actions(self, actions_norm: torch.Tensor | np.ndarray, action_dim: int = E_ACTION_DIM) -> np.ndarray:
        """Exact Wall-OSS-0.5 quantile unnormalization (``eps=0.0``): ``(a + 1) * (q99 - q01) / 2 + q01``."""
        arr = (
            actions_norm.detach().float().cpu().numpy()
            if isinstance(actions_norm, torch.Tensor)
            else np.asarray(actions_norm, dtype=np.float32)
        )
        if arr.ndim == 3:
            arr = arr[0]
        arr = arr[:E_CHUNK_SIZE, :E_ACTION_DIM]
        out = (arr + 1.0) * self._action_denom * 0.5 + self.action_q01
        return out[:, :action_dim].astype(np.float32, copy=False)
