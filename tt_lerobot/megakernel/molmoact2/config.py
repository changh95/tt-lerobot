"""MolmoAct2 architecture constants, Compiled vs Runtime presets, and exact LeRobot preprocessing.

Matches ``allenai/MolmoAct2-LIBERO-LeRobot`` (25L SigLIP-1152 + 2x2 AttnPool + SwiGLU Projector +
36L Qwen3-4B VLM + 36L Flow-Matching AdaLN Action Expert):
  - Stage 1 (``MOLMO_VISION``): 25L SigLIP-1152 (378x378 -> 27x27=729 patches/cam padded to 768,
    hidden=1152, 16 heads, head_dim=72->96, MLP=4304->4352, gelu_pytorch_tanh, LN eps=1e-6;
    concatenates layer 24 and layer 18 -> 2304) + 2x2 masked attention pooling (196 tokens/cam,
    16 heads x 72, fp32 softmax) + SwiGLU projector (1152 -> 9728 -> 2560, folding ``wte[image_patch_id]``
    additive embedding directly as output bias).
  - Stage 2 (``MOLMO_PREFIX``): Interleaved Text & Vision embedding + 36L Qwen3-4B VLM (hidden=2560,
    H_Q=32, H_KV=8, GQA=4:1, head_dim=128, QK-RMSNorm, RoPE theta=5e6, SwiGLU MLP=9728, pre-RMSNorm
    eps=1e-6, causal + image-block bidirectional mask) -> 36 per-layer K/V caches [P, 1024].
  - Stage 3 (``MOLMO_EXPERT``): One-time 36-layer Context KV projection (1024 -> 768 + RMSNorm(768) +
    per-head k_norm RMSNorm(96)) + runtime ``N`` Euler steps (``1..16``, ``dt = +1/N``, read from
    fixed-address 64-byte DRAM ``ctrl`` buffer inside the captured Metal trace, zero recapture!) of
    action_embed (32 -> 768) + 36L ActionExpertBlock (hidden=768, 8 heads, head_dim=96, AdaLN-Zero
    9-way modulation from precomputed ``mod_tab``, self-attn with QK-RMSNorm + exact 96D split-half
    RoPE via ``P_ROT96``, cross-attn with Q-RMSNorm over layer K/V cache, SwiGLU MLP=3072) +
    final_layer (768 -> 32, masked to active action dims ``0..6``).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms
from transformers.image_utils import PILImageResampling

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
IMG_SIZE = 378
PATCH_SIZE = 14
PATCHES_PER_SIDE = IMG_SIZE // PATCH_SIZE  # 27
PATCHES_PER_CAM = PATCHES_PER_SIDE * PATCHES_PER_SIDE  # 729
POOL_SIDE = (PATCHES_PER_SIDE + 1) // 2  # 14
TOKENS_PER_CAM = POOL_SIDE * POOL_SIDE  # 196

# Stage 1: 25L SigLIP-1152 (vit_layers = (-3, -9) out of 27 -> layers 24 & 18) + Pool2D + SwiGLU Projector
S_M_VALID = 23  # ceil(729 / 32) = 23 row tiles (tile 22 has 25 valid rows: 0..24, 25..31 masked)
S_M = 24  # padded to 8 bands * 3 rows/band = 24 row tiles (768 rows)
S_R = 8
S_RPB = 3
S_KP_RAW = 3 * PATCH_SIZE * PATCH_SIZE  # 588
S_KP = 19  # 588 padded to 608 = 19 tiles
S_HIDDEN = 1152
S_D = S_HIDDEN // TILE  # 36
S_HEADS = 16
S_HD_RAW = 72
S_HD_PAD = 96
S_HD = S_HD_PAD // TILE  # 3
S_DCTX = S_HEADS * S_HD  # 48 (1536)
S_NQKV = 3 * S_DCTX  # 144 (4608)
S_I_RAW = 4304
S_I_PAD = 4352
S_I = S_I_PAD // TILE  # 136
S_L = 25  # layers 0..24 (saving layer 18 and layer 24)
S_L_EARLY = 18
S_L_LATE = 24
S_LN_EPS = 1e-6
S_Q_SCALE = 1.0 / math.sqrt(float(S_HD_RAW))

# Stage 1 Adapter: Pool2D (2304 -> 1152) + SwiGLU Projector (1152 -> 9728 -> 2560)
P_M = 7  # ceil(196 / 32) = 7 row tiles (224 rows; rows 0..195 valid)
P_SLOTS = 4  # 2x2 pooling slots
P_POOL_MT = P_SLOTS * P_M  # 28 row tiles (896 rows)
P_IN_D = 2 * S_D  # 72 (2304)
P_PROJ_I = 9728 // TILE  # 304

# Stage 2: 36L Qwen3-4B VLM Prefix
V_HIDDEN = 2560
V_D = V_HIDDEN // TILE  # 80
V_HQ = 32
V_HKV = 8
V_GQA = V_HQ // V_HKV  # 4
V_HD_RAW = 128
V_HD = V_HD_RAW // TILE  # 4
V_NQ = V_HQ * V_HD  # 128 (4096)
V_NKV = V_HKV * V_HD  # 32 (1024)
V_NQKV = V_NQ + 2 * V_NKV  # 192 (6144)
V_INTER = 9728
V_I = V_INTER // TILE  # 304
V_L = 36
V_RMS_EPS = 1e-6
V_Q_SCALE = 1.0 / math.sqrt(float(V_HD_RAW))
V_ROPE_THETA = 5_000_000.0
BASE_VOCAB_SIZE = 154624
ADDITIONAL_VOCAB_SIZE = 128
TOTAL_VOCAB_SIZE = BASE_VOCAB_SIZE + ADDITIONAL_VOCAB_SIZE  # 154752

# Special token IDs from allenai/MolmoAct2-LIBERO config.json
BOS_TOKEN_ID = 151645
EOS_TOKEN_ID = 151645
PAD_TOKEN_ID = 151643
IMAGE_START_TOKEN_ID = 154624
IMAGE_END_TOKEN_ID = 154625
IMAGE_PATCH_ID = 154626
IMAGE_COL_ID = 154627
LOW_RES_IMAGE_START_TOKEN_ID = 154628
IMAGE_LOW_RES_ID = 154630
FRAME_START_TOKEN_ID = 154631
FRAME_END_TOKEN_ID = 154632
ACTION_OUTPUT_TOKEN_ID = 151931
ACTION_START_TOKEN_ID = 151932
ACTION_END_TOKEN_ID = 151933
STATE_START_TOKEN_ID = 151673
STATE_END_TOKEN_ID = 151674
STATE_TOKEN_START_ID = 151675
NUM_STATE_TOKENS = 256
IMG_SENTINEL_BIT = 0x80000000

# Stage 3: 36L MolmoAct2 Flow-Matching Action Expert
E_HIDDEN = 768
E_D = E_HIDDEN // TILE  # 24
E_HEADS = 8
E_HD_RAW = 96
E_HD = E_HD_RAW // TILE  # 3
E_NATT = E_HEADS * E_HD  # 24 (768)
E_I = 3072 // TILE  # 96
E_L = 36
E_RMS_EPS = 1e-6
E_Q_SCALE = 1.0 / math.sqrt(float(E_HD_RAW))
E_ROPE_BASE = 10_000.0
E_TIMESTEP_DIM = 256
E_MOD_VECS_PER_STEP = E_L * 9 + 2  # 326 vectors of dim 768 per Euler step

CHUNK_SIZE = 10
N_ACTION_STEPS = 10
MAX_ACTION_DIM = 32
ENV_ACTION_DIM = 7
MAX_NUM_STEPS = 16
DEFAULT_NUM_STEPS = 8  # num_flow_timesteps=8 in allenai/MolmoAct2-LIBERO-LeRobot

# Compiled prompt buckets = total prefix token capacity P (multiple of 32):
#   512 (PT=16): fits 392 image patches + up to 120 text/state tokens (ALL 10 LIBERO-Spatial tasks: 492..497!)
#   576 (PT=18): fits 392 image patches + up to 184 text/state tokens
#   640 (PT=20): fits 392 image patches + up to 248 text/state tokens
SUPPORTED_PROMPT_BUCKETS = (512, 576, 640)
SUPPORTED_ACTION_BUCKETS = (32,)

DEFAULT_SETUP_TYPE = "single franka robotic arm in libero"
DEFAULT_CONTROL_MODE = "delta end-effector pose"

ACTION_OUTPUT_TOKEN = "<action_output>"
STATE_START_TOKEN = "<state_start>"
STATE_END_TOKEN = "<state_end>"
STATE_TOKEN_PREFIX = "<state_"
SETUP_START_TOKEN = "<setup_start>"
SETUP_END_TOKEN = "<setup_end>"
CONTROL_START_TOKEN = "<control_start>"
CONTROL_END_TOKEN = "<control_end>"

_QUESTION_TRAILING_SENTENCE_PUNCTUATION = ".,!?;:,\u2026"
_QUESTION_TRAILING_CLOSERS = "\"'\u201d\u2019)]}"
_QUESTION_SURROUNDING_DELIMITERS = "\"'`\u201c\u201d\u2018\u2019[](){}"
_QUESTION_PREFIX_PATTERNS = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"^(?:task|instruction|language[_ ]instruction|goal)\s*[:\-]\s*",
        r"^(?:the\s+task\s+is\s+to|your\s+task\s+is\s+to)\s+",
    )
)


@dataclass(frozen=True)
class MolmoAct2CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        """Total prefix sequence capacity P (512, 576, or 640)."""
        return int(self.prompt_bucket)

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def rt(self) -> int:
        return self.action_row_bucket // TILE

    @property
    def rpb_vlm(self) -> int:
        """VLM rows per band: 2 for PT=16 (8 bands, 0 pad) and PT=18 (9 bands, 0 pad!), 3 for PT=20 (7 bands)."""
        return 2 if self.pt <= 18 else 3

    @property
    def nb_vlm(self) -> int:
        return (self.pt + self.rpb_vlm - 1) // self.rpb_vlm

    @property
    def mt_vlm(self) -> int:
        return self.nb_vlm * self.rpb_vlm


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 512,
    action_row_bucket: int = 32,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> MolmoAct2CompiledPreset:
    if num_cameras not in (1, 2, 3):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1..3)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return MolmoAct2CompiledPreset(
        name=f"c{num_cameras}_p{prompt_bucket}_s{action_row_bucket}",
        grid_x=grid_x,
        grid_y=grid_y,
        num_cameras=num_cameras,
        prompt_bucket=prompt_bucket,
        action_row_bucket=action_row_bucket,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
    )


@dataclass
class MolmoAct2RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via fixed-address DRAM buffers (zero trace recapture)."""

    num_steps: int = DEFAULT_NUM_STEPS
    dt: float = 1.0 / float(DEFAULT_NUM_STEPS)
    prompt_bucket: int = 512
    seed: Optional[int] = None
    chunk_size: int = CHUNK_SIZE


# ------------------------------------------------------------------ exact image, pooling, & RoPE helpers
def preprocess_image_to_im2col(img_rgb_u8_or_f32: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Exact match to ``MolmoAct2ImageProcessor`` (``crop_mode='resize'``, 378x378, patch 14).

    Returns ``[768, 608]`` fp32 (rows 0..728 = 27x27 patches in exact HWC patch order
    ``[14, 14, 3]`` zero-padded 588 -> 608; rows 729..767 = 0).
    """
    if isinstance(img_rgb_u8_or_f32, np.ndarray):
        arr = np.ascontiguousarray(img_rgb_u8_or_f32)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(arr)
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img_rgb_u8_or_f32
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)

    if t.dtype != torch.uint8:
        tf = t.to(torch.float32)
        if tf.numel() > 0 and float(tf.max()) <= 1.0:
            tf = tf * 255.0
        t = tf.clamp(0.0, 255.0).to(torch.uint8)

    resized = torchvision.transforms.Resize(
        [IMG_SIZE, IMG_SIZE],
        PILImageResampling.BILINEAR,
        antialias=False,
    )(t)
    # Match MolmoAct2VisionBackbone canonical uint8 -> [-1, 1] grid exactly
    x = resized.clamp(0, 255).to(torch.float32) / 255.0
    x = x * 2.0 - 1.0  # [3, 378, 378]
    # Exact HWC patch flattening matching batch_pixels_to_patches: [27, 14, 27, 14, 3] -> [729, 588]
    hwc = x.permute(1, 2, 0).contiguous()  # [378, 378, 3]
    patches = (
        hwc.reshape(PATCHES_PER_SIDE, PATCH_SIZE, PATCHES_PER_SIDE, PATCH_SIZE, 3)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .reshape(PATCHES_PER_CAM, S_KP_RAW)
    )
    out = torch.zeros(S_M * TILE, S_KP * TILE, dtype=torch.float32)
    out[:PATCHES_PER_CAM, :S_KP_RAW] = patches
    return out


def build_pool2d_static_tensors() -> Tuple[torch.Tensor, torch.Tensor]:
    """Static ``2x2`` pooling tensors for ``27x27 -> 14x14`` (196 tokens padded to 224 = 7 row tiles).

    Returns:
      - ``pool_invcnt``: ``[7 * 32, 32]`` bf16 (col-broadcast ``1/count`` for valid tokens 0..195, 0 for 196..223)
      - ``pool_mask``: ``[7 * 4 * 32, 32]`` bf16 (for row tile r in 0..6, slot j in 0..3: 0.0 if valid else -1e4)
    """
    invcnt = torch.zeros(P_M * TILE, TILE, dtype=torch.float32)
    pmask = torch.full((P_M, P_SLOTS, TILE, TILE), -1e4, dtype=torch.float32)
    for pr in range(POOL_SIDE):
        for pc in range(POOL_SIDE):
            idx = pr * POOL_SIDE + pc
            r_tile = idx // TILE
            r_in = idx % TILE
            v0 = True
            v1 = (2 * pc + 1) < PATCHES_PER_SIDE
            v2 = (2 * pr + 1) < PATCHES_PER_SIDE
            v3 = v1 and v2
            cnt = int(v0) + int(v1) + int(v2) + int(v3)
            invcnt[idx, :] = 1.0 / float(cnt)
            for j, v in enumerate((v0, v1, v2, v3)):
                if v:
                    pmask[r_tile, j, r_in, :] = 0.0
    # Padded rows 196..223 attend slot 0 so softmax never sees all -1e4 -> NaN
    for idx in range(TOKENS_PER_CAM, P_M * TILE):
        pmask[idx // TILE, 0, idx % TILE, :] = 0.0
    return invcnt.to(torch.bfloat16).contiguous(), pmask.reshape(P_M * P_SLOTS * TILE, TILE).to(torch.bfloat16).contiguous()


def build_qwen3_rope_cos_sin_signed(
    positions: torch.Tensor,
    *,
    head_dim: int = V_HD_RAW,
    theta: float = V_ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact MolmoAct2 / Qwen3 split-half RoPE ``(cos_full, sin_signed)`` of shape ``[L, head_dim]`` fp32.

    For ``head_dim = 128`` (4 tiles):
      ``out[:64] = x[:64] * cos[:64] + x[64:] * sin_signed[:64]``  (``sin_signed[:64] = -sin``)
      ``out[64:] = x[64:] * cos[64:] + x[:64] * sin_signed[64:]``  (``sin_signed[64:] = +sin``)
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    c = torch.cos(freqs)
    s = torch.sin(freqs)
    return torch.cat([c, c], dim=-1).contiguous(), torch.cat([-s, s], dim=-1).contiguous()


def build_expert_rope_96(seq_len: int = TILE) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``ActionExpertRotaryEmbedding(head_dim=96, base=10000.0)`` + constant ``P_ROT96`` matrix.

    Because ``half_dim = 48`` is 1.5 tiles, we compute ``rotate_half_96(x) = x @ P_ROT96``
    where ``P_ROT96`` is a constant ``[96, 96]`` matrix of ``{0, +1, -1}``:
      ``(x @ P_ROT96)[0:48]  = -x[48:96]``
      ``(x @ P_ROT96)[48:96] = +x[0:48]``
    Then ``RoPE(x) = x * cos_96 + (x @ P_ROT96) * sin_96`` is 100% exact on 32x32 tiles!
    """
    half = E_HD_RAW // 2  # 48
    inv_freq = 1.0 / (E_ROPE_BASE ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [32, 48]
    c = freqs.cos()
    s = freqs.sin()
    cos_96 = torch.cat([c, c], dim=-1).contiguous()  # [32, 96]
    sin_96 = torch.cat([s, s], dim=-1).contiguous()  # [32, 96]

    p_rot = torch.zeros(E_HD_RAW, E_HD_RAW, dtype=torch.float32)
    for j in range(half):
        p_rot[j + half, j] = -1.0
        p_rot[j, j + half] = 1.0
    return cos_96, sin_96, p_rot


def build_expert_self_mask(chunk_size: int = CHUNK_SIZE) -> torch.Tensor:
    """Bidirectional self-attention mask ``[32, 32]`` bf16: valid keys ``0..chunk_size-1`` = 0.0, pad = -1e4."""
    m = torch.full((TILE, TILE), -1e4, dtype=torch.float32)
    m[:, :chunk_size] = 0.0
    return m.to(torch.bfloat16).contiguous()


def build_action_dim_mask(action_dim: int = ENV_ACTION_DIM) -> torch.Tensor:
    """``[32, 32]`` fp32 tile with 1.0 on active cols ``0..action_dim-1`` and rows ``0..CHUNK_SIZE-1``, 0.0 elsewhere."""
    m = torch.zeros(TILE, TILE, dtype=torch.float32)
    m[:CHUNK_SIZE, :action_dim] = 1.0
    return m


# ------------------------------------------------------------------ exact text & state preprocessing
def normalize_question_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return ""
    previous = None
    while normalized and normalized != previous:
        previous = normalized
        normalized = normalized.strip().strip(_QUESTION_SURROUNDING_DELIMITERS).strip()
        for pattern in _QUESTION_PREFIX_PATTERNS:
            normalized = pattern.sub("", normalized, count=1).strip()
        normalized = normalized.rstrip(_QUESTION_TRAILING_SENTENCE_PUNCTUATION).rstrip()
        normalized = normalized.rstrip(_QUESTION_TRAILING_CLOSERS).rstrip()
        normalized = normalized.rstrip(_QUESTION_TRAILING_SENTENCE_PUNCTUATION).rstrip()
    chunks = [chunk.strip() for chunk in re.split(r"[.!?]+", normalized) if chunk.strip()]
    if len(chunks) > 1:
        normalized = "; ".join(chunks)
    return normalized.lower()


def _wrap_setup_text(setup_type: str, add_setup_tokens: bool) -> str:
    setup_type = str(setup_type or "")
    if setup_type.startswith(SETUP_START_TOKEN) and setup_type.endswith(SETUP_END_TOKEN):
        return setup_type
    if not setup_type or not add_setup_tokens:
        return setup_type
    return f"{SETUP_START_TOKEN}{setup_type}{SETUP_END_TOKEN}"


def _wrap_control_text(control_mode: str, add_control_tokens: bool) -> str:
    control_mode = str(control_mode or "")
    if control_mode.startswith(CONTROL_START_TOKEN) and control_mode.endswith(CONTROL_END_TOKEN):
        return control_mode
    if not control_mode or not add_control_tokens:
        return control_mode
    return f"{CONTROL_START_TOKEN}{control_mode}{CONTROL_END_TOKEN}"


def build_discrete_state_string(state_norm: np.ndarray, num_state_tokens: int = NUM_STATE_TOKENS) -> str:
    arr = np.asarray(state_norm, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    scaled = (arr + 1.0) / 2.0 * float(num_state_tokens - 1)
    token_ids = np.clip(np.rint(scaled).astype(np.int64), 0, int(num_state_tokens) - 1).reshape(-1)
    return f"{STATE_START_TOKEN}{''.join(f'{STATE_TOKEN_PREFIX}{int(t)}>' for t in token_ids)}{STATE_END_TOKEN}"


class MolmoAct2Preprocessor:
    """Exact standalone LeRobot MolmoAct2 preprocessor & postprocessor.

    Matches ``allenai/MolmoAct2-LIBERO-LeRobot``'s ``policy_preprocessor.json`` &
    ``policy_postprocessor.json`` bit-for-bit:
      - Masked quantile state normalization (dims 0..6 quantized via q01/q99, dim 7 passthrough) + clamp [-1, 1]
      - 256-bin state discretization ``<state_start><state_i>...<state_end>``
      - Exact setup/control prompt template + image placeholder expansion (``<im_start>`` + 196x``<im_patch>`` + ``<im_end>`` per camera)
      - Exact ``token_type_ids`` bidirectional image attention mask (or optional causal-only)
      - Action clamp [-1, 1] + masked quantile unnormalization (dims 0..5 via q01/q99, dim 6 gripper passthrough)
    """

    def __init__(
        self,
        *,
        tokenizer_dir: str | Path,
        state_q01: Optional[torch.Tensor] = None,
        state_q99: Optional[torch.Tensor] = None,
        state_mask: Optional[torch.Tensor] = None,
        action_q01: Optional[torch.Tensor] = None,
        action_q99: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        num_cameras: int = 2,
        action_dim: int = ENV_ACTION_DIM,
        setup_type: str = DEFAULT_SETUP_TYPE,
        control_mode: str = DEFAULT_CONTROL_MODE,
        add_setup_tokens: bool = True,
        add_control_tokens: bool = True,
        normalize_language: bool = True,
        num_state_tokens: int = NUM_STATE_TOKENS,
        bidirectional_image_attn: bool = True,
        eps: float = 1e-8,
    ) -> None:
        from transformers import Qwen2Tokenizer

        self.tokenizer_dir = Path(tokenizer_dir)
        self.tokenizer = Qwen2Tokenizer.from_pretrained(str(self.tokenizer_dir))
        self.num_cameras = int(num_cameras)
        self.action_dim = int(action_dim)
        self.setup_type = str(setup_type)
        self.control_mode = str(control_mode)
        self.add_setup_tokens = bool(add_setup_tokens)
        self.add_control_tokens = bool(add_control_tokens)
        self.normalize_language = bool(normalize_language)
        self.num_state_tokens = int(num_state_tokens)
        self.bidirectional_image_attn = bool(bidirectional_image_attn)
        self.eps = float(eps)

        self.state_q01 = state_q01.float().numpy() if state_q01 is not None else None
        self.state_q99 = state_q99.float().numpy() if state_q99 is not None else None
        self.state_mask = state_mask.bool().numpy() if state_mask is not None else None
        self.action_q01 = action_q01.float().numpy() if action_q01 is not None else None
        self.action_q99 = action_q99.float().numpy() if action_q99 is not None else None
        self.action_mask = action_mask.bool().numpy() if action_mask is not None else None

        self._image_token_id_set = {
            IMAGE_PATCH_ID,
            IMAGE_COL_ID,
            IMAGE_START_TOKEN_ID,
            LOW_RES_IMAGE_START_TOKEN_ID,
            FRAME_START_TOKEN_ID,
            IMAGE_END_TOKEN_ID,
            FRAME_END_TOKEN_ID,
            IMAGE_LOW_RES_ID,
        }
        # Pre-tokenize static prefix / middle / suffix parts so per-step tokenization is <0.05 ms!
        self._setup_text = _wrap_setup_text(self.setup_type, self.add_setup_tokens)
        self._control_text = _wrap_control_text(self.control_mode, self.add_control_tokens)
        self._prompt_template_cache: Dict[str, Tuple[List[int], List[int]]] = {}
        self._mask_rope_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

    def normalize_state(self, state: np.ndarray | torch.Tensor | Sequence[float]) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if self.state_q01 is not None and self.state_q99 is not None:
            n = min(arr.size, self.state_q01.size)
            q01 = self.state_q01[:n]
            q99 = self.state_q99[:n]
            denom = np.where(np.abs(q99 - q01) < self.eps, self.eps, q99 - q01)
            norm = 2.0 * (arr[:n] - q01) / denom - 1.0
            if self.state_mask is not None:
                m = self.state_mask[:n]
                out = np.where(m, np.clip(norm, -1.0, 1.0), arr[:n])
            else:
                out = np.clip(norm, -1.0, 1.0)
            return out.astype(np.float32, copy=False)
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

    def _get_prefix_and_suffix_ids(self, instruction: str) -> Tuple[List[int], List[int]]:
        """Tokenize the parts BEFORE and AFTER the discrete state tokens (cached per instruction!)."""
        task = normalize_question_text(instruction) if self.normalize_language else str(instruction)
        cached = self._prompt_template_cache.get(task)
        if cached is not None:
            return cached

        # Build the exact single-crop (resize mode, use_single_crop_col_tokens=False) image block:
        # <im_start> + 196 * <im_patch> + <im_end>
        img_block_ids = [IMAGE_START_TOKEN_ID] + [IMAGE_PATCH_ID] * TOKENS_PER_CAM + [IMAGE_END_TOKEN_ID]

        prefix_ids: List[int] = [BOS_TOKEN_ID]
        if self.num_cameras == 1:
            prefix_ids.extend(img_block_ids)
        else:
            for idx in range(self.num_cameras):
                prefix_ids.extend(self.tokenizer.encode(f"Image {idx + 1}", add_special_tokens=False))
                prefix_ids.extend(img_block_ids)

        before_state = (
            f"<|im_start|>user\nThe task is to {task}. The setup is {self._setup_text}. "
            f"The current state of the robot is "
        )
        after_state = (
            f". The expected control mode is {self._control_text}. "
            f"Given these, what action should the robot take to complete the task?"
            f"<|im_end|>\n<|im_start|>assistant\n{ACTION_OUTPUT_TOKEN}"
        )
        prefix_ids.extend(self.tokenizer.encode(before_state, add_special_tokens=False))
        suffix_ids = self.tokenizer.encode(after_state, add_special_tokens=False)
        res = (prefix_ids, suffix_ids)
        self._prompt_template_cache[task] = res
        return res

    def tokenize(
        self,
        instruction: str,
        state: np.ndarray | torch.Tensor | Sequence[float],
    ) -> Tuple[List[int], List[int]]:
        """Build exact ``(input_ids, token_type_ids)`` matching ``MolmoAct2PackInputsProcessorStep``."""
        prefix_ids, suffix_ids = self._get_prefix_and_suffix_ids(instruction)
        state_norm = self.normalize_state(state)
        arr = np.nan_to_num(state_norm, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)
        scaled = (arr + 1.0) / 2.0 * float(self.num_state_tokens - 1)
        bins = np.clip(np.rint(scaled).astype(np.int64), 0, self.num_state_tokens - 1).reshape(-1)
        state_ids = [STATE_START_TOKEN_ID] + [STATE_TOKEN_START_ID + int(b) for b in bins] + [STATE_END_TOKEN_ID]

        ids = prefix_ids + state_ids + suffix_ids
        tt = [1 if tid in self._image_token_id_set else 0 for tid in ids]
        return ids, tt

    def build_tokens_tensor(
        self,
        ids: Sequence[int],
        preset: MolmoAct2CompiledPreset,
    ) -> torch.Tensor:
        """Build fixed-shape ``[1, P]`` int32 token tensor (fast path: no mask/RoPE rebuild!)."""
        p = preset.prefix_len
        seq_len = len(ids)
        if seq_len > p:
            raise ValueError(f"Sequence length {seq_len} exceeds compiled prompt_bucket={p}")

        tok_u32 = np.full((p,), PAD_TOKEN_ID, dtype=np.uint32)
        img_slot = 0
        for i, tid in enumerate(ids):
            if tid == IMAGE_PATCH_ID:
                tok_u32[i] = IMG_SENTINEL_BIT | img_slot
                img_slot += 1
            else:
                tok_u32[i] = tid

        expected_imgs = preset.num_cameras * TOKENS_PER_CAM
        if img_slot != expected_imgs:
            raise ValueError(f"Expected {expected_imgs} image patch tokens, found {img_slot}")
        return torch.from_numpy(tok_u32.view(np.int32).reshape(1, p).copy())

    def build_mask_rope_tensors(
        self,
        instruction: str,
        ids: Sequence[int],
        tt: Sequence[int],
        preset: MolmoAct2CompiledPreset,
    ) -> Dict[str, Any]:
        """Build and cache ``prefix_mask_2d``, ``cos_p``, ``sin_p``, ``exp_pmask`` per ``(prompt, seq_len, bucket)``."""
        p = preset.prefix_len
        seq_len = len(ids)
        cache_key = (instruction.strip(), seq_len, p)
        cached = self._mask_rope_cache.get(cache_key)
        if cached is not None:
            return cached

        tt_pad = torch.zeros(p, dtype=torch.int64)
        valid = torch.zeros(p, dtype=torch.bool)
        tt_pad[:seq_len] = torch.tensor(tt, dtype=torch.int64)
        valid[:seq_len] = True

        qi = torch.arange(p)[:, None]
        kj = torch.arange(p)[None, :]
        causal = kj <= qi
        if self.bidirectional_image_attn:
            is_img = tt_pad == 1
            can_attend_back = is_img[:, None] & is_img[None, :]
            allow_2d = valid[None, :] & (causal | can_attend_back)
        else:
            allow_2d = valid[None, :] & causal
        allow_2d[~valid, :] = False
        allow_2d[~valid, 0] = True
        prefix_mask_2d = torch.where(allow_2d, 0.0, -1e4).to(torch.bfloat16).contiguous()

        pos_p = (torch.cumsum(valid.to(torch.int64), dim=0) - 1).clamp_min(0)
        cos_p, sin_p = build_qwen3_rope_cos_sin_signed(pos_p, head_dim=V_HD_RAW, theta=V_ROPE_THETA)

        enc_valid = valid.clone()
        for i in range(seq_len):
            if int(ids[i]) == EOS_TOKEN_ID:
                enc_valid[i] = False
        exp_pmask = torch.where(enc_valid, 0.0, -1e4).to(torch.bfloat16)[None, :].expand(TILE, p).contiguous()

        res = {
            "prefix_mask_2d": prefix_mask_2d,
            "cos_p": cos_p.to(torch.bfloat16).contiguous(),
            "sin_p": sin_p.to(torch.bfloat16).contiguous(),
            "exp_pmask": exp_pmask,
            "seq_len": seq_len,
            "valid_mask": valid,
            "enc_valid": enc_valid,
        }
        self._mask_rope_cache[cache_key] = res
        return res

    def build_prefix_tensors(
        self,
        instruction: str,
        state: np.ndarray | torch.Tensor | Sequence[float],
        preset: MolmoAct2CompiledPreset,
    ) -> Dict[str, Any]:
        """Build fixed-shape Stage 2 & Stage 3 device inputs for compiled bucket ``P = preset.prefix_len``."""
        ids, tt = self.tokenize(instruction, state)
        tok_i32 = self.build_tokens_tensor(ids, preset)
        mr = self.build_mask_rope_tensors(instruction, ids, tt, preset)
        return {"tokens": tok_i32, **mr}

    def unnormalize_actions(self, actions_norm: torch.Tensor) -> np.ndarray:
        """Exact match to ``policy_postprocessor.json``: clamp [-1, 1] + masked quantile unnormalize."""
        a = actions_norm.detach().to(torch.float32).cpu().numpy()
        if a.ndim == 3:
            a = a[0]
        a = np.clip(a[:CHUNK_SIZE, : self.action_dim], -1.0, 1.0)
        if self.action_q01 is not None and self.action_q99 is not None:
            n = min(self.action_dim, self.action_q01.size)
            q01 = self.action_q01[:n]
            q99 = self.action_q99[:n]
            denom = np.where(np.abs(q99 - q01) < self.eps, 0.0, q99 - q01)
            u = (a[:, :n] + 1.0) * 0.5 * denom + q01
            if self.action_mask is not None:
                m = self.action_mask[:n]
                out = np.where(m[None, :], u, a[:, :n])
            else:
                out = u
            return out.astype(np.float32, copy=False)
        return a.astype(np.float32, copy=False)
