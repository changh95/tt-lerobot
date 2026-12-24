"""DM0.5 architecture constants, Compiled vs Runtime presets, and exact LeRobot preprocessing.

Matches ``lerobot/dm05_libero`` and ``lerobot/dm05_base`` (Gemma3-4B VLM + 1B AdaRMSNorm Action Expert):
  - Vision (Stage 1 ``DM05_VISION``):
      27L SigLIP-1152 (448x448, patch 14 -> 32x32=1024 patches/cam, 16 heads, HD=72->96, MLP=4304->4352,
      GELU-tanh, LayerNorm eps=1e-6) + PostLN + 2x2 AvgPool -> 256 tokens/cam + mm_soft_emb_norm (Gemma3 RMSNorm)
      + mm_input_projection (1152 -> 2560).
  - Prefix (Stage 2 ``DM05_PREFIX``):
      Interleaved Text (scaled by bf16(sqrt(2560))=50.5) & Vision (scale 1.0) embeddings +
      34L Gemma3-4B (H=2560, I=10240, H_Q=8, H_KV=4, HD=256, QK-Norm, 4x RMSNorm eps=1e-6, GeGLU,
      sliding RoPE theta=1e4 & full RoPE theta=1e6 linear factor=8 every 6th layer {5,11,17,23,29},
      causal + image-block bidirectional mask) -> 34 K/V caches.
  - Expert (Stage 3 ``DM05_EXPERT``):
      action_in_proj (32 -> 1024, masked by action_dim_mask) +
      34L Gemma3-1B Action Expert (H=1024, I=4096, H_Q=8, H_KV=4, HD=256, QK-Norm, AdaRMSNorm pre-attn/pre-mlp/final
      driven by sinusoidal time_mlp + per-layer modulators, post-attn/post-mlp RMSNorm, GeGLU, merged prefix+suffix
      attention, sliding/full RoPE) + action_out_proj (1024 -> 32) x runtime N Euler steps (1..16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
IMG_SIZE = 448
PATCH_SIZE = 14
PATCHES_PER_SIDE = IMG_SIZE // PATCH_SIZE  # 32
PATCHES_PER_CAM = PATCHES_PER_SIDE * PATCHES_PER_SIDE  # 1024
POOL_KERNEL = 2
TOKENS_PER_CAM = PATCHES_PER_CAM // (POOL_KERNEL * POOL_KERNEL)  # 256

# Stage 1: SigLIP-1152 (27L)
S_M = PATCHES_PER_CAM // TILE  # 32 row tiles per camera
S_R = 8  # row bands (rpb = 4)
S_KP = 19  # 3 * 14 * 14 = 588 padded to 608 = 19 tiles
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
S_L = 27
S_LN_EPS = 1e-6
S_POOL_M = TOKENS_PER_CAM // TILE  # 8 row tiles per camera after 2x2 avg pool

# Stage 2: Gemma3-4B VLM Prefix (34L)
V_HIDDEN = 2560
V_D = V_HIDDEN // TILE  # 80
V_HQ = 8
V_HKV = 4
V_GQA = V_HQ // V_HKV  # 2
V_HD_RAW = 256
V_HD = V_HD_RAW // TILE  # 8
V_NQ = V_HQ * V_HD  # 64 (2048)
V_NKV = V_HKV * V_HD  # 32 (1024)
V_NQKV = V_NQ + 2 * V_NKV  # 128 (4096)
V_INTER = 10240
V_I = V_INTER // TILE  # 320
V_L = 34
V_RMS_EPS = 1e-6
V_ATTN_SCALE = 1.0 / math.sqrt(float(V_HD_RAW))  # 0.0625
# Exact Gemma3TextScaledWordEmbedding scale: bf16(sqrt(2560)) == 50.5
V_EMB_SCALE = float(torch.tensor(math.sqrt(float(V_HIDDEN)), dtype=torch.bfloat16).item())
VOCAB_SIZE = 262208
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 2
BOI_TOKEN_ID = 255999
EOI_TOKEN_ID = 256000
IMAGE_TOKEN_ID = 262144
IMG_SENTINEL_BIT = 0x80000000

# Stage 3: Gemma3-1B AdaRMSNorm Action Expert (34L)
E_HIDDEN = 1024
E_D = E_HIDDEN // TILE  # 32
E_HQ = 8
E_HKV = 4
E_GQA = E_HQ // E_HKV  # 2
E_HD_RAW = 256
E_HD = E_HD_RAW // TILE  # 8
E_NQ = E_HQ * E_HD  # 64 (2048)
E_NKV = E_HKV * E_HD  # 32 (1024)
E_NQKV = E_NQ + 2 * E_NKV  # 128 (4096)
E_INTER = 4096
E_I = E_INTER // TILE  # 128
E_L = 34
E_RMS_EPS = 1e-6
E_ATTN_SCALE = 1.0 / math.sqrt(float(E_HD_RAW))  # 0.0625
ACTION_DIM = 32
MIN_PERIOD = 4e-3
MAX_PERIOD = 4.0

# Gemma3 layer types (34 layers, every 6th layer 5, 11, 17, 23, 29 is full_attention)
LAYER_IS_FULL: Tuple[bool, ...] = tuple(((l + 1) % 6 == 0) for l in range(V_L))
ROPE_SLIDING_THETA = 10_000.0
ROPE_FULL_THETA = 1_000_000.0
ROPE_FULL_FACTOR = 8.0
SLIDING_WINDOW = 4096

# Prompt buckets = non-image text token budget (total prefix P = num_cameras * 256 + prompt_bucket)
# For 2 cameras: l64 -> P=576 (PT=18), l128 -> P=640 (PT=20), l256 -> P=768 (PT=24)
SUPPORTED_PROMPT_BUCKETS = (64, 128, 256)
SUPPORTED_ACTION_BUCKETS = (32, 64)
MAX_NUM_STEPS = 16

OPENDM_CAMERA_LABELS: Dict[str, str] = {
    "images_1": "Head image: ",
    "images_2": "Left wrist image: ",
    "images_3": "Right wrist image: ",
    "front": "Head image: ",
    "cam_high": "Head image: ",
    "wrist": "Left wrist image: ",
    "left_wrist": "Left wrist image: ",
    "cam_left_wrist": "Left wrist image: ",
    "right_wrist": "Right wrist image: ",
    "cam_right_wrist": "Right wrist image: ",
}


@dataclass(frozen=True)
class DM05CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        """Total prefix tokens ``P = num_cameras * 256 + prompt_bucket``."""
        return self.num_cameras * TOKENS_PER_CAM + self.prompt_bucket

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def rt(self) -> int:
        return self.action_row_bucket // TILE

    @property
    def rpb_vlm(self) -> int:
        """VLM rows per band: 2 for PT <= 18 (99 active cores at l64!), 3 for PT > 18."""
        return 2 if self.pt <= 18 else 3

    @property
    def nb_vlm(self) -> int:
        """Number of VLM row bands (<= 9 with WF_Y=9)."""
        return (self.pt + self.rpb_vlm - 1) // self.rpb_vlm

    @property
    def mt_vlm(self) -> int:
        return self.nb_vlm * self.rpb_vlm


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 64,
    action_row_bucket: int = 32,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 3,
    att_fidelity: int = 3,
) -> DM05CompiledPreset:
    if num_cameras not in (1, 2):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1 or 2)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return DM05CompiledPreset(
        name=f"c{num_cameras}_l{prompt_bucket}_s{action_row_bucket}",
        grid_x=grid_x,
        grid_y=grid_y,
        num_cameras=num_cameras,
        prompt_bucket=prompt_bucket,
        action_row_bucket=action_row_bucket,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
    )


@dataclass
class DM05RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via runtime_args and fixed-address device buffers."""

    num_steps: int = 10
    dt: float = -0.1
    prompt_bucket: int = 64
    seed: Optional[int] = 0
    chunk_size: int = 10


# ------------------------------------------------------------------ exact preprocessing helpers
def preprocess_image_to_im2col(img_rgb_u8_or_f32: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Letterbox to square, resize to 448x448 (exact ``Gemma3ImageProcessor`` bilinear+antialias),
    normalize to ``[-1, 1]``, and extract ``[1024, 608]`` fp32 im2col patches (588 padded to 608).
    """
    if isinstance(img_rgb_u8_or_f32, np.ndarray):
        arr = (
            np.array(img_rgb_u8_or_f32, copy=True)
            if not img_rgb_u8_or_f32.flags.writeable
            else np.ascontiguousarray(img_rgb_u8_or_f32)
        )
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(arr).unsqueeze(0)
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img_rgb_u8_or_f32
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.ndim == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)

    if t.dtype == torch.uint8:
        t = t.to(torch.float32) / 255.0
    else:
        t = t.to(torch.float32)
        if t.max() > 1.5:
            t = t / 255.0

    # Letterbox to centred square (exact match to DM05TokenizerProcessorStep)
    _, _, h, w = t.shape
    if h != w:
        side = max(h, w)
        top, left = (side - h) // 2, (side - w) // 2
        t = F.pad(t, (left, side - w - left, top, side - h - top), value=0.0)

    if t.shape[-2] != IMG_SIZE or t.shape[-1] != IMG_SIZE:
        t = F.interpolate(t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)

    t = t * 2.0 - 1.0  # mean=0.5, std=0.5 -> [-1, 1]
    patches = (
        t.unfold(2, PATCH_SIZE, PATCH_SIZE)
        .unfold(3, PATCH_SIZE, PATCH_SIZE)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(PATCHES_PER_CAM, 3 * PATCH_SIZE * PATCH_SIZE)
    )
    out = torch.zeros(PATCHES_PER_CAM, S_KP * TILE, dtype=torch.float32)
    out[:, : 3 * PATCH_SIZE * PATCH_SIZE] = patches
    return out


def posemb_sincos(
    t_val: float,
    dim: int = E_HIDDEN,
    min_period: float = MIN_PERIOD,
    max_period: float = MAX_PERIOD,
) -> torch.Tensor:
    """Exact match to ``lerobot.policies.dm05.core.modeling.posemb_sincos``."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = (1.0 / period) * (2.0 * math.pi)
    sin_input = scaling_factor * float(t_val)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=0)


def build_gemma3_rope_cos_sin_signed(
    positions: torch.Tensor,
    *,
    is_full_attention: bool,
    head_dim: int = V_HD_RAW,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin_signed)`` tables of shape ``[L, head_dim]`` fp32 for split-half RoPE:
      out[:d/2] = x[:d/2] * cos[:d/2] + x[d/2:] * sin_signed[:d/2]   (sin_signed[:d/2] = -sin)
      out[d/2:] = x[d/2:] * cos[d/2:] + x[:d/2] * sin_signed[d/2:]   (sin_signed[d/2:] = +sin)

    Exact match to ``Gemma3RotaryEmbedding``:
      - ``sliding_attention``: ``inv_freq = 1 / (10000 ** (arange(0, 256, 2) / 256))``
      - ``full_attention``: ``inv_freq = 1 / (1000000 ** (arange(0, 256, 2) / 256)) / 8.0``
    """
    theta = ROPE_FULL_THETA if is_full_attention else ROPE_SLIDING_THETA
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    if is_full_attention:
        inv_freq = inv_freq / ROPE_FULL_FACTOR
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    c = torch.cos(freqs)
    s = torch.sin(freqs)
    cos_full = torch.cat([c, c], dim=-1)
    sin_signed = torch.cat([-s, s], dim=-1)
    return cos_full, sin_signed


def build_prefix_and_expert_inputs(
    *,
    input_ids: Sequence[int],
    token_type_ids: Sequence[int],
    preset: DM05CompiledPreset,
    chunk_size: int,
    noise: torch.Tensor,
) -> Dict[str, Any]:
    """Build fixed-shape host tensors for Stage 2 (``DM05_PREFIX``) and Stage 3 (``DM05_EXPERT``).

    ``input_ids`` has length ``seq_len <= preset.prefix_len`` with ``IMAGE_TOKEN_ID`` (262144) at
    every vision token position (``num_cameras * 256`` positions total).
    """
    p = preset.prefix_len
    mt = preset.mt_vlm * TILE
    seq_len = len(input_ids)
    if seq_len > p:
        raise ValueError(f"Tokenized sequence length {seq_len} exceeds preset prefix_len {p}")

    # Build uint32 token stream of length P:
    #   text token id -> raw id (< 0x80000000)
    #   image token   -> IMG_SENTINEL_BIT | slot (slot in 0 .. num_cameras*256 - 1)
    tok_u32 = torch.full((p,), PAD_TOKEN_ID, dtype=torch.int64)
    tt_pad = torch.zeros(p, dtype=torch.int64)
    valid_mask = torch.zeros(p, dtype=torch.bool)
    img_slot = 0
    for i in range(seq_len):
        tid = int(input_ids[i])
        tt_pad[i] = int(token_type_ids[i])
        valid_mask[i] = True
        if tid == IMAGE_TOKEN_ID:
            tok_u32[i] = IMG_SENTINEL_BIT | img_slot
            img_slot += 1
        else:
            tok_u32[i] = tid
    expected_imgs = preset.num_cameras * TOKENS_PER_CAM
    if img_slot != expected_imgs:
        raise ValueError(f"Expected {expected_imgs} image tokens, found {img_slot}")

    # Exact Gemma3 vision attention mask:
    #   allow[q, k] = valid[k] & ( (k <= q) | (block_id[q] >= 0 & block_id[q] == block_id[k]) )
    # (sliding_window=4096 >> p <= 768, so full_attention and sliding_attention share identical mask!)
    is_img = tt_pad == 1
    is_prev_img = F.pad(is_img, (1, 0), value=False)[:-1]
    new_blk = is_img & (~is_prev_img)
    grp_ids = torch.cumsum(new_blk.to(torch.int64), dim=0) - 1
    blk_ids = torch.where(is_img, grp_ids, torch.full_like(grp_ids, -1))

    qi = torch.arange(p)[:, None]
    kj = torch.arange(p)[None, :]
    causal = kj <= qi
    same_img_blk = (blk_ids[:, None] >= 0) & (blk_ids[:, None] == blk_ids[None, :])
    allow_2d = valid_mask[None, :] & (causal | same_img_blk)
    # Padded query rows attend key 0 so softmax is never all -inf (they are masked out for all valid queries & expert)
    allow_2d[~valid_mask, :] = False
    allow_2d[~valid_mask, 0] = True
    prefix_mask_2d = torch.where(allow_2d, 0.0, -1e4).to(torch.bfloat16)

    # Prefix position_ids: exact match to build_prefix_position_ids (cumsum(valid) - 1, clamped >= 0)
    pos_p = (torch.cumsum(valid_mask.to(torch.int64), dim=0) - 1).clamp_min(0)
    cos_p_sl, sin_p_sl = build_gemma3_rope_cos_sin_signed(pos_p, is_full_attention=False)
    cos_p_fu, sin_p_fu = build_gemma3_rope_cos_sin_signed(pos_p, is_full_attention=True)

    # Expert prefix 1D key mask [32, P] (valid prefix keys = 0.0, pad prefix keys = -1e4)
    exp_pmask = torch.where(valid_mask, 0.0, -1e4).to(torch.bfloat16)[None, :].expand(TILE, p).contiguous()

    # Expert suffix inputs: RT * 32 rows (padded from chunk_size)
    s = preset.action_row_bucket
    h = min(int(chunk_size), s)
    n_valid_prefix = int(valid_mask.sum().item())

    # Exact match to build_suffix_position_ids: effective_prefix_len + arange(suffix_len)
    pos_e = torch.arange(s, dtype=torch.int64) + n_valid_prefix
    cos_e_sl, sin_e_sl = build_gemma3_rope_cos_sin_signed(pos_e, is_full_attention=False)
    cos_e_fu, sin_e_fu = build_gemma3_rope_cos_sin_signed(pos_e, is_full_attention=True)

    # Exact match to make_suffix_attn_mask:
    # Each suffix token attends ALL valid prefix tokens AND ALL valid suffix tokens [0..h-1] (bidirectional!)
    allow_suf = torch.zeros(s, s, dtype=torch.bool)
    allow_suf[:, :h] = True
    exp_smask = torch.where(allow_suf, 0.0, -1e4).to(torch.bfloat16)

    # Noise [S, 32] fp32 (only rows 0..h-1 and cols 0..action_dim_raw-1 used)
    nz = torch.zeros(s, ACTION_DIM, dtype=torch.float32)
    src = noise.reshape(-1, noise.shape[-1]).to(torch.float32)
    nz[: min(s, src.shape[0]), : min(ACTION_DIM, src.shape[1])] = src[:s, :ACTION_DIM]

    # Store tokens as int32 bit-pattern of uint32 (so ttnn.uint32 preserves IMG_SENTINEL_BIT 0x80000000!)
    tok_i32 = tok_u32.to(torch.uint32).view(torch.int32).reshape(1, p).contiguous()

    return {
        "tokens": tok_i32,
        "prefix_mask_2d": prefix_mask_2d,
        "cos_p_sl": cos_p_sl.to(torch.bfloat16),
        "sin_p_sl": sin_p_sl.to(torch.bfloat16),
        "cos_p_fu": cos_p_fu.to(torch.bfloat16),
        "sin_p_fu": sin_p_fu.to(torch.bfloat16),
        "exp_pmask": exp_pmask,
        "exp_smask": exp_smask,
        "cos_e_sl": cos_e_sl.to(torch.bfloat16),
        "sin_e_sl": sin_e_sl.to(torch.bfloat16),
        "cos_e_fu": cos_e_fu.to(torch.bfloat16),
        "sin_e_fu": sin_e_fu.to(torch.bfloat16),
        "noise": nz,
        "seq_len": seq_len,
        "n_valid_prefix": n_valid_prefix,
        "valid_mask": valid_mask,
        "mt_vlm": mt,
    }


class DM05Preprocessor:
    """Exact standalone LeRobot DM0.5 preprocessor & quantile unnormalizer."""

    def __init__(
        self,
        *,
        processor_dir: str | Path,
        image_keys: Sequence[str] = ("observation.images.front", "observation.images.wrist"),
        add_state: bool = False,
        state_q01: Optional[torch.Tensor] = None,
        state_q99: Optional[torch.Tensor] = None,
        action_q01: Optional[torch.Tensor] = None,
        action_q99: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
    ) -> None:
        from transformers import AutoTokenizer

        self.processor_dir = Path(processor_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.processor_dir))
        self.image_keys = list(image_keys)
        self.add_state = bool(add_state)
        self.eps = float(eps)
        self.state_q01 = state_q01.float() if state_q01 is not None else None
        self.state_q99 = state_q99.float() if state_q99 is not None else None
        self.action_q01 = action_q01.float() if action_q01 is not None else None
        self.action_q99 = action_q99.float() if action_q99 is not None else None
        self._cam_labels = self._resolve_camera_labels(self.image_keys)
        self._tok_cache: Dict[Tuple[str, Optional[Tuple[int, ...]]], Tuple[List[int], List[int]]] = {}

    @staticmethod
    def _resolve_camera_labels(image_keys: Sequence[str]) -> List[str]:
        labels: List[str] = []
        for key in image_keys:
            short = str(key).split(".")[-1]
            lbl = OPENDM_CAMERA_LABELS.get(str(key), OPENDM_CAMERA_LABELS.get(short))
            if lbl is None:
                text = " ".join(short.replace("_", " ").split()).capitalize()
                lbl = f"{text} image: "
            labels.append(lbl)
        return labels

    def normalize_state_bins(self, state: np.ndarray | torch.Tensor) -> Tuple[int, ...]:
        t = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
        if self.state_q01 is not None and self.state_q99 is not None:
            n = min(t.numel(), self.state_q01.numel())
            denom = torch.where(
                (self.state_q99[:n] - self.state_q01[:n]).abs() < self.eps,
                torch.ones_like(self.state_q01[:n]),
                self.state_q99[:n] - self.state_q01[:n],
            )
            t = t.clone()
            t[:n] = 2.0 * (t[:n] - self.state_q01[:n]) / denom - 1.0
        t = t.clamp(-1.0, 1.0)
        bins = (((t + 1.0) / 2.0) * 255.0).floor().to(torch.long)
        return tuple(int(x) for x in bins.tolist())

    def tokenize(
        self,
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
    ) -> Tuple[List[int], List[int]]:
        """Render exact Gemma3 chat-template ``(input_ids, token_type_ids)`` with 256 image tokens/camera.

        Bit-for-bit identical to ``DM05Tokenization.tokenize_robot_batch`` without running the slow HF image pipeline.
        """
        prompt = instruction.strip() or "Execute the robot action."
        st_bins = self.normalize_state_bins(state) if (self.add_state and state is not None) else None
        key = (prompt, st_bins)
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached

        # Exact Gemma3Processor image expansion: each <start_of_image> becomes "\n\n<start_of_image>" + 256*<image_soft_token> + "<end_of_image>\n\n"
        # Wait: verify exact token IDs emitted by Gemma3Processor chat template:
        #   <bos> <start_of_turn> user \n
        #   "Overall speed: 0.5\nTask: {prompt}.\n{label0}" (trimmed)
        #   \n\n <start_of_image> (256 x 262144) <end_of_image> \n\n
        #   "{label1}" (trimmed)
        #   \n\n <start_of_image> (256 x 262144) <end_of_image> \n\n
        #   [optional: "States: ..."]
        #   <end_of_turn> \n <start_of_turn> model \n
        period = "" if prompt.endswith(".") else "."
        seg0 = (f"Overall speed: 0.5\nTask: {prompt}{period}\n" + self._cam_labels[0]).strip()
        # Encode text segments using tokenizer directly without adding extra BOS
        ids: List[int] = [BOS_TOKEN_ID]
        tt: List[int] = [0]

        def add_text(s: str) -> None:
            toks = self.tokenizer.encode(s, add_special_tokens=False)
            ids.extend(toks)
            tt.extend([0] * len(toks))

        def add_image() -> None:
            # Gemma3Processor replaces <start_of_image> with:
            #   "\n\n" (token 108), <start_of_image> (255999), 256 * <image_soft_token> (262144),
            #   <end_of_image> (256000), "\n\n" (token 108)
            ids.append(108)
            tt.append(0)
            ids.append(BOI_TOKEN_ID)
            tt.append(0)
            ids.extend([IMAGE_TOKEN_ID] * TOKENS_PER_CAM)
            tt.extend([1] * TOKENS_PER_CAM)
            ids.append(EOI_TOKEN_ID)
            tt.append(0)
            ids.append(108)
            tt.append(0)

        add_text(f"<start_of_turn>user\n{seg0}")
        add_image()
        for lbl in self._cam_labels[1:]:
            add_text(lbl.strip())
            add_image()
        if st_bins is not None:
            add_text("States: " + " ".join(str(x) for x in st_bins))
        add_text("<end_of_turn>\n<start_of_turn>model\n")

        res = (ids, tt)
        self._tok_cache[key] = res
        return res

    def unnormalize_actions(self, actions_norm: torch.Tensor, action_dim: int = 7) -> np.ndarray:
        """Exact match to LeRobot ``QUANTILES`` unnormalizer: ``(a + 1)/2 * (q99 - q01) + q01``."""
        a = actions_norm[:, :action_dim].to(torch.float32).cpu()
        if self.action_q01 is not None and self.action_q99 is not None:
            n = min(action_dim, self.action_q01.numel())
            denom = torch.where(
                (self.action_q99[:n] - self.action_q01[:n]).abs() < self.eps,
                torch.zeros_like(self.action_q01[:n]),
                self.action_q99[:n] - self.action_q01[:n],
            )
            a = a.clone()
            a[:, :n] = (a[:, :n] + 1.0) * 0.5 * denom + self.action_q01[:n]
        return a.numpy()
