"""SmolVLA architecture constants, Compiled vs Runtime presets, and exact LeRobot preprocessing.

Matches ``lerobot/smolvla_libero`` and ``lerobot/smolvla_base``:
  - Vision: 12L SigLIP-768, 512x512 -> 1024 patches (16x16), 4x4 pixel-shuffle -> 64 tokens/cam,
    linear connector 12288 -> 960, scaled by sqrt(960).
  - Prefix: 16L SmolVLM2 Llama (hidden=960, H_Q=15, H_KV=5, HD=64, MLP=2560, RMSNorm eps=1e-5,
    RoPE max_wavelength=10_000, SwiGLU) over [cam_tokens, lang_tokens, state_token].
  - Expert: 16L Llama Action Expert (hidden=720 -> padded 736=23 tiles, H_Q=15, H_KV=5, HD=64,
    MLP=2048, alternating self-attn (even) & cross-attn (odd), fused action_in + action_time_mlp,
    N Euler steps 1..16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
IMG_SIZE = 512
PATCH_SIZE = 16
PATCHES_PER_SIDE = IMG_SIZE // PATCH_SIZE  # 32
PATCHES_PER_CAM = PATCHES_PER_SIDE * PATCHES_PER_SIDE  # 1024
SCALE_FACTOR = 4
TOKENS_PER_CAM = PATCHES_PER_CAM // (SCALE_FACTOR * SCALE_FACTOR)  # 64

# Stage 1: SigLIP-768 (12L)
S_M = PATCHES_PER_CAM // TILE  # 32 row tiles per camera
S_D = 768 // TILE  # 24
S_HEADS = 12
S_HD = 64 // TILE  # 2
S_NQKV = 3 * S_D  # 72
S_I = 3072 // TILE  # 96
S_L = 12
S_SHUF_M = TOKENS_PER_CAM // TILE  # 2 row tiles per camera after 4x4 shuffle
S_SHUF_K = (SCALE_FACTOR * SCALE_FACTOR) * S_D  # 384 tiles (12288)
S_LN_EPS = 1e-6

# Stage 2: SmolVLM2 Llama (16L)
V_HIDDEN = 960
V_D = V_HIDDEN // TILE  # 30
V_HQ = 15
V_HKV = 5
V_GQA = V_HQ // V_HKV  # 3
V_HD = 64 // TILE  # 2
V_NQ = V_HQ * V_HD  # 30
V_NKV = V_HKV * V_HD  # 10
V_NQKV = V_NQ + 2 * V_NKV  # 50
V_I = 2560 // TILE  # 80
V_L = 16
V_RMS_EPS = 1e-5
V_EMB_SCALE = math.sqrt(float(V_HIDDEN))
VOCAB_SIZE = 49280
STATE_DIM = 32

# Stage 3: Action Expert (16L alternating self/cross-attn)
E_HIDDEN_RAW = 720
E_HIDDEN_PAD = 736  # 23 * 32
E_D = E_HIDDEN_PAD // TILE  # 23
E_HQ = 15
E_HKV = 5
E_GQA = E_HQ // E_HKV  # 3
E_HD = 64 // TILE  # 2
E_NQ = E_HQ * E_HD  # 30
E_NKV = E_HKV * E_HD  # 10
E_NQKV = E_NQ + 2 * E_NKV  # 50
E_I = 2048 // TILE  # 64
E_L = 16
E_RMS_EPS = 1e-5
ACTION_DIM = 32
MIN_PERIOD = 0.004
MAX_PERIOD = 4.0
ROPE_MAX_WAVELENGTH = 10_000.0

SUPPORTED_PROMPT_BUCKETS = (32, 64, 128)
SUPPORTED_ACTION_BUCKETS = (32, 64)
MAX_NUM_STEPS = 16


@dataclass(frozen=True)
class SmolVLACompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        """Total prefix tokens P = num_cameras * 64 + prompt_bucket (last slot is state token)."""
        return self.num_cameras * TOKENS_PER_CAM + self.prompt_bucket

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def rt(self) -> int:
        return self.action_row_bucket // TILE

    @property
    def max_lang_tokens(self) -> int:
        return self.prompt_bucket - 1


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 32,
    action_row_bucket: int = 64,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 3,
    att_fidelity: int = 3,
) -> SmolVLACompiledPreset:
    if num_cameras not in (1, 2, 3):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1..3)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return SmolVLACompiledPreset(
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
class SmolVLARuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via runtime_args and fixed-address device buffers."""

    num_steps: int = 10
    dt: float = -0.1
    prompt_bucket: int = 32
    seed: Optional[int] = 0
    chunk_size: int = 50


# ------------------------------------------------------------------ exact preprocessing helpers
def preprocess_image_to_im2col(img_rgb_u8_or_f32: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Resize/pad one RGB image to 512x512 (exact LeRobot ``resize_with_pad``), scale to [-1, 1],
    and extract ``[1024, 768]`` bf16 patches matching Conv2d(3, 768, 16, 16).
    """
    if isinstance(img_rgb_u8_or_f32, np.ndarray):
        arr = np.array(img_rgb_u8_or_f32, copy=True) if not img_rgb_u8_or_f32.flags.writeable else np.ascontiguousarray(img_rgb_u8_or_f32)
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

    _, _, h, w = t.shape
    if h != IMG_SIZE or w != IMG_SIZE:
        ratio = max(w / IMG_SIZE, h / IMG_SIZE)
        rh = int(h / ratio)
        rw = int(w / ratio)
        t = F.interpolate(t, size=(rh, rw), mode="bilinear", align_corners=False)
        ph = max(0, IMG_SIZE - rh)
        pw = max(0, IMG_SIZE - rw)
        if ph > 0 or pw > 0:
            t = F.pad(t, (pw, 0, ph, 0), value=0.0)

    t = t * 2.0 - 1.0  # [-1, 1] for SigLIP
    # Unfold to [1, 32, 32, 3, 16, 16] -> [1024, 768]
    patches = (
        t.unfold(2, PATCH_SIZE, PATCH_SIZE)
        .unfold(3, PATCH_SIZE, PATCH_SIZE)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(PATCHES_PER_CAM, 3 * PATCH_SIZE * PATCH_SIZE)
    )
    return patches


def create_sinusoidal_time_embedding(t_val: float, dim: int = E_HIDDEN_RAW) -> torch.Tensor:
    """Exact match to ``lerobot.policies.common.vla_utils.create_sinusoidal_pos_embedding``."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD) ** fraction
    scaling = (2.0 * math.pi) / period
    sin_in = float(t_val) * scaling
    return torch.cat([torch.sin(sin_in), torch.cos(sin_in)], dim=-1).to(torch.float32)


def build_rope_cos_sin_signed(positions: torch.Tensor, head_dim: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin_signed)`` tables of shape ``[L, head_dim]`` fp32 for split-half RoPE:
      out[:d/2] = x[:d/2] * cos[:d/2] + x[d/2:] * sin_signed[:d/2]   (sin_signed[:d/2] = -sin)
      out[d/2:] = x[d/2:] * cos[d/2:] + x[:d/2] * sin_signed[d/2:]   (sin_signed[d/2:] = +sin)
    Matches ``smolvlm_with_expert.apply_rope(..., max_wavelength=10_000)`` exactly.
    """
    d_half = head_dim // 2
    freq_exp = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32)
    timescale = ROPE_MAX_WAVELENGTH ** freq_exp
    radians = positions.to(torch.float32)[:, None] / timescale[None, :]
    c = torch.cos(radians)
    s = torch.sin(radians)
    cos_full = torch.cat([c, c], dim=-1)
    sin_signed = torch.cat([-s, s], dim=-1)
    return cos_full, sin_signed


def build_prefix_inputs(
    *,
    num_cameras: int,
    prompt_bucket: int,
    lang_tokens: Sequence[int],
    lang_valid_len: int,
    state_norm: torch.Tensor,
    pad_token_id: int = 2,
    camera_valid: Optional[Sequence[bool]] = None,
) -> Dict[str, torch.Tensor]:
    """Build fixed-shape host tensors for Stage 2 (``SMOL_PREFIX``) & Stage 3 masks/RoPE."""
    p = num_cameras * TOKENS_PER_CAM + prompt_bucket
    max_lang = prompt_bucket - 1
    n_lang = min(int(lang_valid_len), max_lang)

    # Token IDs for the prompt_bucket rows: [lang_0 .. lang_{max_lang-1}, pad(overwritten by state)]
    tok_buf = torch.full((prompt_bucket,), int(pad_token_id), dtype=torch.int32)
    tok_src = list(lang_tokens)[:max_lang]
    if tok_src:
        tok_buf[: len(tok_src)] = torch.tensor(tok_src, dtype=torch.int32)

    # Valid mask [P]
    cam_valid = [True] * num_cameras if camera_valid is None else list(camera_valid)
    pad_mask = torch.zeros(p, dtype=torch.bool)
    for c_idx in range(num_cameras):
        if cam_valid[c_idx]:
            pad_mask[c_idx * TOKENS_PER_CAM : (c_idx + 1) * TOKENS_PER_CAM] = True
    img_end = num_cameras * TOKENS_PER_CAM
    pad_mask[img_end : img_end + n_lang] = True
    pad_mask[p - 1] = True  # state token at last row of prefix

    # 2D prefix attention mask: [img, lang] -> att_mask=0; [state] -> att_mask=1
    att_1d = torch.zeros(p, dtype=torch.int64)
    att_1d[p - 1] = 1
    cs = torch.cumsum(att_1d, dim=0)
    allow_2d = (cs[None, :] <= cs[:, None]) & (pad_mask[None, :] & pad_mask[:, None])
    # NOTE: padded query rows have allow_2d all-False -> avoid NaN in softmax by letting padded query attend key 0
    # (their outputs are masked out by every valid key anyway).
    row_any = allow_2d.any(dim=-1)
    allow_2d[~row_any, 0] = True
    prefix_mask_2d = torch.where(allow_2d, 0.0, -1e4).to(torch.bfloat16)

    # Position IDs = cumsum(pad_mask) - 1 (clamped >= 0)
    pos_ids = (torch.cumsum(pad_mask.to(torch.int64), dim=0) - 1).clamp_min(0)
    cos_p, sin_p = build_rope_cos_sin_signed(pos_ids, head_dim=64)

    # State 2-tile input [32, 64]: row 31 cols 0..31 = state_padded[0..31], row 31 col 32 = 1.0 (bias trigger)
    st_pad = torch.zeros(STATE_DIM, dtype=torch.float32)
    st_flat = state_norm.reshape(-1).to(torch.float32)
    st_pad[: min(STATE_DIM, st_flat.numel())] = st_flat[:STATE_DIM]
    state_2t = torch.zeros(TILE, 2 * TILE, dtype=torch.bfloat16)
    state_2t[TILE - 1, :STATE_DIM] = st_pad.to(torch.bfloat16)
    state_2t[TILE - 1, TILE] = 1.0

    # Prefix 1D key mask for Expert [32, P] (row-broadcast)
    exp_pmask_1d = torch.where(pad_mask, 0.0, -1e4).to(torch.bfloat16)[None, :].expand(TILE, p).contiguous()

    return {
        "tokens": tok_buf.reshape(1, prompt_bucket),
        "prefix_mask_2d": prefix_mask_2d,
        "cos_prefix": cos_p.to(torch.bfloat16),
        "sin_prefix": sin_p.to(torch.bfloat16),
        "state_2t": state_2t,
        "exp_prefix_mask": exp_pmask_1d,
        "n_valid_prefix": int(pad_mask.sum().item()),
        "pad_mask": pad_mask,
    }


def build_expert_inputs(
    *,
    action_row_bucket: int,
    chunk_size: int,
    n_valid_prefix: int,
    noise: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Build per-request fixed-shape host tensors for Stage 3 (``SMOL_EXPERT``)."""
    s = int(action_row_bucket)
    h = min(int(chunk_size), s)

    # Even layers: self-attn RoPE at n_valid_prefix + [0..S-1]
    even_pos = torch.arange(s, dtype=torch.int64) + int(n_valid_prefix)
    cos_even, sin_even = build_rope_cos_sin_signed(even_pos, head_dim=64)

    # Odd layers: cross-attn RoPE at [0..S-1]
    odd_pos = torch.arange(s, dtype=torch.int64)
    cos_odd, sin_odd = build_rope_cos_sin_signed(odd_pos, head_dim=64)

    # Causal suffix mask [S, S]: query i attends suffix key j iff j <= i and j < h (for pad query i >= h, key 0 allowed)
    qi = torch.arange(s)[:, None]
    kj = torch.arange(s)[None, :]
    allow_suf = (kj <= qi) & (kj < h)
    allow_suf[h:, 0] = True
    suf_mask_2d = torch.where(allow_suf, 0.0, -1e4).to(torch.bfloat16)

    # Noise [S, 32] fp32
    nz = torch.zeros(s, ACTION_DIM, dtype=torch.float32)
    src = noise.reshape(-1, noise.shape[-1]).to(torch.float32)
    nz[: min(s, src.shape[0]), : min(ACTION_DIM, src.shape[1])] = src[:s, :ACTION_DIM]

    return {
        "cos_even": cos_even.to(torch.bfloat16),
        "sin_even": sin_even.to(torch.bfloat16),
        "cos_odd": cos_odd.to(torch.bfloat16),
        "sin_odd": sin_odd.to(torch.bfloat16),
        "suffix_mask_2d": suf_mask_2d,
        "noise": nz,
    }


class SmolVLAPreprocessor:
    """Exact standalone LeRobot SmolVLA preprocessor/postprocessor (no GPU required, cached tokenizer)."""

    def __init__(
        self,
        *,
        tokenizer_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
        action_mean: Optional[torch.Tensor] = None,
        action_std: Optional[torch.Tensor] = None,
        max_tokenizer_len: int = 48,
        eps: float = 1e-8,
    ) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.pad_token_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 2)
        self.max_tokenizer_len = int(max_tokenizer_len)
        self.eps = float(eps)
        self.state_mean = state_mean.float() if state_mean is not None else None
        self.state_std = state_std.float() if state_std is not None else None
        self.action_mean = action_mean.float() if action_mean is not None else None
        self.action_std = action_std.float() if action_std is not None else None
        self._tok_cache: Dict[Tuple[str, int], Tuple[List[int], int]] = {}

    def tokenize(self, instruction: str, max_len: int) -> Tuple[List[int], int]:
        key = (instruction, max_len)
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached
        text = instruction if instruction.endswith("\n") else (instruction + "\n")
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_attention_mask=True,
        )
        ids = [int(x) for x in enc["input_ids"]]
        n_valid = int(sum(int(x) for x in enc["attention_mask"]))
        self._tok_cache[key] = (ids, n_valid)
        return ids, n_valid

    def normalize_state(self, state: np.ndarray | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
        if self.state_mean is not None and self.state_std is not None:
            n = min(t.numel(), self.state_mean.numel())
            t = t.clone()
            t[:n] = (t[:n] - self.state_mean[:n]) / (self.state_std[:n] + self.eps)
        return t

    def unnormalize_actions(self, actions_norm: torch.Tensor, action_dim: int = 7) -> np.ndarray:
        a = actions_norm[:, :action_dim].to(torch.float32).cpu()
        if self.action_mean is not None and self.action_std is not None:
            n = min(action_dim, self.action_mean.numel())
            a = a.clone()
            a[:, :n] = a[:, :n] * self.action_std[:n] + self.action_mean[:n]
        return a.numpy()
