# SPDX-License-Identifier: Apache-2.0
"""Bit-exact FastWAM preprocessing, host UMT5 text caching, RoPE/mask tables, and action postprocessing."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config as C

ImageLike = Union[np.ndarray, Image.Image, torch.Tensor]


def _to_chw_float01(img: ImageLike) -> torch.Tensor:
    """Convert uint8/float RGB image ([H,W,3], [3,H,W], or PIL.Image) to float32 [1, 3, H, W] in [0, 1]."""
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    elif isinstance(img, np.ndarray):
        if img.ndim == 3 and img.shape[2] == 3:
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        elif img.ndim == 3 and img.shape[0] == 3:
            t = torch.from_numpy(np.ascontiguousarray(img)).float()
        else:
            raise ValueError(f"Expected RGB image [H,W,3] or [3,H,W], got shape {img.shape}")
        if img.dtype == np.uint8 or float(t.max()) > 1.5:
            t = t / 255.0
    elif isinstance(img, torch.Tensor):
        t = img.detach().cpu().float()
        if t.ndim == 3 and t.shape[2] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        if t.ndim == 4:
            t = t[0]
        if float(t.max()) > 1.5:
            t = t / 255.0
    else:
        raise TypeError(f"Unsupported image type {type(img).__name__}")
    return t.unsqueeze(0).contiguous()


def prepare_cameras_patchified(agentview_rgb: ImageLike, wrist_rgb: ImageLike) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match FastWAM's exact camera resize, width-concat, [-1,1] scale, and WanVAE 2x2 patchify.

    Returns:
      - ``img_neg1_1``: ``[1, 3, 224, 448]`` float32 in ``[-1, 1]`` (for PyTorch reference verification)
      - ``pix_patch``:  ``[112 * 224, 32]`` bf16 ROW_MAJOR (first 12 channels = WanVAE patchify, 12..31 = 0)
    """
    cam0 = _to_chw_float01(agentview_rgb)
    cam1 = _to_chw_float01(wrist_rgb)
    if tuple(cam0.shape[-2:]) != (C.CAM_H, C.CAM_W):
        cam0 = F.interpolate(cam0, size=(C.CAM_H, C.CAM_W), mode="bilinear", align_corners=False, antialias=True)
    if tuple(cam1.shape[-2:]) != (C.CAM_H, C.CAM_W):
        cam1 = F.interpolate(cam1, size=(C.CAM_H, C.CAM_W), mode="bilinear", align_corners=False, antialias=True)

    # Exact FastWAM order: sorted(["observation.images.image", "observation.images.image2"]) -> [agentview | wrist]
    cat = torch.cat([cam0, cam1], dim=-1)  # [1, 3, 224, 448] in [0, 1]
    img_neg1_1 = cat * 2.0 - 1.0

    # Match diffusers.AutoencoderKLWan patchify(patch_size=2):
    # [1, 3, 1, 224, 448] -> view(1, 3, 1, 112, 2, 224, 2) -> permute(0, 1, 6, 4, 2, 3, 5) -> [1, 12, 1, 112, 224]
    x = img_neg1_1.unsqueeze(2)  # [1, 3, 1, 224, 448]
    x = x.view(1, 3, 1, C.PATCH_H, 2, C.PATCH_W, 2)
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    x = x.view(12, C.PATCH_H * C.PATCH_W).transpose(0, 1).contiguous()  # [25088, 12]

    pix_pad = torch.zeros(C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16)
    pix_pad[:, :12] = x.to(torch.bfloat16)
    return img_neg1_1, pix_pad


def normalize_state_minmax(state: Union[np.ndarray, torch.Tensor], s_min: torch.Tensor, s_max: torch.Tensor) -> torch.Tensor:
    """Exact LeRobot NormalizerProcessorStep MIN_MAX: ``2 * (s - min) / (max - min) - 1``."""
    s = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
    assert s.numel() == C.PROPRIO_DIM, f"Expected state dim {C.PROPRIO_DIM}, got {s.numel()}"
    denom = s_max.float() - s_min.float()
    denom = torch.where(denom == 0, torch.full_like(denom, 1e-8), denom)
    return 2.0 * (s - s_min.float()) / denom - 1.0


def postprocess_actions_fastwam(
    actions_norm: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    toggle_dims: Tuple[int, ...] = (-1,),
) -> torch.Tensor:
    """Exact LeRobot FastWAM postprocessor: MIN_MAX unnormalize + FastWAMActionToggleProcessorStep."""
    a = actions_norm.float().clone()
    denom = a_max.float() - a_min.float()
    denom = torch.where(denom == 0, torch.full_like(denom, 1e-8), denom)
    a = (a + 1.0) * 0.5 * denom + a_min.float()
    adim = a.shape[-1]
    for d in toggle_dims:
        rd = d if d >= 0 else adim + d
        val = a[..., rd] * 2.0 - 1.0
        a[..., rd] = torch.sign(-val)
    return a


def make_action_noise(
    seed: Optional[int] = C.DEFAULT_INFERENCE_SEED,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return ``[32, 32]`` fp32 noise tensor whose ``[:, :7]`` matches ``FastWAM._make_action_latents``."""
    out = torch.zeros(C.ACTION_HORIZON, 32, dtype=torch.float32)
    if noise is not None:
        n = noise.detach().cpu().float()
        if n.ndim == 3:
            n = n[0]
        out[:, : C.ACTION_DIM] = n[: C.ACTION_HORIZON, : C.ACTION_DIM]
        return out
    gen = None if seed is None else torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn((1, C.ACTION_HORIZON, C.ACTION_DIM), generator=gen, device="cpu", dtype=torch.float32)[0]
    # Match FastWAM._make_action_latents casting noise to model bf16 dtype
    out[:, : C.ACTION_DIM] = raw.to(torch.bfloat16).float()
    return out


def compute_flow_schedule(
    num_steps: int,
    sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
    num_train_timesteps: int = C.NUM_TRAIN_TIMESTEPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact WanContinuousFlowMatchScheduler.build_inference_schedule (fp32 timesteps & deltas)."""
    n = int(num_steps)
    shift = float(sigma_shift)
    u = np.linspace(1.0, 0.0, n + 1)[:n]
    sigmas = shift * u / (1.0 + (shift - 1.0) * u)
    sigma_t = torch.as_tensor(sigmas, dtype=torch.float32)
    timesteps = (sigma_t * float(num_train_timesteps)).to(torch.bfloat16).float()
    sigma_next = torch.cat([sigma_t[1:], torch.zeros(1, dtype=torch.float32)])
    deltas = (sigma_next - sigma_t).to(torch.bfloat16).float()
    return timesteps, deltas


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Exact Wan sinusoidal_embedding_1d (float64 cos|sin)."""
    half = dim // 2
    pos = position.to(torch.float64)
    freqs = torch.pow(10000.0, -torch.arange(half, dtype=torch.float64) / float(half))
    sinusoid = torch.outer(pos, freqs)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def _rope_freqs_1d(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = torch.outer(
        torch.arange(max_seq_len, dtype=torch.float64),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float64) / float(dim)),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


def build_video_3d_rope_tables() -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact 3D RoPE ``(cos, sin)`` tables for ``grid=(1, 7, 14)`` (98 valid, padded to 128).

    Returns ``(cos_table, sin_table)`` each of shape ``[128, 64]`` float32, matching the
    ``[even_64, odd_64]`` head-channel permutation so half-split RoPE equals interleaved complex RoPE:
      ``e' = e * cos - o * sin``
      ``o' = e * sin + o * cos``
    """
    d = C.V_HD  # 128
    c = d // 2  # 64
    c_t = c - 2 * (c // 3)  # 22
    c_h = c // 3  # 21
    c_w = c // 3  # 21
    base = torch.cat(
        [
            _rope_freqs_1d(1024, d - 4 * (d // 6)),  # 44 -> 22 pairs
            _rope_freqs_1d(1024, 2 * (d // 6)),      # 42 -> 21 pairs
            _rope_freqs_1d(1024, 2 * (d // 6)),      # 42 -> 21 pairs
        ],
        dim=1,
    )
    f0, f1, f2 = base.split([c_t, c_h, c_w], dim=1)
    F_, H_, W_ = C.VIDEO_GRID_F, C.VIDEO_GRID_H, C.VIDEO_GRID_W
    freqs_3d = torch.cat(
        [
            f0[:F_].view(F_, 1, 1, c_t).expand(F_, H_, W_, c_t),
            f1[:H_].view(1, H_, 1, c_h).expand(F_, H_, W_, c_h),
            f2[:W_].view(1, 1, W_, c_w).expand(F_, H_, W_, c_w),
        ],
        dim=-1,
    ).reshape(C.VIDEO_SEQ_LEN, c)

    cos_t = torch.ones(C.VIDEO_MT * 32, c, dtype=torch.float32)
    sin_t = torch.zeros(C.VIDEO_MT * 32, c, dtype=torch.float32)
    cos_t[: C.VIDEO_SEQ_LEN] = freqs_3d.real.float()
    sin_t[: C.VIDEO_SEQ_LEN] = freqs_3d.imag.float()
    return cos_t, sin_t


def build_action_1d_rope_tables() -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact 1D RoPE ``(cos, sin)`` tables for 32 action tokens: ``[32, 64]`` float32."""
    freqs = _rope_freqs_1d(C.ACTION_HORIZON, C.A_HD)  # [32, 64] complex128
    return freqs.real.float().contiguous(), freqs.imag.float().contiguous()


def build_video_self_mask() -> torch.Tensor:
    """``[32, 128]`` bf16 additive mask: 0 for cols 0..97, ``-1e9`` for padding cols 98..127."""
    m = torch.zeros(32, C.VIDEO_MT * 32, dtype=torch.float32)
    m[:, C.VIDEO_SEQ_LEN :] = C.MASK_NEG
    return m.to(torch.bfloat16)


def build_context_cross_mask() -> torch.Tensor:
    """``[32, 160]`` bf16 additive mask: 0 for cols 0..128 (128 text + 1 proprio), ``-1e9`` for 129..159."""
    m = torch.zeros(32, C.CONTEXT_MT * 32, dtype=torch.float32)
    m[:, C.CONTEXT_LEN :] = C.MASK_NEG
    return m.to(torch.bfloat16)


def build_action_mixed_mask() -> torch.Tensor:
    """``[32, 160]`` bf16 additive mask for ``[K_video(0..127), K_action(128..159)]``:
    0 for cols 0..97 (valid video) and 128..159 (valid action); ``-1e9`` for cols 98..127 (padded video).
    """
    m = torch.zeros(32, (C.VIDEO_MT + C.ACTION_MT) * 32, dtype=torch.float32)
    m[:, C.VIDEO_SEQ_LEN : C.VIDEO_MT * 32] = C.MASK_NEG
    return m.to(torch.bfloat16)


class HostUMT5TextCache:
    """Host CPU UMT5-XXL text encoder with per-instruction embedding cache (runs once per unique task!)."""

    def __init__(
        self,
        *,
        tokenizer_model_id: str = C.WAN_T5_TOKENIZER_REPO,
        text_encoder_model_id: str = C.WAN22_DIFFUSERS_REPO,
        prompt_template: str = C.DEFAULT_PROMPT_TEMPLATE,
        max_len: int = C.TEXT_LEN,
        lazy: bool = True,
    ) -> None:
        self.tokenizer_model_id = tokenizer_model_id
        self.text_encoder_model_id = text_encoder_model_id
        self.prompt_template = prompt_template
        self.max_len = int(max_len)
        self._tokenizer: Any = None
        self._encoder: Any = None
        self._cache: Dict[str, torch.Tensor] = {}
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._encoder is not None:
            return
        from transformers import AutoTokenizer, UMT5EncoderModel

        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_model_id)
        self._encoder = UMT5EncoderModel.from_pretrained(
            self.text_encoder_model_id,
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
        ).to("cpu")
        self._encoder.eval()

    def format_prompt(self, instruction: str) -> str:
        return self.prompt_template.format(task=str(instruction))

    @torch.no_grad()
    def encode_task(self, instruction: str, *, raw_prompt: bool = False) -> torch.Tensor:
        """Return cached ``[128, 4096]`` bf16 UMT5 embeddings (padding tokens zeroed, exact FastWAM semantics)."""
        prompt = str(instruction) if raw_prompt else self.format_prompt(instruction)
        cached = self._cache.get(prompt)
        if cached is not None:
            return cached
        self._ensure_loaded()
        out = self._tokenizer(
            [prompt],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=True,
            return_tensors="pt",
        )
        ids = out.input_ids.to("cpu")
        mask = out.attention_mask.to("cpu", dtype=torch.long)
        emb = self._encoder(input_ids=ids, attention_mask=mask).last_hidden_state[0].to(torch.bfloat16).clone()
        seq_len = int(mask.gt(0).sum().item())
        emb[seq_len:] = 0
        self._cache[prompt] = emb
        return emb

    def seed_cache(self, instruction: str, emb: torch.Tensor, *, raw_prompt: bool = False) -> None:
        prompt = str(instruction) if raw_prompt else self.format_prompt(instruction)
        self._cache[prompt] = emb.detach().cpu().to(torch.bfloat16).reshape(self.max_len, C.TEXT_DIM).clone()
