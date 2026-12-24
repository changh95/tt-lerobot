# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Long-WAM preprocessing, host UMT5 text caching, 3D/1D RoPE & causal mask tables, and postprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from . import config as C

ImageLike = Union[np.ndarray, Image.Image, torch.Tensor]


def _to_uint8_hwc(img: ImageLike) -> np.ndarray:
    """Convert uint8/float RGB image ([H,W,3], [3,H,W], or PIL.Image) to contiguous uint8 [H, W, 3]."""
    if isinstance(img, Image.Image):
        return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    if isinstance(img, torch.Tensor):
        t = img.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[2] != 3:
            t = t.permute(1, 2, 0)
        if t.is_floating_point():
            if float(t.max()) <= 1.5:
                t = t.mul(255.0).round()
            t = t.clamp(0, 255).to(torch.uint8)
        return np.ascontiguousarray(t.numpy().astype(np.uint8))
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            if float(arr.max()) <= 1.5:
                arr = np.rint(arr * 255.0)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    raise TypeError(f"Unsupported image type {type(img).__name__}")


_U8_TO_BF16_LUT = torch.arange(256, dtype=torch.bfloat16).mul(2.0 / 255.0).sub(1.0)


def _pil_resize_center_crop_u8(img_hwc_u8: np.ndarray, height: int = C.CAM_H, width: int = C.CAM_W) -> np.ndarray:
    """Bit-exact match to ``LongWAMObservations`` PIL BILINEAR resize + center crop -> uint8 ``[H, W, 3]``."""
    ih, iw = img_hwc_u8.shape[:2]
    scale = max(width / iw, height / ih)
    rh, rw = round(ih * scale), round(iw * scale)
    top, left = (rh - height) // 2, (rw - width) // 2
    pil = Image.fromarray(img_hwc_u8, mode="RGB")
    if (ih, iw) != (rh, rw):
        pil = pil.resize((rw, rh), Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.uint8)
    if top == 0 and left == 0 and rh == height and rw == width:
        return arr
    return np.ascontiguousarray(arr[top : top + height, left : left + width])


def _pil_resize_center_crop(img_hwc_u8: np.ndarray, height: int = C.CAM_H, width: int = C.CAM_W) -> torch.Tensor:
    """Bit-exact match to ``LongWAMObservations`` PIL BILINEAR resize + center crop -> bf16 ``[3, H, W]`` in ``[-1, 1]``."""
    arr = _pil_resize_center_crop_u8(img_hwc_u8, height=height, width=width)
    t = torch.from_numpy(arr.copy()).permute(2, 0, 1)  # uint8 [3, H, W]
    return t.to(torch.bfloat16).mul(2.0 / 255.0).sub(1.0)


def prepare_frame_pair(agentview_rgb: ImageLike, wrist_rgb: ImageLike) -> torch.Tensor:
    """Preprocess one camera pair -> ``[3, 224, 448]`` bf16 in ``[-1, 1]`` matching ``LongWAMObservations``."""
    cam0 = _pil_resize_center_crop(_to_uint8_hwc(agentview_rgb))
    cam1 = _pil_resize_center_crop(_to_uint8_hwc(wrist_rgb))
    return torch.cat([cam0, cam1], dim=-1).contiguous()


def prepare_frame_patchified_1(agentview_rgb: ImageLike, wrist_rgb: ImageLike) -> torch.Tensor:
    """Bit-exact single-frame camera resize + WanVAE 2x2 patchify -> ``[112 * 224, 32]`` bf16."""
    h0 = _pil_resize_center_crop_u8(_to_uint8_hwc(agentview_rgb))
    h1 = _pil_resize_center_crop_u8(_to_uint8_hwc(wrist_rgb))
    hwc = np.concatenate([h0, h1], axis=1)  # [224, 448, 3] uint8
    idx = (
        torch.from_numpy(hwc)
        .view(C.PATCH_H, 2, C.PATCH_W, 2, 3)
        .permute(0, 2, 4, 3, 1)
        .reshape(C.PATCH_H * C.PATCH_W, 12)
        .long()
    )
    out = torch.zeros(C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16)
    out[:, :12] = _U8_TO_BF16_LUT[idx]
    return out


def patchify_video_13(frames_13: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack 13 ``[3, 224, 448]`` bf16 frames -> ``(video [1, 3, 13, 224, 448] bf16, pix_patch [13*25088, 32] bf16)``.

    Exact match to ``diffusers.AutoencoderKLWan`` ``patchify(patch_size=2)``:
      ``[1, 3, T, 224, 448] -> [1, 3, T, 112, 2, 224, 2] -> permute(0, 1, 6, 4, 2, 3, 5) -> [1, 12, T, 112, 224]``
    Packed as ROW_MAJOR ``[13 * 112 * 224, 32]`` bf16 (channels 0..11 real, 12..31 zero).
    """
    assert len(frames_13) == C.VAE_IN_FRAMES, f"Expected {C.VAE_IN_FRAMES} frames, got {len(frames_13)}"
    video = torch.stack([f.to(torch.bfloat16) for f in frames_13], dim=1).unsqueeze(0).contiguous()  # [1, 3, 13, 224, 448]
    x = video.view(1, 3, C.VAE_IN_FRAMES, C.PATCH_H, 2, C.PATCH_W, 2)
    x = x.permute(0, 2, 3, 5, 1, 6, 4).contiguous()  # [1, 13, 112, 224, 3, 2(dx), 2(dy)] -> last 12 = (c, dx, dy)!
    # Verify exact channel order matches permute(0, 1, 6, 4, 2, 3, 5): dims (1, 6, 4) = (c, dx, dy) -> exact match!
    x = x.view(C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 12)
    pix_pad = torch.zeros(C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16)
    pix_pad[:, :12] = x
    return video, pix_pad


def normalize_state_minmax(
    state: Union[np.ndarray, torch.Tensor], s_min: torch.Tensor, s_max: torch.Tensor
) -> torch.Tensor:
    """Exact LeRobot Long-WAM state preprocessing: MIN_MAX normalize -> ``clamp(-5, 5)``."""
    s = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
    assert s.numel() == C.PROPRIO_DIM, f"Expected state dim {C.PROPRIO_DIM}, got {s.numel()}"
    denom = s_max.float() - s_min.float()
    denom = torch.where(denom == 0, torch.full_like(denom, 1e-8), denom)
    norm = 2.0 * (s - s_min.float()) / denom - 1.0
    return norm.clamp(-5.0, 5.0)


def postprocess_actions_longwam(
    actions_norm: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    toggle_dims: Tuple[int, ...] = (-1,),
) -> torch.Tensor:
    """Exact LeRobot Long-WAM postprocessor: MIN_MAX unnormalize + ``LongWAMActionToggle``."""
    a = actions_norm.float().clone()
    denom = a_max.float() - a_min.float()
    denom = torch.where(denom == 0, torch.full_like(denom, 1e-8), denom)
    a = (a + 1.0) * 0.5 * denom + a_min.float()
    adim = a.shape[-1]
    for d in toggle_dims:
        rd = d if d >= 0 else adim + d
        a[..., rd] = torch.sign(1.0 - 2.0 * a[..., rd])
    return a


def make_future_noise_tokens(
    seed: Optional[int] = C.DEFAULT_INFERENCE_SEED,
    future_latent: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate/repack future video noise matching ``LongWAMPolicy._predict`` exactly.

    Returns:
      - ``future_5d``: ``[1, 48, 2, 14, 28]`` bf16 (exact shape drawn from ``torch.randn``)
      - ``future_tok``: ``[7 * 32, 192]`` fp32 in ``(dy, dx, c)`` patch order (rows 0..195 valid, 196..223 zero)
    """
    if future_latent is None:
        gen = None if seed is None else torch.Generator(device="cpu").manual_seed(int(seed))
        raw = torch.randn(
            (1, C.V_IN_CHANNELS, C.FUTURE_FRAMES, C.LATENT_H, C.LATENT_W),
            generator=gen,
            device="cpu",
            dtype=torch.float32,
        )
        future_5d = raw.to(torch.bfloat16)
    else:
        future_5d = future_latent.detach().cpu().to(torch.bfloat16).clone()

    # Pack [1, 48, 2, 14, 28] -> [2, 7, 2(dy), 14, 2(dx), 48] -> [196, 192] in (dy, dx, c) order!
    t = future_5d[0].float()  # [48, 2, 14, 28]
    t = t.view(C.V_IN_CHANNELS, C.FUTURE_FRAMES, C.VIDEO_GRID_H, 2, C.VIDEO_GRID_W, 2)
    t = t.permute(1, 2, 4, 3, 5, 0).contiguous().reshape(C.FUTURE_TOKENS, C.V_PATCH_DIM)
    out = torch.zeros(C.FUTURE_MT * 32, C.V_PATCH_DIM, dtype=torch.float32)
    out[: C.FUTURE_TOKENS] = t
    return future_5d, out


def make_action_noise(
    seed: Optional[int] = C.DEFAULT_INFERENCE_SEED,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return ``[96, 32]`` fp32 noise tensor whose ``[:80, :7]`` matches ``LongWAMPolicy._predict``."""
    out = torch.zeros(C.ACTION_MT * 32, 32, dtype=torch.float32)
    if noise is not None:
        n = noise.detach().cpu().to(torch.bfloat16).float()
        if n.ndim == 3:
            n = n[0]
        out[: C.ACTION_HORIZON, : C.ACTION_DIM] = n[: C.ACTION_HORIZON, : C.ACTION_DIM]
        return out
    gen = None if seed is None else torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn((1, C.ACTION_HORIZON, C.ACTION_DIM), generator=gen, device="cpu", dtype=torch.float32)[0]
    out[: C.ACTION_HORIZON, : C.ACTION_DIM] = raw.to(torch.bfloat16).float()
    return out


def compute_flow_schedule(
    steps: int,
    flow_shift: float = C.DEFAULT_FLOW_SHIFT,
    target: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to ``LongWAMPolicy._schedule(steps, ref, target)``.

    Returns:
      - ``timesteps``: ``[steps]`` bf16->fp32 values ``current * 1000``
      - ``deltas``:    ``[steps]`` bf16->fp32 values ``following - current`` (negative!)
    """
    n = int(steps)
    if n == 0:
        return torch.zeros(0, dtype=torch.float32), torch.zeros(0, dtype=torch.float32)
    u = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float32)
    shift = float(flow_shift)
    sigma = shift * u / (1.0 + (shift - 1.0) * u)
    sched = float(target) + (1.0 - float(target)) * sigma
    timesteps = (sched[:-1] * float(C.NUM_TRAIN_TIMESTEPS)).to(torch.bfloat16).float()
    deltas = (sched[1:] - sched[:-1]).to(torch.bfloat16).float()
    return timesteps, deltas


def timesteps_proj_wan(timesteps: torch.Tensor, dim: int = C.V_FREQ_DIM) -> torch.Tensor:
    """Bit-exact match to ``diffusers.models.embeddings.Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)``."""
    half = dim // 2
    exponent = -torch.log(torch.tensor(10000.0, dtype=torch.float32)) * torch.arange(half, dtype=torch.float32) / float(half)
    freqs = torch.exp(exponent)
    args = timesteps.float()[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _rope_freqs_1d_real(max_seq_len: int, dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to ``get_1d_rotary_pos_embed(dim, max_seq_len, theta, use_real=True, freqs_dtype=float64)`` (half width)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / float(dim)))
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float64), freqs)
    return angles.cos().float(), angles.sin().float()


def build_video_3d_rope_tables() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 3D RoPE ``(cos, sin)`` tables for Clean (frames 0..3 -> 392 tok -> 13 tiles) and Future (frames 4..5 -> 196 tok -> 7 tiles).

    Matches ``[even_64, odd_64]`` EO head-channel permutation:
      ``e' = e * cos - o * sin``, ``o' = e * sin + o * cos``.
    Returns ``(cos_clean [416, 64], sin_clean [416, 64], cos_fut [224, 64], sin_fut [224, 64])`` float32.
    """
    hd = C.V_HD  # 128
    h_dim = w_dim = 2 * (hd // 6)  # 42 -> 21 pairs
    t_dim = hd - h_dim - w_dim     # 44 -> 22 pairs
    ct, st = _rope_freqs_1d_real(1024, t_dim)
    ch, sh = _rope_freqs_1d_real(1024, h_dim)
    cw, sw = _rope_freqs_1d_real(1024, w_dim)

    F_, H_, W_ = C.TOTAL_FRAMES, C.VIDEO_GRID_H, C.VIDEO_GRID_W  # (6, 7, 14)
    cos_all = torch.cat(
        [
            ct[:F_].view(F_, 1, 1, -1).expand(F_, H_, W_, -1),
            ch[:H_].view(1, H_, 1, -1).expand(F_, H_, W_, -1),
            cw[:W_].view(1, 1, W_, -1).expand(F_, H_, W_, -1),
        ],
        dim=-1,
    ).reshape(F_ * H_ * W_, hd // 2)  # [588, 64]
    sin_all = torch.cat(
        [
            st[:F_].view(F_, 1, 1, -1).expand(F_, H_, W_, -1),
            sh[:H_].view(1, H_, 1, -1).expand(F_, H_, W_, -1),
            sw[:W_].view(1, 1, W_, -1).expand(F_, H_, W_, -1),
        ],
        dim=-1,
    ).reshape(F_ * H_ * W_, hd // 2)  # [588, 64]

    cos_clean = torch.ones(C.CLEAN_MT * 32, hd // 2, dtype=torch.float32)
    sin_clean = torch.zeros(C.CLEAN_MT * 32, hd // 2, dtype=torch.float32)
    cos_clean[: C.CLEAN_TOKENS] = cos_all[: C.CLEAN_TOKENS]
    sin_clean[: C.CLEAN_TOKENS] = sin_all[: C.CLEAN_TOKENS]

    cos_fut = torch.ones(C.FUTURE_MT * 32, hd // 2, dtype=torch.float32)
    sin_fut = torch.zeros(C.FUTURE_MT * 32, hd // 2, dtype=torch.float32)
    cos_fut[: C.FUTURE_TOKENS] = cos_all[C.CLEAN_TOKENS : C.CLEAN_TOKENS + C.FUTURE_TOKENS]
    sin_fut[: C.FUTURE_TOKENS] = sin_all[C.CLEAN_TOKENS : C.CLEAN_TOKENS + C.FUTURE_TOKENS]

    return cos_clean, sin_clean, cos_fut, sin_fut


def build_action_1d_rope_tables() -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 1D RoPE ``(cos, sin)`` tables for 80 action tokens padded to 96 (3 tiles): ``[96, 64]`` float32."""
    c, s = _rope_freqs_1d_real(C.ACTION_HORIZON, C.A_HD)  # [80, 64]
    cos_a = torch.ones(C.ACTION_MT * 32, C.A_HD // 2, dtype=torch.float32)
    sin_a = torch.zeros(C.ACTION_MT * 32, C.A_HD // 2, dtype=torch.float32)
    cos_a[: C.ACTION_HORIZON] = c
    sin_a[: C.ACTION_HORIZON] = s
    return cos_a, sin_a


def build_clean_causal_mask_tiles() -> torch.Tensor:
    """Exact block-causal additive mask for Clean Prefill: ``[13, 13, 32, 32]`` bf16.

    Valid tokens 0..391 have ``frame_id = idx // 98`` (0..3).
    Valid query ``q`` attends to valid key ``k`` iff ``frame_id[q] >= frame_id[k]``.
    Padded key columns 392..415 are ``MASK_NEG``; padded query rows 392..415 attend to col 0 (avoids NaN softmax).
    """
    M = C.CLEAN_MT * 32  # 416
    mask = torch.full((M, M), C.MASK_NEG, dtype=torch.float32)
    fids = torch.arange(C.CLEAN_TOKENS) // C.TOKENS_PER_FRAME
    valid = fids[:, None] >= fids[None, :]
    mask[: C.CLEAN_TOKENS, : C.CLEAN_TOKENS] = torch.where(valid, 0.0, C.MASK_NEG)
    mask[C.CLEAN_TOKENS :, 0] = 0.0
    return mask.view(C.CLEAN_MT, 32, C.CLEAN_MT, 32).permute(0, 2, 1, 3).contiguous().to(torch.bfloat16)


def build_future_causal_mask_tiles() -> torch.Tensor:
    """Exact block-causal additive mask for Future Imagine: ``[7, 20, 32, 32]`` bf16.

    Queries: future tokens 0..195 (frame 4 = 0..97, frame 5 = 98..195), padded 196..223.
    Keys: slots 0..12 = clean tokens (0..391 valid, 392..415 pad), slots 13..19 = future tokens (0..195 valid, 196..223 pad).
    """
    Mq = C.FUTURE_MT * 32  # 224
    Mk = C.TOTAL_VIDEO_KV_MT * 32  # 640
    mask = torch.full((Mq, Mk), C.MASK_NEG, dtype=torch.float32)
    # All valid future queries (frames 4 & 5) attend to all valid clean keys (0..391):
    mask[: C.FUTURE_TOKENS, : C.CLEAN_TOKENS] = 0.0
    # Future keys sit at col offset CLEAN_MT * 32 = 416:
    f0 = C.CLEAN_MT * 32
    f_q = torch.arange(C.FUTURE_TOKENS) // C.TOKENS_PER_FRAME  # 0 (frame 4) or 1 (frame 5)
    f_k = torch.arange(C.FUTURE_TOKENS) // C.TOKENS_PER_FRAME
    valid_ff = f_q[:, None] >= f_k[None, :]
    mask[: C.FUTURE_TOKENS, f0 : f0 + C.FUTURE_TOKENS] = torch.where(valid_ff, 0.0, C.MASK_NEG)
    mask[C.FUTURE_TOKENS :, 0] = 0.0
    return mask.view(C.FUTURE_MT, 32, C.TOTAL_VIDEO_KV_MT, 32).permute(0, 2, 1, 3).contiguous().to(torch.bfloat16)


def build_context_cross_mask_tiles() -> torch.Tensor:
    """Exact additive cross-attn mask for context (129 valid in 5 tiles): ``[5, 32, 32]`` bf16."""
    m = torch.zeros(32, C.CONTEXT_MT * 32, dtype=torch.float32)
    m[:, C.CONTEXT_LEN :] = C.MASK_NEG
    return m.view(32, C.CONTEXT_MT, 32).permute(1, 0, 2).contiguous().to(torch.bfloat16)


def build_action_mask_tiles() -> torch.Tensor:
    """4 mask tiles ``[4, 32, 32]`` bf16 for Stage 4 Action Expert:
      - ``[0]``: clean video last tile (kt=12): cols 0..7 valid, 8..31 masked (392 % 32 = 8)
      - ``[1]``: future video last tile (kt=19): cols 0..3 valid, 4..31 masked (196 % 32 = 4)
      - ``[2]``: action last tile (kt=22): cols 0..15 valid, 16..31 masked (80 % 32 = 16)
      - ``[3]``: context cross-attn last tile (kt=4): col 0 valid, 1..31 masked (129 % 32 = 1)
    """
    m = torch.zeros(4, 32, 32, dtype=torch.float32)
    m[0, :, C.CLEAN_TOKENS % 32 :] = C.MASK_NEG   # 8..31
    m[1, :, C.FUTURE_TOKENS % 32 :] = C.MASK_NEG  # 4..31
    m[2, :, C.ACTION_HORIZON % 32 :] = C.MASK_NEG # 16..31
    m[3, :, C.CONTEXT_LEN % 32 :] = C.MASK_NEG    # 1..31
    return m.to(torch.bfloat16).contiguous()


class HostUMT5TextCache:
    """Host CPU UMT5-XXL text encoder loaded directly from Long-WAM checkpoint, cached per task instruction!"""

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        tokenizer_name: str = C.WAN_T5_TOKENIZER_REPO,
        prompt_template: str = C.DEFAULT_PROMPT_TEMPLATE,
        max_len: int = C.TEXT_LEN,
        lazy: bool = True,
    ) -> None:
        self.checkpoint_dir = str(checkpoint_dir)
        self.tokenizer_name = tokenizer_name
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
        from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

        snap = Path(self.checkpoint_dir)
        cfg = json.loads((snap / "config.json").read_text())
        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        enc = UMT5EncoderModel(UMT5Config(**cfg["text_encoder_config"])).to(torch.bfloat16)
        sd: Dict[str, torch.Tensor] = {}
        with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("text_encoder."):
                    sd[k[len("text_encoder.") :]] = f.get_tensor(k).to(torch.bfloat16).clone()
        enc.load_state_dict(sd, strict=False)
        enc.tie_weights()
        enc.eval()
        self._encoder = enc

    def format_prompt(self, instruction: str) -> str:
        clean = " ".join(str(instruction).split())
        return self.prompt_template.format(task=clean)

    @torch.no_grad()
    def encode_task(self, instruction: str, *, raw_prompt: bool = False) -> torch.Tensor:
        """Return cached ``[128, 4096]`` bf16 UMT5 embeddings (padding tokens zeroed, exact Long-WAM semantics)."""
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
            return_tensors="pt",
        )
        ids = out.input_ids.to("cpu")
        mask = out.attention_mask.to("cpu")
        emb = self._encoder(input_ids=ids, attention_mask=mask).last_hidden_state[0].to(torch.bfloat16).clone()
        emb = emb * mask[0, :, None].to(emb.dtype)
        self._cache[prompt] = emb
        return emb

    def seed_cache(self, instruction: str, emb: torch.Tensor, *, raw_prompt: bool = False) -> None:
        prompt = str(instruction) if raw_prompt else self.format_prompt(instruction)
        self._cache[prompt] = emb.detach().cpu().to(torch.bfloat16).reshape(self.max_len, C.TEXT_DIM).clone()

    def unload_encoder(self) -> None:
        """Free ~11 GB host RAM after pre-encoding a fixed set of task prompts."""
        self._encoder = None
