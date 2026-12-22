"""LingBot-VA architecture constants, Compiled vs Runtime presets, 3D RoPE, FlowMatch scheduler, & preprocessing.

Matches ``lerobot/lingbot_va_libero_long`` (and ``lerobot/lingbot_va_base``):
  - 30-layer dual-stream Wan2.2 Video-Action DiT:
      ``H=3072 (D=96 tiles)``, ``F=14336 (FT=448 tiles)``, ``num_heads=24``, ``head_dim=128 (HD=4 tiles)``,
      ``in_channels=48``, ``patch_size=(1, 2, 2) -> 192 (6 tiles)``, ``action_dim=30 (padded 32 = 1 tile)``,
      ``text_dim=4096``, ``freq_dim=256``, ``eps=1e-6``, full-width ``RMSNorm(3072)`` QK-norm,
      ``FP32LayerNorm`` (``norm1``/``norm3``/``norm_out`` non-affine + AdaLN modulation, ``norm2`` affine folded into
      ``attn2.to_q``), exact 3D complex RoPE via ``[even | odd]`` per-head channel permutation,
      exact pad-collapsed text cross-attention (``512 -> 64`` key slots with ``+log(512 - L)`` bias).
  - LIBERO streaming rollout geometry:
      ``height=128, width=128, num_cameras=2`` -> latent ``(8, 16)`` -> ``32`` tokens/frame ->
      ``frame_chunk_size=4`` -> ``128`` video tokens (``4`` tiles exact; ``B=2`` CFG = ``8`` tiles),
      ``action_per_frame=4`` -> ``16`` action tokens (``1`` tile; ``B=2`` commit = ``2`` tiles),
      ``attn_window=30`` -> ``15`` interleaved ``(video[4] + action[1])`` committed chunks + pred/temp = ``80`` KV tiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE, kernel_source_digest

DEFAULT_BASE_WEIGHTS_REPO = "lerobot/lingbot_va_base"
DEFAULT_DEMO_WEIGHTS_REPO = "lerobot/lingbot_va_libero_long"
WAN22_DIFFUSERS_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

# ------------------------------------------------------------------ exact Wan2.2-5B DiT constants
NUM_LAYERS = 30
HIDDEN_DIM = 3072
D_T = HIDDEN_DIM // TILE  # 96
NUM_HEADS = 24
HEAD_DIM = 128
HD_T = HEAD_DIM // TILE  # 4
FFN_DIM = 14336
F_T = FFN_DIM // TILE  # 448
IN_CHANNELS = 48
OUT_CHANNELS = 48
PATCH_SIZE = (1, 2, 2)
PATCH_DIM = IN_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]  # 192
PATCH_T = PATCH_DIM // TILE  # 6
ACTION_DIM = 30
ACTION_DIM_PAD = 32
ACTION_T = ACTION_DIM_PAD // TILE  # 1
TEXT_DIM = 4096
FREQ_DIM = 256
LN_EPS = 1e-6
ATTN_SCALE = 1.0 / math.sqrt(float(HEAD_DIM))  # 0.08838834764831845

# Streaming video/action geometry (LIBERO defaults)
IMG_H = 128
IMG_W = 128
NUM_CAMERAS = 2
LATENT_H = IMG_H // 16  # 8
LATENT_W = (IMG_W // 16) * NUM_CAMERAS  # 16
POST_PATCH_H = LATENT_H // PATCH_SIZE[1]  # 4
POST_PATCH_W = LATENT_W // PATCH_SIZE[2]  # 8
TOKENS_PER_VID_FRAME = POST_PATCH_H * POST_PATCH_W  # 32 (1 exact tile per frame!)
FRAME_CHUNK_SIZE = 4
ACTION_PER_FRAME = 4
VID_TOKENS_PER_CHUNK = FRAME_CHUNK_SIZE * TOKENS_PER_VID_FRAME  # 128
VID_MT_SINGLE = VID_TOKENS_PER_CHUNK // TILE  # 4
VID_MT_CFG = 2 * VID_MT_SINGLE  # 8
ACT_TOKENS_PER_CHUNK = FRAME_CHUNK_SIZE * ACTION_PER_FRAME  # 16
ACT_MT_SINGLE = 1  # 16 rows padded to 32
ACT_MT_CFG = 2  # 2 * 1 tile (tile 0 = pos, tile 1 = neg)

# Streaming KV cache & text cross-attention geometry
ATTN_WINDOW = 30
MAX_COMMITTED_CHUNKS = ATTN_WINDOW // 2  # 15
TILES_PER_COMMITTED_CHUNK = VID_MT_SINGLE + ACT_MT_SINGLE  # 5 (4 vid + 1 act)
MAX_KV_TILES = MAX_COMMITTED_CHUNKS * TILES_PER_COMMITTED_CHUNK + VID_MT_SINGLE + ACT_MT_SINGLE  # 80
MAX_TXT_LEN = 512
TXT_KV_TILES = 2  # 64 slots: up to 63 real tokens + 1 exact pad-collapsed slot with +log(512 - L)
TXT_KV_SLOTS = TXT_KV_TILES * TILE  # 64
MASK_NEG = -1.0e4

# Runtime step limits (baked into persistent MOD_TAB buffer capacity, zero recompile across 1..MAX)
MAX_VIDEO_STEPS = 25  # supports up to 25 denoising steps + 1 clean t=0 KV pass
MAX_ACTION_STEPS = 50
DEFAULT_VIDEO_STEPS = 20
DEFAULT_ACTION_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 5.0
DEFAULT_ACTION_GUIDANCE_SCALE = 1.0
DEFAULT_SNR_SHIFT = 5.0
DEFAULT_ACTION_SNR_SHIFT = 0.05
USED_ACTION_CHANNEL_IDS = (0, 1, 2, 3, 4, 5, 6)

# K-block tile size (16 K-tiles -> 6 blocks for D=96, 28 blocks for F=448)
K_BLOCK = 16
N_KB_D = D_T // K_BLOCK  # 6
N_KB_F = F_T // K_BLOCK  # 28

KDIR = Path(__file__).resolve().parent / "kernels"


def lingbot_va_kernel_files() -> Tuple[Path, ...]:
    if not KDIR.is_dir():
        return ()
    return tuple(sorted(p for p in KDIR.iterdir() if p.suffix in (".cpp", ".hpp")))


def lingbot_va_kernel_digest() -> str:
    files = lingbot_va_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


@dataclass(frozen=True)
class LingBotVACompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    frame_chunk_size: int = FRAME_CHUNK_SIZE
    action_per_frame: int = ACTION_PER_FRAME
    max_kv_tiles: int = MAX_KV_TILES
    txt_kv_tiles: int = TXT_KV_TILES
    num_layers: int = NUM_LAYERS

    @property
    def vid_tokens(self) -> int:
        return self.frame_chunk_size * TOKENS_PER_VID_FRAME

    @property
    def act_tokens(self) -> int:
        return self.frame_chunk_size * self.action_per_frame


def make_preset(
    *,
    grid_x: int = 11,
    grid_y: int = 10,
    num_cameras: int = NUM_CAMERAS,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> LingBotVACompiledPreset:
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    if num_cameras != 2:
        raise ValueError(f"num_cameras={num_cameras} unsupported for LIBERO width-concat preset (expected 2)")
    return LingBotVACompiledPreset(
        name=f"c{num_cameras}_f{FRAME_CHUNK_SIZE}_a{ACTION_PER_FRAME}_kv{MAX_KV_TILES}_g{grid_x}x{grid_y}",
        grid_x=grid_x,
        grid_y=grid_y,
        num_cameras=num_cameras,
        prompt_bucket=TXT_KV_SLOTS,
        action_row_bucket=TILE,
        mm_fidelity=int(mm_fidelity),
        att_fidelity=int(att_fidelity),
        extra_defines=(
            ("LVA_NCOL", str(grid_x)),
            ("LVA_MM_FID", str(int(mm_fidelity))),
            ("LVA_ATT_FID", str(int(att_fidelity))),
        ),
    )


@dataclass
class LingBotVARuntimeRequest(RuntimeRequest):
    """Runtime parameters varying per boot or per request WITHOUT recompiling any C++ kernel or trace."""

    num_video_steps: int = DEFAULT_VIDEO_STEPS
    num_action_steps: int = DEFAULT_ACTION_STEPS
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    action_guidance_scale: float = DEFAULT_ACTION_GUIDANCE_SCALE
    snr_shift: float = DEFAULT_SNR_SHIFT
    action_snr_shift: float = DEFAULT_ACTION_SNR_SHIFT
    seed: Optional[int] = 0

    def __post_init__(self) -> None:
        self.num_steps = int(self.num_video_steps) + int(self.num_action_steps)
        self.dt = -1.0 / float(max(1, self.num_action_steps))
        self.prompt_bucket = TXT_KV_SLOTS


# ------------------------------------------------------------------ exact FlowMatch scheduler
def compute_flow_match_schedule(
    num_inference_steps: int,
    *,
    shift: float,
    num_train_timesteps: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact match to ``lerobot.policies.lingbot_va.utils.FlowMatchScheduler`` with ``extra_one_step=True, sigma_min=0.0``.

    Returns:
      - ``sigmas``: ``[N]`` fp32
      - ``timesteps``: ``[N]`` fp32 (``sigmas * 1000``)
      - ``deltas``: ``[N]`` fp32 (``sigma_{i+1} - sigma_i``, with ``sigma_N = 0.0``)
    """
    n = int(num_inference_steps)
    if n < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {n}")
    sigmas = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float32)[:-1]
    sigmas = (shift * sigmas) / (1.0 + (shift - 1.0) * sigmas)
    timesteps = sigmas * float(num_train_timesteps)
    next_sigmas = torch.cat([sigmas[1:], torch.zeros(1, dtype=torch.float32)], dim=0)
    deltas = next_sigmas - sigmas
    return sigmas, timesteps, deltas


# ------------------------------------------------------------------ exact 3D RoPE ([even | odd] layout)
def _wan_rope_bases(head_dim: int = HEAD_DIM, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    f_dim = head_dim - 2 * (head_dim // 3)  # 44 -> 22 pairs
    h_dim = head_dim // 3  # 42 -> 21 pairs
    w_dim = head_dim // 3  # 42 -> 21 pairs
    f_base = 1.0 / (theta ** (torch.arange(0, f_dim, 2, dtype=torch.float64)[: f_dim // 2] / float(f_dim)))
    h_base = 1.0 / (theta ** (torch.arange(0, h_dim, 2, dtype=torch.float64)[: h_dim // 2] / float(h_dim)))
    w_base = 1.0 / (theta ** (torch.arange(0, w_dim, 2, dtype=torch.float64)[: w_dim // 2] / float(w_dim)))
    return f_base, h_base, w_base


_ROPE_BASES = _wan_rope_bases(HEAD_DIM, 10000.0)


def get_mesh_id(
    f: int,
    h: int,
    w: int,
    t: int,
    f_w: int = 1,
    f_shift: int = 0,
    action: bool = False,
) -> torch.Tensor:
    """Exact match to ``lerobot.policies.lingbot_va.utils.get_mesh_id``."""
    f_idx = torch.arange(f_shift, f + f_shift) * f_w
    h_idx = torch.arange(h)
    w_idx = torch.arange(w)
    ff, hh, ww = torch.meshgrid(f_idx, h_idx, w_idx, indexing="ij")
    if action:
        ff_offset = (torch.ones([h]).cumsum(0) / (h + 1)).view(1, -1, 1)
        ff = ff + ff_offset
        hh = torch.ones_like(hh) * -1
        ww = torch.ones_like(ww) * -1
    grid_id = torch.cat([ff.unsqueeze(0), hh.unsqueeze(0), ww.unsqueeze(0)], dim=0).flatten(1)
    grid_id = torch.cat([grid_id, torch.full_like(grid_id[:1], t)], dim=0)
    return grid_id


def build_wan_rope_cos_sin_eo(
    frame_st_id: int,
    *,
    action_mode: bool,
    frame_chunk_size: int = FRAME_CHUNK_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos_full, sin_signed)`` of shape ``[L_pad, 128]`` bf16 for ``[even(64) | odd(64)]`` per-head RoPE:

      ``out[:64] = x[:64] * cos_full[:64] + x[64:] * sin_signed[:64]``  (``sin_signed[:64] = -sin``)
      ``out[64:] = x[64:] * cos_full[64:] + x[:64] * sin_signed[64:]``  (``sin_signed[64:] = +sin``)

    Exact match to complex adjacent-pair rotation ``(x_{2m} + i x_{2m+1}) * exp(i * freq_m)``!
    """
    if action_mode:
        gid = get_mesh_id(frame_chunk_size, ACTION_PER_FRAME, 1, 1, 1, frame_st_id, action=True)
        l_pad = TILE  # 16 padded to 32
    else:
        gid = get_mesh_id(frame_chunk_size, POST_PATCH_H, POST_PATCH_W, 0, 1, frame_st_id, action=False)
        l_pad = frame_chunk_size * TOKENS_PER_VID_FRAME  # 128 exact

    f_base, h_base, w_base = _ROPE_BASES
    f_freqs = gid[0, :].to(torch.float64)[:, None] * f_base[None, :]
    h_freqs = gid[1, :].to(torch.float64)[:, None] * h_base[None, :]
    w_freqs = gid[2, :].to(torch.float64)[:, None] * w_base[None, :]
    freqs = torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).float()  # [L, 64]
    c = torch.cos(freqs)
    s = torch.sin(freqs)

    cos_full = torch.zeros(l_pad, HEAD_DIM, dtype=torch.float32)
    sin_signed = torch.zeros(l_pad, HEAD_DIM, dtype=torch.float32)
    l_real = freqs.shape[0]
    cos_full[:l_real, :64] = c
    cos_full[:l_real, 64:] = c
    sin_signed[:l_real, :64] = -s
    sin_signed[:l_real, 64:] = s
    if l_real < l_pad:
        cos_full[l_real:, :] = 1.0
    return cos_full.to(torch.bfloat16).contiguous(), sin_signed.to(torch.bfloat16).contiguous()


def eo_head_perm(num_heads: int = NUM_HEADS, head_dim: int = HEAD_DIM) -> torch.Tensor:
    """Permutation index ``[num_heads * head_dim]`` mapping each 128-d head to ``[even(64) | odd(64)]``."""
    half = head_dim // 2
    per_head = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)], dim=0)
    offsets = (torch.arange(num_heads) * head_dim)[:, None]
    return (offsets + per_head[None, :]).reshape(-1)


# ------------------------------------------------------------------ patch / unpatch & preprocessing
def patchify_video_latents(latents: torch.Tensor) -> torch.Tensor:
    """``[1, 48, F, 8, 16]`` -> ``[F * 32, 192]`` fp32."""
    b, c, f, h, w = latents.shape
    assert b == 1 and c == IN_CHANNELS and h == LATENT_H and w == LATENT_W
    x = latents.reshape(1, c, f, 1, h // 2, 2, w // 2, 2)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return x.reshape(f * TOKENS_PER_VID_FRAME, PATCH_DIM).float()


def unpatchify_video_latents(seq: torch.Tensor, frame_chunk_size: int = FRAME_CHUNK_SIZE) -> torch.Tensor:
    """``[F * 32, 192]`` -> ``[1, 48, F, 8, 16]`` fp32."""
    x = seq.reshape(1, frame_chunk_size, POST_PATCH_H, POST_PATCH_W, IN_CHANNELS, 1, 2, 2)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return x.reshape(1, IN_CHANNELS, frame_chunk_size, LATENT_H, LATENT_W).float()


def preprocess_camera_frame(
    img_rgb: np.ndarray | torch.Tensor,
    *,
    image_hflip: bool = True,
    height: int = IMG_H,
    width: int = IMG_W,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact match to ``LingBotVAPolicy._camera_frame``: ``[1, 3, 1, H, W]`` scaled to ``[-1, 1]``.

    Input ``img_rgb`` is an upright LeRobot RGB frame (``[H, W, 3]`` uint8/float or ``[3, H, W]`` float in ``[0, 1]``).
    With ``image_hflip=True`` (matching ``lerobot/lingbot_va_libero_long/config.json``), applies horizontal flip
    to undo ``LiberoProcessorStep``'s extra H-flip.
    """
    if isinstance(img_rgb, np.ndarray):
        arr = np.array(img_rgb, copy=True) if not img_rgb.flags.writeable else np.ascontiguousarray(img_rgb)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(arr).unsqueeze(0)
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img_rgb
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
    if image_hflip:
        t = torch.flip(t, dims=[-1])
    t = F.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)
    t = t * 2.0 - 1.0
    return t.unsqueeze(2).to(dtype)


def unnormalize_actions_quantiles(
    actions_norm: torch.Tensor | np.ndarray,
    q01: Optional[torch.Tensor],
    q99: Optional[torch.Tensor],
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """Exact match to LeRobot ``UnnormalizerProcessorStep`` (``QUANTILES``): ``(a + 1)/2 * (q99 - q01) + q01``."""
    a = torch.as_tensor(actions_norm, dtype=torch.float32).clone()
    if q01 is not None and q99 is not None:
        n = min(a.shape[-1], q01.numel())
        q01_f = q01[:n].float()
        q99_f = q99[:n].float()
        denom = torch.where((q99_f - q01_f).abs() < eps, torch.zeros_like(q01_f), q99_f - q01_f)
        a[..., :n] = (a[..., :n] + 1.0) * 0.5 * denom + q01_f
    return a.cpu().numpy()
