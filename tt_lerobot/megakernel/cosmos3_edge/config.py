"""Cosmos3-Edge (`lerobot/Cosmos3-Edge-Policy-LIBERO`) geometry, presets, preprocessing, M-RoPE, & UniPC/Euler schedules."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import CompiledPreset, TILE, f32_bits, kernel_source_digest

# ------------------------------------------------------------------ Nemotron-3 Dense VL MoT geometry
DEFAULT_BASE_WEIGHTS_REPO = "nvidia/Cosmos3-Edge"
DEFAULT_DEMO_WEIGHTS_REPO = "lerobot/Cosmos3-Edge-Policy-LIBERO"

NUM_LAYERS = 28
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 9216
NUM_Q_HEADS = 16
NUM_KV_HEADS = 8
GQA_GROUP = NUM_Q_HEADS // NUM_KV_HEADS  # 2
HEAD_DIM = 128
RMS_EPS = 1e-5
ROPE_THETA = 100_000_000.0
MROPE_SECTION = (24, 20, 20)
ATTN_SCALE = 1.0 / math.sqrt(float(HEAD_DIM))

# Tile counts (TILE = 32)
D_T = HIDDEN_SIZE // TILE          # 64
I_T = INTERMEDIATE_SIZE // TILE    # 288
HD_T = HEAD_DIM // TILE            # 4
NQ_T = NUM_Q_HEADS * HD_T          # 64
NKV_T = NUM_KV_HEADS * HD_T        # 32
NQKV_T = NQ_T + 2 * NKV_T          # 128

# Video latent & action stream geometry (LIBERO 2-cam side-by-side 256x256 -> canvas 192x320 -> content 160x320)
NUM_CAMERAS = 2
VIEW_SIZE = (256, 256)
CANVAS_H, CANVAS_W = 192, 320
CONTENT_H, CONTENT_W = 160, 320
VAE_Z_DIM = 48
VAE_TEMPORAL_COMP = 4
VAE_SPATIAL_COMP = 16
LATENT_PATCH_SIZE = 2
CHUNK_SIZE = 16
N_ACTION_STEPS = 16
ORIGINAL_ACTION_DIM = 10
MAX_ACTION_DIM = 64
DOMAIN_ID = 5
FPS = 20.0
BASE_FPS = 24.0
TEMPORAL_MODALITY_MARGIN = 15000
NUM_TRAIN_TIMESTEPS = 1000
TIMESTEP_SCALE = 0.001
TIMESTEP_EMBED_DIM = 256

NUM_LATENT_FRAMES = 1 + CHUNK_SIZE // VAE_TEMPORAL_COMP  # 5
LATENT_H = CONTENT_H // VAE_SPATIAL_COMP                 # 10
LATENT_W = CONTENT_W // VAE_SPATIAL_COMP                 # 20
GRID_H = LATENT_H // LATENT_PATCH_SIZE                   # 5
GRID_W = LATENT_W // LATENT_PATCH_SIZE                   # 10
TOKENS_PER_FRAME = GRID_H * GRID_W                       # 50
NUM_VIDEO_TOKENS = NUM_LATENT_FRAMES * TOKENS_PER_FRAME  # 250
PATCH_DIM = LATENT_PATCH_SIZE * LATENT_PATCH_SIZE * VAE_Z_DIM  # 192
PATCH_T = PATCH_DIM // TILE                              # 6
ACT_DIM_T = MAX_ACTION_DIM // TILE                       # 2

# Tile-aligned permutation of generation stream (exact equivalence under bidirectional attention):
#   Tile rows 0..7 (256 rows): video tokens 0..249 (rows 0..49 clean frame 0, 50..249 noisy frames 1..4, 250..255 pad)
#   Tile row  8    (32 rows):  action tokens 0..15 (rows 256..271 noisy actions, 272..287 pad)
VID_TILES = 8
ACT_TILES = 1
GEN_TILES = VID_TILES + ACT_TILES                        # 9
GEN_ROWS_PAD = GEN_TILES * TILE                          # 288

# Supported compiled prompt buckets (tokens -> PT = bucket / 32 <= 8)
# p224 (PT=7, NKT=7+9=16 -> NP_ATTN=2) avoids the 3rd FlashAttn chunk cliff at p256 (NKT=17 -> NP_ATTN=3)!
SUPPORTED_PROMPT_BUCKETS = (128, 192, 224, 256)
MAX_NUM_STEPS = 32
DEFAULT_NUM_STEPS = 30
DEFAULT_SAMPLING_SHIFT = 5.0
DEFAULT_SAMPLER = "unipc"
MASK_NEG = -1e4

CONCAT_VIEW_TEMPLATE = "This video contains concatenated views from multiple camera perspectives."
DEFAULT_VIEW_DESCRIPTION = "The left half shows the third-person view; the right half shows the wrist-mounted camera."
START_OF_GENERATION = "<|vision_start|>"

CTRL_WORDS_PER_STEP = 10
CTRL_HEADER_WORDS = 4
CTRL_TOTAL_WORDS = 512  # >= 4 + 32 * 10 = 324 -> 2048 B ROW_MAJOR


@dataclass(frozen=True)
class Cosmos3EdgeCompiledPreset(CompiledPreset):
    """Compile-time parameters baked into Stage 1 (`C3E_PREFIX`) & Stage 2 (`C3E_GEN_DENOISE`)."""

    pt: int = 6          # prompt_bucket // 32 (4, 6, or 8)
    gt: int = GEN_TILES  # 9


def make_preset(
    *,
    prompt_bucket: int = 192,
    grid_x: int = 11,
    grid_y: int = 10,
    num_cameras: int = NUM_CAMERAS,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Cosmos3EdgeCompiledPreset:
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"Unsupported prompt_bucket={prompt_bucket} (expected in {SUPPORTED_PROMPT_BUCKETS})")
    pt = prompt_bucket // TILE
    return Cosmos3EdgeCompiledPreset(
        name=f"c{num_cameras}_p{prompt_bucket}_g{GEN_ROWS_PAD}",
        grid_x=int(grid_x),
        grid_y=int(grid_y),
        num_cameras=int(num_cameras),
        prompt_bucket=int(prompt_bucket),
        action_row_bucket=TILE,
        mm_fidelity=int(mm_fidelity),
        att_fidelity=int(att_fidelity),
        pt=int(pt),
        gt=GEN_TILES,
    )


def cosmos3_edge_kernel_digest() -> str:
    kdir = Path(__file__).resolve().parent / "kernels"
    srcs = sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp"))
    return kernel_source_digest(srcs)


# ------------------------------------------------------------------ Video Canvas & Prompt Preprocessing
def compose_libero_canvas(
    agentview_rgb: np.ndarray | torch.Tensor,
    wrist_rgb: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Exact match to ``Cosmos3VideoCanvasProcessorStep`` for 2x 256x256 LIBERO RGB cameras.

    Returns ``pixel_values_videos_gen`` of shape ``[1, 3, 1, 192, 320]`` float32 in ``[-1, 1]``.
    """
    views: List[torch.Tensor] = []
    for img in (agentview_rgb, wrist_rgb):
        if isinstance(img, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(img))
        else:
            t = img.detach().cpu()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)  # [3, H, W]
        if t.dtype == torch.uint8:
            t = t.float() / 255.0
        else:
            t = t.float()
            if t.max().item() > 1.5:
                t = t / 255.0
        t = t.unsqueeze(0)  # [1, 3, H, W]
        if tuple(t.shape[-2:]) != VIEW_SIZE:
            t = F.interpolate(t * 255.0, size=VIEW_SIZE, mode="bilinear", align_corners=False, antialias=True)
            t = t.round().clamp(0, 255) / 255.0
        views.append(t)

    # Concatenate side-by-side [1, 3, 256, 512], truncate to uint8 as Cosmos3VideoCanvasProcessorStep does
    side_by_side = torch.cat(views, dim=-1)  # [1, 3, 256, 512]
    frames_u8 = (side_by_side * 255.0).clamp(0, 255).to(torch.uint8)

    # Fit to (192, 320) canvas -> content (160, 320) bicubic antialiased + 32px bottom reflect pad
    resized = F.interpolate(
        frames_u8.float(), size=(CONTENT_H, CONTENT_W), mode="bicubic", align_corners=False, antialias=True
    )
    resized = resized.clamp(0, 255).round().to(torch.uint8)
    pad_bottom = CANVAS_H - CONTENT_H  # 32
    pad_right = CANVAS_W - CONTENT_W   # 0
    canvas_u8 = F.pad(resized.float(), (0, pad_right, 0, pad_bottom), mode="reflect").to(torch.uint8)
    # [1, 3, 1, 192, 320] in [-1, 1]
    return canvas_u8.unsqueeze(2).float() / 127.5 - 1.0


def format_cosmos3_prompt_json(
    task: str,
    *,
    view_description: str = DEFAULT_VIEW_DESCRIPTION,
    fps: float = FPS,
    chunk_size: int = CHUNK_SIZE,
    canvas_h: int = CANVAS_H,
    canvas_w: int = CANVAS_W,
    idle_frames: int = 0,
    use_state: bool = False,
) -> str:
    """Exact match to ``Cosmos3PromptProcessorStep.caption``."""
    task = task.strip()
    if not task:
        return ""
    if not task.endswith((".", "!", "?")):
        task = f"{task}."
    duration = (chunk_size + 1) / fps
    rounded = round(duration)
    aspect_ratio = "16,9" if (canvas_w, canvas_h) == (320, 192) else f"{canvas_w // math.gcd(canvas_w, canvas_h)},{canvas_h // math.gcd(canvas_w, canvas_h)}"
    framing = " ".join(s for s in (CONCAT_VIEW_TEMPLATE, view_description.strip()) if s)
    payload = {
        "cinematography": {"framing": framing},
        "actions": [
            {
                "time": f"0:00-{rounded // 60}:{rounded % 60:02d}",
                "description": task,
                "idle_frame": f"{idle_frames} out of {chunk_size + int(use_state)}.",
            }
        ],
        "duration": f"{int(duration)}s",
        "fps": float(int(fps)),
        "resolution": {"H": canvas_h, "W": canvas_w},
        "aspect_ratio": aspect_ratio,
    }
    return json.dumps(payload)


class Cosmos3EdgeTokenizer:
    """Exact match to ``Cosmos3TokenizerProcessorStep.encode`` using saved local ``tokenizer/``."""

    def __init__(
        self,
        tokenizer_dir: str | Path,
        *,
        view_description: str = DEFAULT_VIEW_DESCRIPTION,
        fps: float = FPS,
        chunk_size: int = CHUNK_SIZE,
        use_state: bool = False,
    ) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        self.view_description = view_description
        self.fps = float(fps)
        self.chunk_size = int(chunk_size)
        self.use_state = bool(use_state)
        self._suffix = self._tok.eos_token + START_OF_GENERATION

    def tokenize(self, instruction: str) -> List[int]:
        prompt = format_cosmos3_prompt_json(
            instruction,
            view_description=self.view_description,
            fps=self.fps,
            chunk_size=self.chunk_size,
            use_state=self.use_state,
        )
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + self._suffix
        ids = self._tok(text, add_special_tokens=False)["input_ids"]
        return [int(x) for x in ids]


# ------------------------------------------------------------------ Exact 3D Interleaved M-RoPE & Masks
def _recompose_mrope(freq_3_l_half: torch.Tensor) -> torch.Tensor:
    """Exact ``Qwen3VLTextRotaryEmbedding.recomposition_frequencies`` with section [24, 20, 20]."""
    out = freq_3_l_half[0].clone()
    for dim, offset in ((1, 1), (2, 2)):
        length = MROPE_SECTION[dim] * 3
        out[..., offset:length:3] = freq_3_l_half[dim, ..., offset:length:3]
    return torch.cat([out, out], dim=-1)  # [L, 128]


def _make_split_half_cos_sin(pos_3_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(cos [L, 128], sin_signed [L, 128])`` bf16 where first half of sin is negated.

    Split-half RoPE with ``sin_signed = [-sin[:64], +sin[64:]]`` lets the kernel compute:
      ``out0 = xa * cos0 + xb * sin_signed0``
      ``out1 = xb * cos1 + xa * sin_signed1``
    identically to ``apply_rotary_pos_emb``!
    """
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    freqs = pos_3_l.float().unsqueeze(-1) * inv_freq[None, None, :]  # [3, L, 64]
    cos = _recompose_mrope(freqs.cos())  # [L, 128]
    sin = _recompose_mrope(freqs.sin())  # [L, 128]
    sin_signed = sin.clone()
    sin_signed[:, : HEAD_DIM // 2] = -sin_signed[:, : HEAD_DIM // 2]
    return cos.to(torch.bfloat16).contiguous(), sin_signed.to(torch.bfloat16).contiguous()


def build_prompt_and_gen_inputs(
    token_ids: Sequence[int],
    preset: Cosmos3EdgeCompiledPreset,
) -> Dict[str, Any]:
    """Build padded tokens, causal text mask, bidirectional gen mask, and exact M-RoPE tables for one bucket."""
    p_len = preset.prompt_bucket
    n_valid = len(token_ids)
    if n_valid > p_len:
        raise ValueError(f"Prompt length {n_valid} exceeds bucket {p_len}")

    # 1. Padded token IDs [1, P] uint32
    toks = torch.zeros(1, p_len, dtype=torch.int32)
    toks[0, :n_valid] = torch.tensor(token_ids, dtype=torch.int32)

    # 2. Causal + padding mask for Understanding pathway [P, P] bf16
    mask_2d = torch.full((p_len, p_len), MASK_NEG, dtype=torch.float32)
    tril = torch.tril(torch.ones(n_valid, n_valid, dtype=torch.bool))
    mask_2d[:n_valid, :n_valid] = torch.where(tril, 0.0, MASK_NEG)
    # Padded query rows attend to token 0 so softmax never sees all -1e4 (zero NaNs!)
    if n_valid < p_len:
        mask_2d[n_valid:, 0] = 0.0

    # 3. Text M-RoPE positions [3, P] (valid tokens 0..n_valid-1, padded tokens 0)
    pos_text = torch.zeros(3, p_len, dtype=torch.float32)
    ar = torch.arange(n_valid, dtype=torch.float32)
    pos_text[:, :n_valid] = ar[None, :]
    cos_p, sin_p = _make_split_half_cos_sin(pos_text)

    # 4. Generation stream M-RoPE positions [3, 288] in tile-aligned layout:
    #    rows 0..249: 5 latent frames x (5x10) video tokens
    #    rows 250..255: video pad (positions 0, masked out)
    #    rows 256..271: 16 action tokens
    #    rows 272..287: action pad (positions 0, masked out)
    gen_start = float(n_valid - 1) + 1.0 + float(TEMPORAL_MODALITY_MARGIN)
    tokens_per_second = BASE_FPS / float(VAE_TEMPORAL_COMP)
    second_per_grid_t = float(VAE_TEMPORAL_COMP) / FPS
    frame_step = tokens_per_second * second_per_grid_t  # 1.2

    pos_gen = torch.zeros(3, GEN_ROWS_PAD, dtype=torch.float32)
    frames = torch.arange(NUM_LATENT_FRAMES, dtype=torch.float32)
    vid_t = (gen_start + frames * frame_step)[:, None].expand(-1, TOKENS_PER_FRAME).reshape(-1)
    vid_h = torch.arange(GRID_H, dtype=torch.float32).repeat_interleave(GRID_W).repeat(NUM_LATENT_FRAMES)
    vid_w = torch.arange(GRID_W, dtype=torch.float32).repeat(GRID_H * NUM_LATENT_FRAMES)
    pos_gen[0, :NUM_VIDEO_TOKENS] = vid_t
    pos_gen[1, :NUM_VIDEO_TOKENS] = vid_h
    pos_gen[2, :NUM_VIDEO_TOKENS] = vid_w

    # Case A (use_state=False): action_start_frame_offset = 1
    act_frames = torch.arange(CHUNK_SIZE, dtype=torch.float32) + 1.0
    act_t = gen_start + act_frames * (frame_step / float(VAE_TEMPORAL_COMP))
    act_row0 = VID_TILES * TILE  # 256
    pos_gen[0, act_row0 : act_row0 + CHUNK_SIZE] = act_t
    cos_g, sin_g = _make_split_half_cos_sin(pos_gen)

    # 5. Bidirectional key validity mask for Generation pathway [32, (PT + 9)*32] bf16
    total_kv = p_len + GEN_ROWS_PAD
    mask_gen = torch.full((TILE, total_kv), MASK_NEG, dtype=torch.float32)
    mask_gen[:, :n_valid] = 0.0
    mask_gen[:, p_len : p_len + NUM_VIDEO_TOKENS] = 0.0
    mask_gen[:, p_len + act_row0 : p_len + act_row0 + CHUNK_SIZE] = 0.0

    return {
        "tokens": toks.contiguous(),
        "mask_2d": mask_2d.to(torch.bfloat16).contiguous(),
        "cos_p": cos_p,
        "sin_p": sin_p,
        "cos_g": cos_g,
        "sin_g": sin_g,
        "mask_gen": mask_gen.to(torch.bfloat16).contiguous(),
        "n_valid_prefix": n_valid,
    }


def build_video_noisy_mask_tiles() -> torch.Tensor:
    """``[VID_TILES * 32, 32]`` bf16 row-broadcast mask: 1.0 on rows 50..249 (noisy frames 1..4), 0.0 on 0..49 & 250..255."""
    m = torch.zeros(VID_TILES * TILE, TILE, dtype=torch.float32)
    m[TOKENS_PER_FRAME:NUM_VIDEO_TOKENS, :] = 1.0
    return m.to(torch.bfloat16).contiguous()


def build_action_noisy_mask_tiles() -> torch.Tensor:
    """``[ACT_DIM_T * 32, 32]`` bf16 tile mask: tile 0 has 1.0 on rows 0..15 cols 0..9; tile 1 is all 0.0."""
    m = torch.zeros(ACT_DIM_T * TILE, TILE, dtype=torch.float32)
    m[:CHUNK_SIZE, :ORIGINAL_ACTION_DIM] = 1.0
    return m.to(torch.bfloat16).contiguous()


def patchify_video_latents_padded(video_latents: torch.Tensor) -> torch.Tensor:
    """``[1, 48, 5, 10, 20]`` -> ``[256, 192]`` fp32 (rows 0..249 valid patches, 250..255 zero pad)."""
    b, c, t, h, w = video_latents.shape
    assert b == 1 and c == VAE_Z_DIM and t == NUM_LATENT_FRAMES and h == LATENT_H and w == LATENT_W
    p = LATENT_PATCH_SIZE
    patches = video_latents.reshape(1, c, t, GRID_H, p, GRID_W, p)
    patches = patches.permute(0, 2, 3, 5, 4, 6, 1).reshape(NUM_VIDEO_TOKENS, PATCH_DIM).float()
    out = torch.zeros(VID_TILES * TILE, PATCH_DIM, dtype=torch.float32)
    out[:NUM_VIDEO_TOKENS] = patches
    return out.contiguous()


def unpatchify_video_latents_padded(vid_padded: torch.Tensor) -> torch.Tensor:
    """``[256, 192]`` -> ``[1, 48, 5, 10, 20]`` fp32."""
    p = LATENT_PATCH_SIZE
    patches = vid_padded[:NUM_VIDEO_TOKENS, :PATCH_DIM].float()
    v = patches.reshape(1, NUM_LATENT_FRAMES, GRID_H, GRID_W, p, p, VAE_Z_DIM)
    v = v.permute(0, 6, 1, 2, 4, 3, 5).reshape(1, VAE_Z_DIM, NUM_LATENT_FRAMES, LATENT_H, LATENT_W)
    return v.contiguous()


# ------------------------------------------------------------------ Exact UniPC & Euler Schedule Builder
def build_ode_schedule(
    num_steps: int,
    *,
    sampler: str = DEFAULT_SAMPLER,
    sampling_shift: float = DEFAULT_SAMPLING_SHIFT,
    dt: Optional[float] = None,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Compute exact per-step timesteps & on-device CTRL_SCHED buffer (`[1, 512]` uint32).

    Returns ``(timesteps [num_steps] float32, ctrl_u32 [1, CTRL_TOTAL_WORDS] int32)``.
    Layout of ``ctrl_u32``:
      ``[0] = num_steps``
      ``[1..3] = reserved (0)``
      For step ``s in 0..num_steps-1`` at offset ``4 + 10 * s``:
        +0: ``f32_bits(sigma_s)``
        +1: ``use_corr`` (0 or 1)
        +2: ``f32_bits(c_xl)``
        +3: ``f32_bits(c_m0)``
        +4: ``f32_bits(c_m1)``
        +5: ``f32_bits(c_mt)``
        +6: ``f32_bits(p_x)``
        +7: ``f32_bits(p_m0)``
        +8: ``f32_bits(p_m1)``
        +9: reserved (0)
    """
    n = int(num_steps)
    if not 1 <= n <= MAX_NUM_STEPS:
        raise ValueError(f"num_steps={n} outside 1..{MAX_NUM_STEPS}")

    sampler = sampler.strip().lower()
    ctrl = torch.zeros(1, CTRL_TOTAL_WORDS, dtype=torch.int32)
    ctrl[0, 0] = n

    if sampler == "euler":
        # Linear flow-matching Euler schedule: sigma_s = 1 - s / n (or shifted if dt is None)
        if dt is not None:
            step_dt = float(dt)
            sigmas = np.array([max(0.0, 1.0 + s * step_dt) for s in range(n + 1)], dtype=np.float64)
            sigmas[-1] = 0.0
        else:
            sigma_max = float(np.float32(1.0 - 1.0 / num_train_timesteps))
            raw = np.linspace(sigma_max, 0.0, n + 1)[:-1]
            sh = float(sampling_shift)
            sig = sh * raw / (1.0 + (sh - 1.0) * raw)
            sigmas = np.concatenate([sig, np.array([0.0], dtype=np.float64)])
        timesteps = (sigmas[:-1] * num_train_timesteps).astype(np.float32)
        for s in range(n):
            ds = float(sigmas[s] - sigmas[s + 1])  # positive step size: x_next = x - ds * v
            base = CTRL_HEADER_WORDS + CTRL_WORDS_PER_STEP * s
            vals = [f32_bits(ds), 0, 0, 0, 0, 0, 0, f32_bits(1.0), 0, 0]
            for j, v in enumerate(vals):
                ctrl[0, base + j] = np.int32(np.uint32(v))
        return timesteps, ctrl

    if sampler != "unipc":
        raise ValueError(f"Unsupported sampler={sampler!r} (expected 'unipc' or 'euler')")

    # Exact UniPCMultistepScheduler (solver_order=2, bh2, flow_prediction, lower_order_final=True)
    sigma_max = float(np.float32(1.0 - 1.0 / num_train_timesteps))
    raw = np.linspace(sigma_max, 0.0, n + 1)[:-1]
    sh = float(sampling_shift)
    sig_in = sh * raw / (1.0 + (sh - 1.0) * raw)
    # Match diffusers UniPCMultistepScheduler.set_timesteps float32 rounding of sigmas & timesteps
    timesteps = np.floor(sig_in * num_train_timesteps).astype(np.float32)
    sig = np.concatenate([sig_in.astype(np.float32).astype(np.float64), np.array([0.0], dtype=np.float64)])

    solver_order = 2
    this_order = 0
    lower_order_nums = 0
    for s in range(n):
        sigma_s = float(sig[s])
        use_corr = 1 if s > 0 else 0
        c_xl = c_m0 = c_m1 = c_mt = 0.0
        if use_corr:
            sig_t = sig[s]
            sig_s0 = sig[s - 1]
            alpha_t, alpha_s0 = 1.0 - sig_t, 1.0 - sig_s0
            lam_t = math.log(alpha_t) - math.log(sig_t)
            lam_s0 = math.log(alpha_s0) - math.log(sig_s0)
            h = lam_t - lam_s0
            hh = -h
            h_phi_1 = math.expm1(hh)
            B_h = h_phi_1
            order_c = this_order
            rks = []
            for i in range(1, order_c):
                si = s - (i + 1)
                a_si, s_si = 1.0 - sig[si], sig[si]
                lam_si = math.log(a_si) - math.log(s_si)
                rks.append((lam_si - lam_s0) / h)
            rks.append(1.0)
            rks_arr = np.array(rks, dtype=np.float64)
            R = []
            b_vec = []
            h_phi_k = h_phi_1 / hh - 1.0
            fact = 1.0
            for i in range(1, order_c + 1):
                R.append(rks_arr ** (i - 1))
                b_vec.append(h_phi_k * fact / B_h)
                fact *= float(i + 1)
                h_phi_k = h_phi_k / hh - 1.0 / fact
            if order_c == 1:
                rhos_c = np.array([0.5], dtype=np.float64)
            else:
                rhos_c = np.linalg.solve(np.stack(R), np.array(b_vec, dtype=np.float64))
            c_xl = sig_t / sig_s0
            c_m0 = -alpha_t * h_phi_1 + alpha_t * B_h * float(rhos_c[-1])
            c_mt = -alpha_t * B_h * float(rhos_c[-1])
            if order_c >= 2:
                coef1 = -alpha_t * B_h * float(rhos_c[0]) / float(rks_arr[0])
                c_m1 = coef1
                c_m0 -= coef1

        cur_order = min(solver_order, n - s)
        this_order = min(cur_order, lower_order_nums + 1)
        sig_next = sig[s + 1]
        sig_cur = sig[s]
        alpha_next = 1.0 - sig_next
        if sig_next == 0.0:
            p_x, p_m0, p_m1 = 0.0, 1.0, 0.0
        else:
            alpha_cur = 1.0 - sig_cur
            lam_t = math.log(alpha_next) - math.log(sig_next)
            lam_s0 = math.log(alpha_cur) - math.log(sig_cur)
            h = lam_t - lam_s0
            hh = -h
            h_phi_1 = math.expm1(hh)
            B_h = h_phi_1
            p_x = sig_next / sig_cur
            p_m0 = -alpha_next * h_phi_1
            p_m1 = 0.0
            if this_order == 2:
                si = s - 1
                a_si, s_si = 1.0 - sig[si], sig[si]
                lam_si = math.log(a_si) - math.log(s_si)
                rk = (lam_si - lam_s0) / h
                coef1 = -alpha_next * B_h * 0.5 / rk
                p_m1 = coef1
                p_m0 -= coef1

        if lower_order_nums < solver_order:
            lower_order_nums += 1

        base = CTRL_HEADER_WORDS + CTRL_WORDS_PER_STEP * s
        vals = [
            f32_bits(sigma_s),
            use_corr,
            f32_bits(c_xl),
            f32_bits(c_m0),
            f32_bits(c_m1),
            f32_bits(c_mt),
            f32_bits(p_x),
            f32_bits(p_m0),
            f32_bits(p_m1),
            0,
        ]
        for j, v in enumerate(vals):
            ctrl[0, base + j] = np.int32(np.uint32(v))
    return timesteps, ctrl


# ------------------------------------------------------------------ Postprocessing (Quantile Unnorm + 10D->7D LIBERO)
def unnormalize_actions_quantiles(
    actions_norm: torch.Tensor, action_q01: torch.Tensor, action_q99: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Exact LeRobot QUANTILES unnormalizer: ``(x + 1) * (q99 - q01) / 2 + q01``."""
    x = actions_norm.float()
    q01 = action_q01.float()
    q99 = action_q99.float()
    denom = q99 - q01
    denom = torch.where(denom == 0, torch.full_like(denom, eps), denom)
    return (x + 1.0) * denom / 2.0 + q01


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    first, second = rot6d[..., :3].double(), rot6d[..., 3:6].double()
    matrix = torch.stack([first, second, torch.linalg.cross(first, second)], dim=-1)
    u, _, vh = torch.linalg.svd(matrix)
    reflection = torch.linalg.det(u @ vh) < 0
    u = torch.where(reflection[..., None, None], u * u.new_tensor([1.0, 1.0, -1.0]), u)
    return (u @ vh).to(rot6d.dtype)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    m = matrix.double()
    skew = torch.stack(
        [m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], dim=-1
    )
    sin_angle = skew.norm(dim=-1) / 2.0
    cos_angle = (m.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0
    angle = torch.atan2(sin_angle, cos_angle)
    scale = torch.where(sin_angle > 1e-8, angle / sin_angle.clamp(min=1e-8), torch.ones_like(angle))
    return (skew * scale[..., None] / 2.0).to(matrix.dtype)


def convert_cosmos3_action_10d_to_libero_7d(action_10d: torch.Tensor) -> torch.Tensor:
    """Exact match to ``Cosmos3LiberoActionProcessorStep``: ``[dpos(3), rot6d(6), grip]`` -> ``[dpos(3), aa(3), grip]``."""
    aa = matrix_to_axis_angle(rot6d_to_matrix(action_10d[..., 3:9]))
    grip = (1.0 - 2.0 * action_10d[..., 9:10]).clamp(-1.0, 1.0)
    return torch.cat([action_10d[..., :3], aa, grip], dim=-1)
