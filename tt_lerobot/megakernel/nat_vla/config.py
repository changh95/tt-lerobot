"""NAT-VLA (``ahad-j/nat-vla-450m``) architecture constants, Compiled vs Runtime presets, and preprocessing.

Matches unmodified LeRobot v0.7.1 ``NATVLAPolicy`` (``ahad-j/nat-vla-450m`` + ``ahad-j/nat-tokenizer-h32-l4-c6400``):
  - Vision: 12L SigLIP2-768 (`hidden=768`, `12` heads, `head_dim=64`, `MLP=3072`, `LN eps=1e-6`,
    `gelu_pytorch_tanh`, `post_layernorm(768, eps=1e-6)`). For `256x256` / `224x224` camera inputs,
    `Lfm2VlImageProcessorFast` produces `16x16 = 256` valid patches/cam (`8` row tiles/cam),
    `2x2` pixel-unshuffle -> `64` tokens/cam (`2` row tiles/cam), followed by
    `LayerNorm(3072, eps=1e-5) -> Linear(3072, 2560) -> exact GELU(erf) -> Linear(2560, 1024)`.
  - Backbone: 16L LiquidAI `LFM2-350M` (`hidden=1024`, `intermediate=4608`, SwiGLU `w2(silu(w1(x))*w3(x))`,
    `RMSNorm eps=1e-5`, `RoPE theta=1,000,000.0`, `vocab=91401` tied `embed_tokens == lm_head`):
      * 10 `conv` layers (`ShortConv`, `L_cache=3`, no bias): `(0, 1, 3, 4, 6, 7, 9, 11, 13, 15)`
      * 6 `full_attention` layers (`H_Q=16`, `H_KV=8`, `GQA=2`, `HD=64`, QK-RMSNorm `eps=1e-5`):
        `(2, 5, 8, 10, 12, 14)`
  - Action Tokenizer: `ahad-j/nat-tokenizer-h32-l4-c6400` (`chunk_size=32`, `group_width=7`,
    `4` scales x `6400` FSQ codebook = `25,600` NAT action tokens at IDs `65801..91400`,
    `14` tokens per action group -> `14` autoregressive tokens for `action_dim <= 7`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
DEFAULT_VLM_REPO = "ahad-j/nat-vla-450m"
DEFAULT_VLM_REVISION = "a5c2e13d45832050e364265962f6ad536460e955"
DEFAULT_TOKENIZER_REPO = "ahad-j/nat-tokenizer-h32-l4-c6400"
DEFAULT_TOKENIZER_REVISION = "daee61dc36d74129d7bf3e823871d3e8b3c5fa85"

IMG_SIZE = 256
PATCH_SIZE = 16
GRID_SIDE = IMG_SIZE // PATCH_SIZE  # 16
PATCHES_PER_CAM = GRID_SIDE * GRID_SIDE  # 256 (8 row tiles)
DOWNSAMPLE_FACTOR = 2
TOKENS_PER_CAM = (GRID_SIDE // DOWNSAMPLE_FACTOR) ** 2  # 64 (2 row tiles)

# Stage 1: SigLIP2-768 (12L) + 2x2 Pixel-Unshuffle + 2-layer MLP Projector
S_M = PATCHES_PER_CAM // TILE  # 8 row tiles per camera
S_HIDDEN = 768
S_D = S_HIDDEN // TILE  # 24
S_HEADS = 12
S_HD_DIM = 64
S_HD = S_HD_DIM // TILE  # 2
S_Q_SCALE = 1.0 / math.sqrt(float(S_HD_DIM))  # 0.125
S_NQKV = 3 * S_D  # 72 (36 pairs)
S_I = 3072 // TILE  # 96 (48 pairs)
S_L = 12
S_LN_EPS = 1e-6

S_SHUF_M = TOKENS_PER_CAM // TILE  # 2 row tiles per camera
S_SHUF_DIM = S_HIDDEN * (DOWNSAMPLE_FACTOR**2)  # 3072
S_SHUF_K = S_SHUF_DIM // TILE  # 96
S_PROJ_LN_EPS = 1e-5
S_PROJ_HIDDEN = 2560
S_PROJ_H = S_PROJ_HIDDEN // TILE  # 80 (40 pairs)

# Stage 2 & Stage 3: LiquidAI LFM2-350M Hybrid Backbone (16L)
P_HIDDEN = 1024
P_D = P_HIDDEN // TILE  # 32
P_INTERMEDIATE = 4608
P_I = P_INTERMEDIATE // TILE  # 144
P_L = 16
P_RMS_EPS = 1e-5

P_LAYER_TYPES = (
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
)
P_CONV_LAYERS = tuple(i for i, t in enumerate(P_LAYER_TYPES) if t == "conv")
P_FULL_LAYERS = tuple(i for i, t in enumerate(P_LAYER_TYPES) if t == "full_attention")
P_N_CONV = len(P_CONV_LAYERS)  # 10
P_N_FULL = len(P_FULL_LAYERS)  # 6
P_CONV_MAP = {l: idx for idx, l in enumerate(P_CONV_LAYERS)}
P_FULL_MAP = {l: idx for idx, l in enumerate(P_FULL_LAYERS)}
P_IS_FULL_MASK = sum((1 << l) for l in P_FULL_LAYERS)  # 0x5524

P_CONV_K = 3
P_CONV_IN_DIM = 3 * P_HIDDEN  # 3072
P_CONV_IN = P_CONV_IN_DIM // TILE  # 96 (48 pairs)

P_HQ = 16
P_HKV = 8
P_GQA = P_HQ // P_HKV  # 2
P_HD_DIM = 64
P_HD = P_HD_DIM // TILE  # 2
P_Q_SCALE = 1.0 / math.sqrt(float(P_HD_DIM))  # 0.125
P_NQ = P_HQ * P_HD  # 32
P_NKV = P_HKV * P_HD  # 16
P_FQKV = P_NQ + 2 * P_NKV  # 64 (32 pairs)
P_ROPE_THETA = 1_000_000.0

# Vocabulary & NAT Action Tokenizer
TEXT_VOCAB_SIZE = 65536
STATE_BINS = 256
IMAGE_TOKEN_ID = 396
PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 7
FIRST_ACTION_TOKEN = 65801
NAT_CODEBOOK_SIZE = 6400
NAT_NUM_SCALES = 4
NAT_VOCAB_SIZE = NAT_NUM_SCALES * NAT_CODEBOOK_SIZE  # 25600
TOTAL_VOCAB_SIZE = FIRST_ACTION_TOKEN + NAT_VOCAB_SIZE  # 91401
LM_TILES = NAT_VOCAB_SIZE // TILE  # 800 (exact 8 banks * 100 tiles/bank!)

CHUNK_SIZE = 32
GROUP_WIDTH = 7
TOKENS_PER_CHUNK = 14
MAX_DECODE_STEPS = 32  # fits in 1 single 32-row decode KV tile per head!

# Prompt buckets = non-image token budget: P = num_cameras * 64 + prompt_bucket
#   num_cameras=2 -> P in {192 (PT=6), 256 (PT=8), 384 (PT=12)}
SUPPORTED_PROMPT_BUCKETS = (64, 128, 256)

# Token source flag bits for Stage 2 on-device multimodal embedding gather:
TOK_FLAG_VISION = 0x8000_0000
TOK_FLAG_PAD = 0x2000_0000


@dataclass(frozen=True)
class NATVLACompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    decode_bf16_weights: bool = False  # False = bfp8 LFM2 decode (~0.85 ms/tok); True = bf16 (~1.45 ms/tok)

    @property
    def prefix_len(self) -> int:
        """Total prefix tokens P = num_cameras * 64 + prompt_bucket."""
        return self.num_cameras * TOKENS_PER_CAM + self.prompt_bucket

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 128,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 4,
    att_fidelity: int = 4,
    decode_bf16_weights: bool = False,
) -> NATVLACompiledPreset:
    if num_cameras not in (1, 2, 3):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1..3)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return NATVLACompiledPreset(
        name=f"c{num_cameras}_l{prompt_bucket}",
        grid_x=grid_x,
        grid_y=grid_y,
        num_cameras=num_cameras,
        prompt_bucket=prompt_bucket,
        action_row_bucket=CHUNK_SIZE,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        decode_bf16_weights=decode_bf16_weights,
    )


@dataclass
class NATVLARuntimeRequest(RuntimeRequest):
    """Dynamic per-call values passed via fixed-address device buffers (ZERO trace invalidation!)."""

    max_new_tokens: int = TOKENS_PER_CHUNK
    prompt_bucket: int = 128
    action_dim: int = 7


# ------------------------------------------------------------------ exact RoPE & mask helpers
def build_lfm2_rope_cos_sin_signed(
    positions: torch.Tensor,
    *,
    head_dim: int = P_HD_DIM,
    theta: float = P_ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin_signed)`` of shape ``[L, head_dim]`` fp32 for split-half RoPE:
      q'[:d/2] = q[:d/2]*cos[:d/2] + q[d/2:]*sin_signed[:d/2]   (sin_signed[:d/2] = -sin)
      q'[d/2:] = q[d/2:]*cos[d/2:] + q[:d/2]*sin_signed[d/2:]   (sin_signed[d/2:] = +sin)
    Matches ``Lfm2RotaryEmbedding`` & ``apply_rotary_pos_emb`` bit-for-bit.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    c = freqs.cos()
    s = freqs.sin()
    cos_full = torch.cat([c, c], dim=-1).contiguous()
    sin_signed = torch.cat([-s, s], dim=-1).contiguous()
    return cos_full, sin_signed


def build_decode_rope_table(max_pos: int = 512) -> torch.Tensor:
    """ROW_MAJOR ``[max_pos, 128]`` bf16 table: ``[cos(64) | sin_signed(64)]`` per position."""
    pos = torch.arange(max_pos, dtype=torch.int64)
    c, s = build_lfm2_rope_cos_sin_signed(pos)
    return torch.cat([c, s], dim=-1).to(torch.bfloat16).contiguous()


def build_decode_causal_row_masks() -> torch.Tensor:
    """``[MAX_DECODE_STEPS, 32, 32]`` bf16 tiles: tile ``s`` has row 0 col ``j`` = 0.0 for ``j <= s``, -1e4 else."""
    out = torch.full((MAX_DECODE_STEPS, TILE, TILE), -1e4, dtype=torch.bfloat16)
    for s in range(MAX_DECODE_STEPS):
        out[s, :, : s + 1] = 0.0
    return out.reshape(MAX_DECODE_STEPS * TILE, TILE).contiguous()


def build_prefix_tensors(
    *,
    input_ids: Sequence[int],
    prefix_len: int,
    max_new_tokens: int = TOKENS_PER_CHUNK,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> Dict[str, Any]:
    """Build all fixed-shape Stage 2 (Prefix) & Stage 3 (Decode) prompt tensors for one bucket ``P``."""
    valid_len = len(input_ids)
    if valid_len > prefix_len:
        raise ValueError(f"Sequence length {valid_len} exceeds compiled prefix_len={prefix_len}")
    if valid_len < 1:
        raise ValueError("Empty input_ids")

    # Token source array [P] uint32 for Stage 2 on-device embedding gather:
    tok_src = torch.full((prefix_len,), TOK_FLAG_PAD, dtype=torch.int32)
    vis_idx = 0
    for i, tid in enumerate(input_ids):
        t_int = int(tid)
        if t_int == image_token_id:
            tok_src[i] = int(np.int32(np.uint32(TOK_FLAG_VISION | vis_idx)))
            vis_idx += 1
        else:
            tok_src[i] = t_int

    # RoPE at positions 0..P-1 (valid positions 0..valid_len-1 match Lfm2Model exactly!)
    pos = torch.arange(prefix_len, dtype=torch.int64)
    cos_p, sin_p = build_lfm2_rope_cos_sin_signed(pos)

    # Causal 2D attention mask [P, P] for Prefix FullAttention
    valid = torch.zeros(prefix_len, dtype=torch.bool)
    valid[:valid_len] = True
    causal = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
    allow_2d = causal & valid[None, :] & valid[:, None]
    row_any = allow_2d.any(dim=-1)
    allow_2d[~row_any, 0] = True
    attn_mask_2d = torch.where(allow_2d, 0.0, -1e4).to(torch.bfloat16)

    # 1D valid mask [P, 32] (row-broadcasted 1.0 valid / 0.0 pad) for ShortConv padding mask
    conv_valid_mask = valid.float()[:, None].expand(prefix_len, TILE).to(torch.bfloat16).contiguous()

    # Decode prefix key mask [32, P] (row-broadcast: 0.0 for j < valid_len, -1e4 for j >= valid_len)
    dec_vmask = torch.where(valid, 0.0, -1e4).to(torch.bfloat16)[None, :].expand(TILE, prefix_len).contiguous()

    # Control buffer [1, 16] uint32 (64 B):
    #   [0]=valid_len, [1]=pt, [2]=max_new_tokens, [3]=first_action_token, [4]=nat_vocab_size, ...
    ctrl = torch.zeros(1, 16, dtype=torch.int32)
    ctrl[0, 0] = int(valid_len)
    ctrl[0, 1] = int(prefix_len // TILE)
    ctrl[0, 2] = int(max_new_tokens)
    ctrl[0, 3] = int(FIRST_ACTION_TOKEN)
    ctrl[0, 4] = int(NAT_VOCAB_SIZE)

    return {
        "tok_src": tok_src.reshape(1, prefix_len),
        "attn_mask_2d": attn_mask_2d,
        "conv_valid_mask": conv_valid_mask,
        "cos_p": cos_p.to(torch.bfloat16),
        "sin_p": sin_p.to(torch.bfloat16),
        "dec_vmask": dec_vmask,
        "ctrl": ctrl,
        "valid_len": valid_len,
        "n_vis_tokens": vis_idx,
    }


def _to_u8_chw(img: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert HWC or CHW uint8 or float [0,1]/[0,255] image to contiguous CHW uint8 tensor."""
    if isinstance(img, np.ndarray):
        arr = np.array(img, copy=True) if not img.flags.writeable else np.ascontiguousarray(img)
        t = torch.from_numpy(arr)
    else:
        t = img.detach().cpu()
    if t.ndim == 4 and t.shape[0] == 1:
        t = t[0]
    if t.ndim != 3:
        raise ValueError(f"Expected 3D image tensor, got shape {tuple(t.shape)}")
    if t.shape[-1] == 3 and t.shape[0] != 3:
        t = t.permute(2, 0, 1).contiguous()
    if t.dtype == torch.uint8:
        return t.contiguous()
    tf = t.float()
    if tf.numel() > 0 and float(tf.max()) <= 1.5:
        tf = tf * 255.0
    return tf.round().clamp(0, 255).to(torch.uint8).contiguous()


class NATVLAPreprocessor:
    """Exact standalone LeRobot NAT-VLA preprocessor + NAT detokenizer (zero GPU/TT required)."""

    def __init__(
        self,
        *,
        vlm_dir: str | Path,
        tokenizer_dir: str | Path,
        setup: str = "",
        control_mode: str = "",
        state_bins: int = STATE_BINS,
        action_dim: int = 7,
        state_q01: Optional[torch.Tensor] = None,
        state_q99: Optional[torch.Tensor] = None,
        action_min: Optional[torch.Tensor] = None,
        action_max: Optional[torch.Tensor] = None,
    ) -> None:
        from safetensors.torch import load_file
        from transformers import AutoProcessor

        from ._nat_tokenizer import NATTokenizer, Vocabulary, state_bin_indices

        self._state_bin_indices = state_bin_indices
        self.vlm_dir = Path(vlm_dir)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.setup = str(setup)
        self.control_mode = str(control_mode)
        self.state_bins = int(state_bins)
        self.action_dim = int(action_dim)

        self.processor = AutoProcessor.from_pretrained(str(self.vlm_dir))
        self.tokenizer = self.processor.tokenizer
        self.vocabulary = Vocabulary(TEXT_VOCAB_SIZE, self.state_bins, NAT_VOCAB_SIZE)

        tok_cfg = json.loads((self.tokenizer_dir / "config.json").read_text())
        self.action_tokenizer = NATTokenizer(tok_cfg).float().eval().requires_grad_(False)
        self.action_tokenizer.load_state_dict(
            {k: v.clone() for k, v in load_file(str(self.tokenizer_dir / "model.safetensors")).items()}
        )
        self.tokens_per_chunk = int(self.action_tokenizer.token_count(CHUNK_SIZE, self.action_dim)[0])

        self.state_q01 = state_q01.float().clone() if state_q01 is not None else None
        self.state_q99 = state_q99.float().clone() if state_q99 is not None else None
        self.action_min = action_min.float().clone() if action_min is not None else None
        self.action_max = action_max.float().clone() if action_max is not None else None

        # Cache fixed text prefix/suffix token encodings per (num_cameras, instruction, setup, control_mode)
        self._img_prompt_cache: Dict[int, List[str]] = {}

    def normalize_state(self, state: Optional[np.ndarray | torch.Tensor]) -> Optional[torch.Tensor]:
        if state is None:
            return None
        s = torch.as_tensor(state, dtype=torch.float32).reshape(-1).clone()
        if self.state_q01 is not None and self.state_q99 is not None:
            n = min(s.numel(), self.state_q01.numel())
            denom = (self.state_q99[:n] - self.state_q01[:n]).clamp_min(1e-8)
            s[:n] = 2.0 * (s[:n] - self.state_q01[:n]) / denom - 1.0
        return s

    def preprocess_images_and_prompt(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
        *,
        setup: Optional[str] = None,
        control_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        """Run exact ``Lfm2VlImageProcessorFast`` + ``NATVLATokenizerProcessorStep.prompt_tokens``.

        Returns:
          - ``patches_bf16``: ``[num_cameras * 256, 768]`` bf16 valid patches (exact match to
            ``pixel_values[:, :256, :]`` for `256x256`/`224x224` cameras!)
          - ``input_ids``: ``List[int]`` exact prompt token IDs ending in ``<action_output><action_start>``
        """
        frames = [_to_u8_chw(im) for im in images]
        proc_imgs = self.processor.image_processor(frames, return_row_col_info=True, return_tensors="pt")
        shapes = proc_imgs["spatial_shapes"].tolist()
        for idx, (sh, sw) in enumerate(shapes):
            if (int(sh), int(sw)) != (GRID_SIDE, GRID_SIDE):
                # Resize input cleanly to 256x256 if caller supplied non-square / oversized camera frames
                import torch.nn.functional as F

                frames = [
                    F.interpolate(fr.unsqueeze(0).float(), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                    .squeeze(0)
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    for fr in frames
                ]
                proc_imgs = self.processor.image_processor(frames, return_row_col_info=True, return_tensors="pt")
                break

        # Slice exact valid 256 patches per camera: [num_cameras, 256, 768] -> [num_cameras * 256, 768]
        patches = proc_imgs["pixel_values"][:, :PATCHES_PER_CAM, :].reshape(-1, S_HIDDEN).to(torch.bfloat16).contiguous()

        image_prompts = [self._replace_image_token(proc_imgs, i) for i in range(len(frames))]
        st_norm = self.normalize_state(state)
        ids = self.build_prompt_ids(
            instruction,
            image_prompts,
            st_norm,
            setup=self.setup if setup is None else setup,
            control_mode=self.control_mode if control_mode is None else control_mode,
        )
        return patches, ids

    def _replace_image_token(self, proc_imgs: Any, idx: int) -> str:
        """Build expanded image placeholder string compatible with both transformers 5.12 and 5.22+."""
        rows = int(proc_imgs["image_rows"][idx])
        cols = int(proc_imgs["image_cols"][idx])
        size_raw = proc_imgs["image_sizes"][idx]
        image_size = [int(size_raw[0]), int(size_raw[1])]
        use_thumbnail = self.processor.image_processor.use_thumbnail
        tokens_per_tile, tokens_for_image = self.processor._get_image_num_tokens(image_size)
        return self.processor._build_image_tokens(
            rows, cols, tokens_per_tile, tokens_for_image, use_thumbnail, True
        )

    def build_prompt_ids(
        self,
        task: str,
        image_prompts: List[str],
        state: Optional[torch.Tensor],
        *,
        setup: str = "",
        control_mode: str = "",
    ) -> List[int]:
        """Bit-exact match to ``NATVLATokenizerProcessorStep.prompt_tokens``."""
        vocabulary, tokenizer = self.vocabulary, self.tokenizer
        images_str = "".join(f"Image {number}{prompt}" for number, prompt in enumerate(image_prompts, 1))
        prompt_parts: List[str | int] = [
            f"{tokenizer.bos_token}{images_str}<|im_start|>user\nThe task is to {task}. The setup is "
        ]
        if setup:
            prompt_parts += [vocabulary.setup_start, setup, vocabulary.setup_end]
        if state is not None:
            state_tokens = (self._state_bin_indices(state, self.state_bins) + vocabulary.first_state_bin).tolist()
            prompt_parts += [
                ". The current state of the robot is ",
                vocabulary.state_start,
                *state_tokens,
                vocabulary.state_end,
            ]
        prompt_parts.append(". The expected control mode is ")
        if control_mode:
            prompt_parts += [vocabulary.control_start, control_mode, vocabulary.control_end]
        prompt_parts += [
            ". Given these, what action should the robot take to complete the task?"
            f"{tokenizer.eos_token}\n<|im_start|>assistant\n",
            vocabulary.action_output,
            vocabulary.action_start,
        ]
        encoded_parts = (
            [part] if isinstance(part, int) else tokenizer.encode(part, add_special_tokens=False)
            for part in prompt_parts
        )
        return [token for part in encoded_parts for token in part]

    @torch.no_grad()
    def decode_nat_tokens(self, nat_tokens: Sequence[int] | torch.Tensor, action_dim: Optional[int] = None) -> np.ndarray:
        """Decode ``[14]`` NAT token IDs (in ``0..25599``) -> ``[32, action_dim]`` float32 actions."""
        ad = self.action_dim if action_dim is None else int(action_dim)
        t = torch.as_tensor(nat_tokens, dtype=torch.long).reshape(1, -1)
        actions = self.action_tokenizer.decode(t, ad)[0].float().cpu()  # [32, ad] in [-1, 1]
        if self.action_min is not None and self.action_max is not None:
            n = min(ad, self.action_min.numel())
            actions = actions.clone()
            actions[:, :n] = (actions[:, :n] + 1.0) * 0.5 * (self.action_max[:n] - self.action_min[:n]) + self.action_min[:n]
        return actions.numpy()
