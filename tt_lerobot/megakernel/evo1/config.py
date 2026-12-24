"""EVO-1 architecture constants, Compiled vs Runtime presets, and exact LeRobot preprocessing.

Matches ``zuoxingdong/evo1_libero`` (InternVL3-1B truncated to 14 Qwen2 layers + 8-layer Flow-Matching DiT):
  - Stage 1 (``EVO_VISION``): 24L InternViT-300M (448x448 -> 1024 patches + CLS, hidden=1024, 16 heads,
    head_dim=64, MLP=4096, LayerScale lambda_1/lambda_2 folded) + 2x2 pixel-shuffle (256 tokens x 4096) +
    MLP projector (LayerNorm(4096) -> 896 -> GELU -> 896).
  - Stage 2 (``EVO_PREFIX``): 14L Qwen2.5-0.5B (hidden=896, H_Q=14, H_KV=2, GQA=7:1, head_dim=64,
    MLP=4864, QKV bias, RoPE theta=1e6, SwiGLU, RMSNorm eps=1e-6) + final ``language_model.norm``.
    Absent-view placeholder compaction omits masked-out absent camera tokens while preserving exact
    original ``position_ids`` (0.00e+00 bit-exact vs full 3-view VLM).
  - Stage 3 (``EVO_EXPERT``): State MLP (24 -> 1024 -> 896) + one-time 8L cross-attn K/V precompute +
    N Euler steps (runtime ``1..32``, ``FlowConvention.NOISE_AT_ZERO``, ``dt = +1/N``) of
    ActionEncoder (24 -> 896 -> +pos -> 896 -> 896) + 8L DiT cross-attn blocks (hidden=896, 8 heads,
    head_dim=112 padded to 128, FF=3584, LayerNorm+time_emb) + norm_out + seq_pool_proj (44800 -> 896) +
    mlp_head (896 -> 1024 -> 1200).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as tvf
from torchvision.transforms.functional import InterpolationMode

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
IMG_SIZE = 448
PATCH_SIZE = 14
PATCHES_PER_SIDE = IMG_SIZE // PATCH_SIZE  # 32
PATCHES_PER_CAM = PATCHES_PER_SIDE * PATCHES_PER_SIDE  # 1024
CLS_PLUS_PATCHES = PATCHES_PER_CAM + 1  # 1025
TOKENS_PER_CAM = 256  # 16 x 16 after 2x2 pixel-shuffle
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"

# Stage 1: InternViT-300M (24L) + 2x2 Pixel-Shuffle + InternVLMultiModalProjector
V_PATCH_K_RAW = 3 * PATCH_SIZE * PATCH_SIZE  # 588
V_PATCH_K_PAD = 640  # 20 tiles (5 * 4)
V_PATCH_KT = V_PATCH_K_PAD // TILE  # 20
V_M = 33  # valid row tiles (rows 0..1023 patches, row 1024 CLS, rows 1025..1055 masked)
V_MT = 36  # 9 bands * 4 rows/band (y = 0..8, WF_Y = 9)
V_NB = 9
V_RPB = 4
V_HIDDEN = 1024
V_D = V_HIDDEN // TILE  # 32
V_HEADS = 16
V_HD = 64 // TILE  # 2
V_NQKV = 3 * V_D  # 96
V_I = 4096 // TILE  # 128
V_L = 24
V_LN_EPS = 1e-6
V_SHUF_M = TOKENS_PER_CAM // TILE  # 8 row tiles
V_SHUF_K = 4 * V_D  # 128 col tiles (4096)
V_PROJ_LN_EPS = 1e-5

# Stage 2: Qwen2.5-0.5B (14L)
P_HIDDEN = 896
P_D = P_HIDDEN // TILE  # 28
P_HQ = 14
P_HKV = 2
P_GQA = P_HQ // P_HKV  # 7
P_HD = 64 // TILE  # 2
P_NQ = P_HQ * P_HD  # 28
P_NKV = P_HKV * P_HD  # 4
P_NQKV = P_NQ + 2 * P_NKV  # 36 (18 pairs)
P_I = 4864 // TILE  # 152
P_L = 14
P_RMS_EPS = 1e-6
ROPE_THETA = 1_000_000.0
VOCAB_SIZE = 151674

# Stage 3: FlowmatchingActionHead (8L DiT cross-attention)
E_HIDDEN = 896
E_D = E_HIDDEN // TILE  # 28
E_HEADS = 8
E_HD_RAW = E_HIDDEN // E_HEADS  # 112
E_HD_PAD = 128
E_HD = E_HD_PAD // TILE  # 4
E_NATT = E_HEADS * E_HD  # 32 (1024 padded)
E_FF = (4 * E_HIDDEN) // TILE  # 112 (3584)
E_MLP_H = 1024 // TILE  # 32
E_L = 8
E_LN_EPS = 1e-5
E_Q_SCALE = 1.0 / math.sqrt(float(E_HD_RAW))

CHUNK_SIZE = 50
MAX_STATE_DIM = 24
MAX_ACTION_DIM = 24
MAX_VIEWS = 3
MAX_NUM_STEPS = 32
DEFAULT_NUM_STEPS = 32

SUPPORTED_PROMPT_BUCKETS = (64, 128, 224)
SUPPORTED_ACTION_BUCKETS = (64,)
VISION_TOKEN_FLAG = 0x80000000


@dataclass(frozen=True)
class Evo1CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def img_tiles(self) -> int:
        return self.num_cameras * (TOKENS_PER_CAM // TILE)

    @property
    def lang_tiles(self) -> int:
        return self.prompt_bucket // TILE

    @property
    def prefix_len(self) -> int:
        """Total compacted prefix token capacity P = num_cameras * 256 + prompt_bucket."""
        return self.num_cameras * TOKENS_PER_CAM + self.prompt_bucket

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def pkt(self) -> int:
        """Cross-attention key tiles in Stage 3 = PT + 1 (last tile row 0 holds state_emb)."""
        return self.pt + 1

    @property
    def rt(self) -> int:
        return self.action_row_bucket // TILE


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 64,
    action_row_bucket: int = 64,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Evo1CompiledPreset:
    if num_cameras not in (1, 2, 3):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1..3)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return Evo1CompiledPreset(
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
class Evo1RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via fixed-address device buffers (no recompilation)."""

    num_steps: int = DEFAULT_NUM_STEPS
    dt: float = 1.0 / float(DEFAULT_NUM_STEPS)
    prompt_bucket: int = 64
    seed: Optional[int] = None
    chunk_size: int = CHUNK_SIZE


_IMAGENET_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def _to_chw_u8(img_rgb_u8_or_f32: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(img_rgb_u8_or_f32, np.ndarray):
        arr = img_rgb_u8_or_f32
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img_rgb_u8_or_f32
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
    if t.dtype == torch.uint8:
        return t.contiguous()
    tf = t.to(torch.float32)
    if float(tf.max()) <= 1.5:
        return (tf * 255.0).clamp(0, 255).to(torch.uint8).contiguous()
    return tf.clamp(0, 255).to(torch.uint8).contiguous()


def preprocess_images_to_im2col_bf16(
    images_rgb: Sequence[np.ndarray | torch.Tensor],
    out_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched bit-exact InternVL3 bicubic resize + ImageNet norm + 14x14 im2col -> ``[C*1056, 640]`` bf16."""
    n_cams = len(images_rgb)
    chws = [_to_chw_u8(im) for im in images_rgb]
    same_hw = all(c.shape == chws[0].shape for c in chws)
    if same_hw:
        batch = torch.stack(chws, dim=0)
        resized = tvf.resize(batch, [IMG_SIZE, IMG_SIZE], interpolation=InterpolationMode.BICUBIC, antialias=True)
    else:
        resized = torch.stack(
            [tvf.resize(c, [IMG_SIZE, IMG_SIZE], interpolation=InterpolationMode.BICUBIC, antialias=True) for c in chws],
            dim=0,
        )
    x = resized.to(torch.float32).mul_(1.0 / 255.0).sub_(_IMAGENET_MEAN_T).div_(_IMAGENET_STD_T)
    patches = (
        x.unfold(2, PATCH_SIZE, PATCH_SIZE)
        .unfold(3, PATCH_SIZE, PATCH_SIZE)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(n_cams, PATCHES_PER_CAM, V_PATCH_K_RAW)
        .to(torch.bfloat16)
    )
    if out_buf is None or out_buf.shape != (n_cams * V_M * TILE, V_PATCH_K_PAD):
        out_buf = torch.zeros(n_cams * V_M * TILE, V_PATCH_K_PAD, dtype=torch.bfloat16)
    out_view = out_buf.view(n_cams, V_M * TILE, V_PATCH_K_PAD)
    out_view[:, :PATCHES_PER_CAM, :V_PATCH_K_RAW] = patches
    return out_buf


# ------------------------------------------------------------------ exact preprocessing helpers
def preprocess_image_to_im2col(img_rgb_u8_or_f32: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Exact InternVL3 resize + ImageNet normalization + 14x14 im2col for one camera.

    Matches ``lerobot.policies.evo1.internvl3_embedder._batched_pixel_values`` pixel-for-pixel:
    quantize to uint8 -> torchvision bicubic+antialias resize to 448x448 -> [0,1] -> ImageNet norm.
    Output shape: ``[1056, 640]`` fp32 (rows 0..1023 = 32x32 patches zero-padded 588->640;
    row 1024 = 0 so ``pos_plus_b_patch[1024]`` injects ``cls_token + pos_emb[0]`` cleanly;
    rows 1025..1055 = 0).
    """
    if isinstance(img_rgb_u8_or_f32, np.ndarray):
        arr = img_rgb_u8_or_f32
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img_rgb_u8_or_f32
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)

    if t.dtype == torch.uint8:
        u8 = t.contiguous()
    else:
        tf = t.to(torch.float32)
        if float(tf.max()) <= 1.5:
            u8 = (tf * 255.0).clamp(0, 255).to(torch.uint8)
        else:
            u8 = tf.clamp(0, 255).to(torch.uint8)

    resized = tvf.resize(u8, [IMG_SIZE, IMG_SIZE], interpolation=InterpolationMode.BICUBIC, antialias=True)
    x = resized.to(torch.float32) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    x = (x - mean) / std  # [3, 448, 448]

    # Unfold to [32, 32, 3, 14, 14] -> [1024, 588]
    patches = (
        x.unfold(1, PATCH_SIZE, PATCH_SIZE)
        .unfold(2, PATCH_SIZE, PATCH_SIZE)
        .permute(1, 2, 0, 3, 4)
        .contiguous()
        .reshape(PATCHES_PER_CAM, V_PATCH_K_RAW)
    )
    out = torch.zeros(V_M * TILE, V_PATCH_K_PAD, dtype=torch.float32)
    out[:PATCHES_PER_CAM, :V_PATCH_K_RAW] = patches
    return out


def build_qwen2_rope_cos_sin_signed(positions: torch.Tensor, head_dim: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen2 split-half RoPE (``rope_theta = 1_000_000.0``) for positions ``[L]``.

    Returns ``(cos_full, sin_signed)`` of shape ``[L, 64]`` fp32 where:
      ``out[:32] = x[:32] * cos[:32] + x[32:] * sin_signed[:32]``  (``sin_signed[:32] = -sin``)
      ``out[32:] = x[32:] * cos[32:] + x[:32] * sin_signed[32:]``  (``sin_signed[32:] = +sin``)
    """
    d_half = head_dim // 2
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim)))
    freqs = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    c = torch.cos(freqs).to(torch.float32)
    s = torch.sin(freqs).to(torch.float32)
    return torch.cat([c, c], dim=-1), torch.cat([-s, s], dim=-1)


def compute_sinusoidal_time_table(dim: int = E_HIDDEN, max_len: int = 1000) -> torch.Tensor:
    """Exact match to ``SinusoidalPositionalEncoding(dim, max_len=1000).pe[0]``."""
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * -(math.log(10000.0) / float(dim)))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def build_step_time_embeddings(
    num_steps: int,
    time_pe: torch.Tensor,
) -> torch.Tensor:
    """Exact ``denoise_step`` time lookup: ``time_index = min(int((i / num_steps) * 999), 999)``."""
    out = torch.zeros(MAX_NUM_STEPS, E_HIDDEN, dtype=torch.float32)
    for i in range(int(num_steps)):
        idx = min(int((float(i) / float(num_steps)) * 999.0), 999)
        out[i] = time_pe[idx]
    return out


class Evo1Preprocessor:
    """Exact standalone LeRobot EVO-1 preprocessor/postprocessor (MIN_MAX stats + InternVL3 prompt compaction)."""

    def __init__(
        self,
        *,
        tokenizer_name: str = "OpenGVLab/InternVL3-1B-hf",
        state_min: Optional[torch.Tensor] = None,
        state_max: Optional[torch.Tensor] = None,
        action_min: Optional[torch.Tensor] = None,
        action_max: Optional[torch.Tensor] = None,
        max_views: int = MAX_VIEWS,
        num_cameras: int = 2,
        action_dim: int = 7,
        eps: float = 1e-8,
        local_files_only: bool = False,
    ) -> None:
        from transformers import AutoTokenizer

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=local_files_only)

        self.img_context_token_id = int(self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN))
        self.pad_token_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 151643)
        self.max_views = int(max_views)
        self.num_cameras = int(num_cameras)
        self.action_dim = int(action_dim)
        self.eps = float(eps)

        self.state_min = state_min.float().clone() if state_min is not None else None
        self.state_max = state_max.float().clone() if state_max is not None else None
        self.action_min = action_min.float().clone() if action_min is not None else None
        self.action_max = action_max.float().clone() if action_max is not None else None
        self._prompt_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._token_count_cache: Dict[str, int] = {}

    def build_prompt_tensors(self, instruction: str, prompt_bucket: int) -> Dict[str, Any]:
        """Tokenize multimodal prompt, compact out absent-view placeholders while preserving exact ``position_ids``.

        Returns fixed-shape tensors for compiled bucket ``P = num_cameras * 256 + prompt_bucket``:
          - ``src_idx``: ``[1, P]`` uint32 (``< 0x80000000`` -> vocab token id; ``0x80000000 | v`` -> vision token ``v``)
          - ``causal_mask``: ``[P, P]`` bf16 (causal + right-pad masked, padded queries attend key 0)
          - ``cos_p``, ``sin_p``: ``[P, 64]`` bf16 (exact original Qwen2 ``position_ids``!)
          - ``ctx_mask``: ``[32, (PT + 1) * 32]`` bf16 (row-broadcast cross-attn mask for Stage 3, col ``P`` = state token!)
          - ``n_valid``: number of valid compacted tokens
          - ``n_non_img``: number of non-image tokens (for bucket selection)
        """
        key = (instruction.strip(), int(prompt_bucket))
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return cached

        img_ctx = IMG_CONTEXT_TOKEN * TOKENS_PER_CAM
        segs = [f"Image-{i + 1}: {IMG_START_TOKEN}{img_ctx}{IMG_END_TOKEN}\n" for i in range(self.max_views)]
        full_prompt = "".join(segs) + instruction.strip()
        ids = self.tokenizer(full_prompt, truncation=True, max_length=1024)["input_ids"]

        # Walk original sequence, compacting out absent-view <IMG_CONTEXT> tokens while keeping exact position_id
        present_img_limit = self.num_cameras * TOKENS_PER_CAM
        src_list: List[int] = []
        pos_list: List[int] = []
        img_seen = 0
        non_img_cnt = 0
        for orig_pos, tok_id in enumerate(ids):
            if tok_id == self.img_context_token_id:
                if img_seen < present_img_limit:
                    src_list.append(VISION_TOKEN_FLAG | img_seen)
                    pos_list.append(orig_pos)
                img_seen += 1
            else:
                src_list.append(int(tok_id))
                pos_list.append(orig_pos)
                non_img_cnt += 1

        p = self.num_cameras * TOKENS_PER_CAM + int(prompt_bucket)
        n_valid = len(src_list)
        if n_valid > p:
            raise ValueError(
                f"Compacted prompt length {n_valid} (non_img={non_img_cnt}) exceeds bucket P={p} "
                f"(prompt_bucket={prompt_bucket})"
            )

        src_idx = torch.full((p,), self.pad_token_id, dtype=torch.int64)
        src_idx[:n_valid] = torch.tensor(src_list, dtype=torch.int64)
        pos_ids = torch.zeros(p, dtype=torch.int64)
        pos_ids[:n_valid] = torch.tensor(pos_list, dtype=torch.int64)

        valid = torch.zeros(p, dtype=torch.bool)
        valid[:n_valid] = True

        # Causal mask [P, P]: query i attends key j iff j <= i and valid[j] and valid[i]
        # (padded query rows attend key 0 to avoid NaN in softmax; ignored downstream)
        qi = torch.arange(p)[:, None]
        kj = torch.arange(p)[None, :]
        allow = (kj <= qi) & valid[None, :] & valid[:, None]
        allow[~valid, 0] = True
        causal_mask = torch.where(allow, 0.0, -1e4).to(torch.bfloat16)

        cos_p, sin_p = build_qwen2_rope_cos_sin_signed(pos_ids, head_dim=64)

        # Stage 3 cross-attention context key mask: [32, (PT + 1) * 32], cols 0..n_valid-1 valid + col P (state) valid!
        pkt_cols = p + TILE
        ctx_valid = torch.zeros(pkt_cols, dtype=torch.bool)
        ctx_valid[:n_valid] = True
        ctx_valid[p] = True  # state_emb placed at row 0 of tile PT!
        ctx_mask = torch.where(ctx_valid, 0.0, -1e4).to(torch.bfloat16)[None, :].expand(TILE, pkt_cols).contiguous()

        out = {
            "src_idx": src_idx.to(torch.uint32).reshape(1, p),
            "causal_mask": causal_mask,
            "cos_p": cos_p.to(torch.bfloat16),
            "sin_p": sin_p.to(torch.bfloat16),
            "ctx_mask": ctx_mask,
            "n_valid": n_valid,
            "n_non_img": non_img_cnt,
            "pos_ids": pos_ids,
        }
        self._prompt_cache[key] = out
        return out

    def count_non_img_tokens(self, instruction: str) -> int:
        """Fast cached token count for auto prompt bucket selection."""
        key = instruction.strip()
        cached = self._token_count_cache.get(key)
        if cached is not None:
            return cached
        img_ctx = IMG_CONTEXT_TOKEN * TOKENS_PER_CAM
        segs = [f"Image-{i + 1}: {IMG_START_TOKEN}{img_ctx}{IMG_END_TOKEN}\n" for i in range(self.max_views)]
        ids = self.tokenizer("".join(segs) + key, truncation=True, max_length=1024)["input_ids"]
        cnt = sum(1 for x in ids if x != self.img_context_token_id)
        self._token_count_cache[key] = cnt
        return cnt

    def normalize_state(self, state: np.ndarray | torch.Tensor | Sequence[float]) -> torch.Tensor:
        """Zero-pad state to 24D and apply exact LeRobot ``MIN_MAX`` normalization to [-1, 1]."""
        s = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
        pad = torch.zeros(MAX_STATE_DIM, dtype=torch.float32)
        n = min(MAX_STATE_DIM, s.numel())
        pad[:n] = s[:n]
        if self.state_min is not None and self.state_max is not None:
            denom = self.state_max - self.state_min
            denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
            pad = 2.0 * (pad - self.state_min) / denom - 1.0
        # Zero out dims beyond raw state_dim (already 0 when stats padded with [-1, 1], enforce cleanly)
        pad[n:] = 0.0
        return pad

    def state_to_tile(self, state_norm_24: torch.Tensor) -> torch.Tensor:
        """Pack normalized 24D state into ``[32, 32]`` bf16 tile (row 0 cols 0..23)."""
        t = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        t[0, :MAX_STATE_DIM] = state_norm_24[:MAX_STATE_DIM].to(torch.bfloat16)
        return t

    def unnormalize_actions(
        self,
        actions_norm: torch.Tensor,
        *,
        binarize_gripper: bool = False,
        gripper_index: int = 6,
        gripper_threshold: float = 0.0,
        gripper_below: float = -1.0,
        gripper_above: float = 1.0,
    ) -> np.ndarray:
        """Unnormalize ``[H, 24]`` or ``[1, H, 24]`` from [-1, 1] via ``MIN_MAX`` inverse and crop ``[:action_dim]``."""
        a = actions_norm.detach().to(torch.float32).cpu()
        if a.ndim == 3:
            a = a[0]
        a = a[:CHUNK_SIZE, :MAX_ACTION_DIM].clone()
        if self.action_min is not None and self.action_max is not None:
            denom = self.action_max - self.action_min
            denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
            a = (a + 1.0) * 0.5 * denom + self.action_min
        out = a[:, : self.action_dim]
        if binarize_gripper and 0 <= gripper_index < self.action_dim:
            out = out.clone()
            out[:, gripper_index] = torch.where(out[:, gripper_index] > gripper_threshold, gripper_above, gripper_below)
        return out.numpy().astype(np.float32, copy=False)
