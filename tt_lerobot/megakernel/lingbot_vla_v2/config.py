"""LingBot-VLA 2.0 architecture constants, Compiled vs Runtime presets, and exact LeRobot v0.7.1 preprocessing.

Matches ``lerobot/lingbot_vla_v2_robotwin`` (and ``lerobot/lingbot_vla_v2_base``) bit-for-bit:
  - Stage 1 (``LBV2_VISION``): 24L Qwen3-VL-4B Vision Tower (3 cameras x 256x256, patch=16,
    temporal_patch=2, spatial_merge=2 -> 256 patches/cam -> 64 merged tokens/cam = 192 vis tokens,
    hidden=1024, 16 heads, head_dim=64, MLP=4096, gelu_pytorch_tanh, 2D axial RoPE) + 3 DeepStack
    mergers (after blocks 5, 11, 17 -> out=2560) + Final PatchMerger (out=2560).
  - Stage 2 (``LBV2_PREFIX``): On-device multimodal embed (3 vision-boundary camera blocks = 198 tok +
    72 lang tok + 16 static align-query tok = 286 tok) + DeepStack injection after layers 0, 1, 2 +
    36L Qwen3-VL-4B causal LLM (hidden=2560, H_Q=32, H_KV=8, head_dim=128, QK-RMSNorm, mRoPE
    theta=5e6 section=[24,20,20], SwiGLU=9728, RMSNorm eps=1e-6) -> 36 bfp8 (K_cache, V_cache).
  - Stage 3 (``LBV2_EXPERT``): 36L Qwen2 Sparse-MoE AdaRMS Action Expert (51 suffix tokens = 1 state
    + 50 actions -> RT=2 row tiles = 64 padded rows, hidden=768, H_Q=32, H_KV=8, head_dim=128,
    QKV bias, 1D RoPE theta=5e6, FlashAttn over [prefix_kv | suffix_kv], 32 routed experts x top-4
    sigmoid router with e_score_correction_bias + norm_topk_prob + routed_scaling_factor=4.0,
    I_moe=512, shared expert I_sh=704->768, AdaRMS per step) x runtime N=1..16 Euler steps (dt=-1/N).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.v2.functional import resize as tv_resize

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
IMG_SIZE = 256
PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
SPATIAL_MERGE_SIZE = 2
GRID_SIDE = IMG_SIZE // PATCH_SIZE  # 16
PATCHES_PER_CAM = GRID_SIDE * GRID_SIDE  # 256 (8 row tiles)
TOKENS_PER_CAM = (GRID_SIDE // SPATIAL_MERGE_SIZE) ** 2  # 64 (2 row tiles)
DEFAULT_NUM_CAMERAS = 3
CAM_TOKEN_LEN_WITH_BOUNDARIES = TOKENS_PER_CAM + 2  # 66 (<|vision_start|> + 64 + <|vision_end|>)
VISION_POS_GRID_SIDE = 48  # sqrt(2304)

# Stage 1: 24L Qwen3-VL-4B Vision Tower
VIS_DEPTH = 24
VIS_HIDDEN = 1024
VIS_D = VIS_HIDDEN // TILE  # 32
VIS_INTER = 4096
VIS_F = VIS_INTER // TILE  # 128
VIS_HEADS = 16
VIS_HD_DIM = 64
VIS_HD = VIS_HD_DIM // TILE  # 2
VIS_PE_K = 3 * PATCH_SIZE * PATCH_SIZE  # 768 (temporal-folded)
VIS_PE_T = VIS_PE_K // TILE  # 24
VIS_ROPE_THETA = 10_000.0
VIS_LN_EPS = 1e-6
VIS_DEEPSTACK_INDEXES = (5, 11, 17)
VIS_OUT_HIDDEN = 2560
VIS_MN_T = VIS_OUT_HIDDEN // TILE  # 80

# Stage 2: 36L Qwen3-VL-4B LLM Prefix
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
V_MROPE_SECTION = (24, 20, 20)
VOCAB_SIZE = 151936

# Special Qwen3-VL token IDs
PAD_TOKEN_ID = 151643
IM_START_ID = 151644
EOS_TOKEN_ID = 151645
VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
IMAGE_TOKEN_ID = 151655

# Stage 2 on-device embed sentinel bits
IMG_SENTINEL_BIT = 0x8000_0000
ALIGN_SENTINEL_BIT = 0x4000_0000
NUM_ALIGN_TOKENS = 16  # 8 current (depth+video) + 8 future (depth+video)

# Stage 3: 36L Qwen2 Sparse-MoE AdaRMS Action Expert
E_HIDDEN = 768
E_D = E_HIDDEN // TILE  # 24
E_HQ = 32
E_HKV = 8
E_GQA = E_HQ // E_HKV  # 4
E_HD_RAW = 128
E_HD = E_HD_RAW // TILE  # 4
E_NQ = E_HQ * E_HD  # 128 (4096)
E_NKV = E_HKV * E_HD  # 32 (1024)
E_NQKV = E_NQ + 2 * E_NKV  # 192 (6144)
E_L = 36
E_RMS_EPS = 1e-6
E_Q_SCALE = 1.0 / math.sqrt(float(E_HD_RAW))

# Sparse MoE parameters
MOE_NUM_EXPERTS = 32
MOE_TOP_K = 4
MOE_INTER = 512
MOE_I = MOE_INTER // TILE  # 16
MOE_SHARED_INTER_RAW = 704
MOE_SHARED_INTER_PAD = 768  # 24 tiles (3 per lane across 8 lanes; cols 704..767 zeroed!)
MOE_SHARED_I = MOE_SHARED_INTER_PAD // TILE  # 24
MOE_ROUTED_SCALING = 4.0

# Action / state dimensions & flow matching schedule
CHUNK_SIZE = 50
SUFFIX_LEN = CHUNK_SIZE + 1  # 51 (1 state + 50 actions)
SUFFIX_RT = 2  # ceil(51 / 32) = 2 row tiles (64 rows)
MAX_STATE_DIM = 55
MAX_ACTION_DIM = 55
ACT_DIM_PAD = 64  # 2 tiles
ACT_DIM_T = ACT_DIM_PAD // TILE  # 2
DEFAULT_RAW_DIM = 14  # RoboTwin 2.0 dual-arm (6+1 + 6+1)
MAX_NUM_STEPS = 16
DEFAULT_NUM_STEPS = 10
DEFAULT_TOKENIZER_MAX_LENGTH = 72
DEFAULT_TASK = "Execute the robot action."
MASK_NEG = -1e4

# Compiled prompt buckets = total prefix token capacity P (even multiple of 32 for 2-row blocked FlashAttn):
#   320 (PT=10): fits 3 cams (198) + 72 lang + 16 align = 286 tok (default RoboTwin!)
#   384 (PT=12): fits 3 cams (198) + up to 170 lang + 16 align
#   512 (PT=16): fits 3 cams (198) + up to 298 lang + 16 align
SUPPORTED_PROMPT_BUCKETS = (320, 384, 512)
SUPPORTED_ACTION_BUCKETS = (64,)

DEFAULT_CANONICAL_JOINTS: Dict[str, int] = {
    "arm.position": 14,
    "end.position": 14,
    "effector.position": 2,
    "hand.position": 12,
    "waist.position": 4,
    "head.position": 2,
    "base.velocity": 3,
    "reserved.slots": 4,
}


@dataclass(frozen=True)
class LingBotVLAv2CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        return int(self.prompt_bucket)

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def rt(self) -> int:
        return self.action_row_bucket // TILE

    @property
    def rpb_vlm(self) -> int:
        # PT in {10, 12, 16} -> NB in {5, 6, 8}, rpb=2 always exact!
        return 2

    @property
    def nb_vlm(self) -> int:
        return self.pt // self.rpb_vlm

    @property
    def mt_vlm(self) -> int:
        return self.pt


def make_preset(
    *,
    num_cameras: int = DEFAULT_NUM_CAMERAS,
    prompt_bucket: int = 320,
    action_row_bucket: int = 64,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> LingBotVLAv2CompiledPreset:
    if num_cameras not in (1, 2, 3):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1..3)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return LingBotVLAv2CompiledPreset(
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
class LingBotVLAv2RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via fixed-address DRAM buffers (zero trace recapture)."""

    num_steps: int = DEFAULT_NUM_STEPS
    dt: float = -1.0 / float(DEFAULT_NUM_STEPS)
    prompt_bucket: int = 320
    seed: Optional[int] = None
    chunk_size: int = CHUNK_SIZE


# ------------------------------------------------------------------ exact vision, mRoPE, & flow helpers
def fold_temporal_patch_weight(w: torch.Tensor) -> torch.Tensor:
    """``[1024, 3, 2, 16, 16]`` -> ``[1024, 768]`` summed over temporal axis (exact for duplicated single frame)."""
    return w.float().sum(dim=2).reshape(w.shape[0], -1)


def _axis_taps(index: torch.Tensor, size: int, side: int) -> Tuple[torch.Tensor, torch.Tensor]:
    index = index.to(torch.float32)
    src = index * (side - 1) / max(size - 1, 1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    dist = (src[:, None] - floor[:, None] - offsets).abs()
    return taps, (1.0 - dist).clamp(min=0.0)


def vision_pos_embeds(
    pos_table: torch.Tensor,
    grid_thw: torch.Tensor,
    side: int = VISION_POS_GRID_SIDE,
    merge: int = SPATIAL_MERGE_SIZE,
) -> torch.Tensor:
    """Exact match to ``Qwen3VLVisionModel.fast_pos_embed_interpolate``."""
    idx_all, w_all = [], []
    for t, h, w in grid_thw.tolist():
        n = h * w
        within = torch.arange(n)
        blocks_w = w // merge
        in_col = within % merge
        in_row = (within // merge) % merge
        block_col = (within // (merge * merge)) % blocks_w
        block_row = within // (merge * merge * blocks_w)
        row = block_row * merge + in_row
        col = block_col * merge + in_col
        ht, hw_ = _axis_taps(row, h, side)
        wt, ww = _axis_taps(col, w, side)
        idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
        wts = (hw_[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        idx_all.append(idx.repeat(t, 1))
        w_all.append(wts.repeat(t, 1))
    idx_c, w_c = torch.cat(idx_all), torch.cat(w_all)
    return (pos_table.float()[idx_c] * w_c[:, :, None]).sum(1)


def vision_rope_tables(
    grid_thw: torch.Tensor,
    head_dim: int = VIS_HD_DIM,
    merge: int = SPATIAL_MERGE_SIZE,
    theta: float = VIS_ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to Qwen3-VL 2D axial vision RoPE."""
    pos = []
    for t, h, w in grid_thw.tolist():
        hp, wp = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        shp = (h // merge, merge, w // merge, merge)
        hp = hp.reshape(shp).transpose(1, 2).flatten()
        wp = wp.reshape(shp).transpose(1, 2).flatten()
        pos.append(torch.stack([hp, wp], -1).repeat(t, 1))
    pos = torch.cat(pos)
    spatial = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float32) / spatial))
    freqs = pos[..., None].float() * inv
    hw = torch.cat([freqs[:, 0], freqs[:, 1]], -1)
    emb = torch.cat([hw, hw], -1)
    return emb.cos(), emb.sin()


def build_text_mrope_cos_sin_signed(
    position_ids_3_l: torch.Tensor,
    *,
    head_dim: int = V_HD_RAW,
    theta: float = V_ROPE_THETA,
    mrope_section: Sequence[int] = V_MROPE_SECTION,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3-VL interleaved mRoPE ``(cos_full, sin_signed)`` of shape ``[L, 128]`` fp32.

    Matches ``Qwen3VLTextRotaryEmbedding`` (``mrope_interleaved=True``, ``section=[24, 20, 20]``).
    """
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    freqs = position_ids_3_l.to(torch.float32)[:, :, None] * inv[None, None, :]  # [3, L, 64]
    out = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        idx = slice(offset, mrope_section[axis] * 3, 3)
        out[..., idx] = freqs[axis][..., idx]
    emb = torch.cat([out, out], dim=-1)  # [L, 128]
    c = emb.cos()
    s = emb.sin()
    half = head_dim // 2
    sin_signed = torch.cat([-s[:, :half], s[:, half:]], dim=-1)
    return c.contiguous(), sin_signed.contiguous()


def build_1d_rope_cos_sin_signed(
    positions_1d: torch.Tensor,
    *,
    head_dim: int = E_HD_RAW,
    theta: float = V_ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 1D RoPE for suffix positions (identical to mRoPE when all 3 axes are equal)."""
    pos3 = positions_1d.to(torch.long)[None, :].expand(3, -1)
    return build_text_mrope_cos_sin_signed(pos3, head_dim=head_dim, theta=theta)


def create_sinusoidal_pos_embedding(
    time_scalar: float,
    dimension: int = E_HIDDEN,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Exact match to ``lingbot_vla_v2.model_core.utils.create_sinusoidal_pos_embedding``."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2.0 * math.pi
    sin_input = scaling_factor * float(time_scalar)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=0)


def build_suffix_self_mask() -> torch.Tensor:
    """``[64, 64]`` bf16 suffix self-attention mask matching ``att_masks = [1, 1, 0, ..., 0]``.

    - Row 0 (state): attends ONLY col 0 (itself); cannot attend action rows 1..50.
    - Rows 1..50 (actions): attend col 0 (state) + cols 1..50 (bidirectional).
    - Rows 51..63 (pad): attend col 0 so softmax stays finite.
    """
    m = torch.full((SUFFIX_RT * TILE, SUFFIX_RT * TILE), MASK_NEG, dtype=torch.float32)
    m[0, 0] = 0.0
    m[1:SUFFIX_LEN, :SUFFIX_LEN] = 0.0
    m[SUFFIX_LEN:, 0] = 0.0
    return m.to(torch.bfloat16).contiguous()


def build_action_out_mask() -> torch.Tensor:
    """``[64, 64]`` fp32 mask: 1.0 on rows ``1..50`` and cols ``0..54``, 0.0 elsewhere."""
    m = torch.zeros(SUFFIX_RT * TILE, ACT_DIM_PAD, dtype=torch.float32)
    m[1:SUFFIX_LEN, :MAX_ACTION_DIM] = 1.0
    return m


def build_act_rows_mask() -> torch.Tensor:
    """``[64, 32]`` fp32 mask: 1.0 on rows ``1..50``, 0.0 on row 0 and rows ``51..63``."""
    m = torch.zeros(SUFFIX_RT * TILE, TILE, dtype=torch.float32)
    m[1:SUFFIX_LEN, :] = 1.0
    return m


def build_row0_mask() -> torch.Tensor:
    """``[32, 32]`` fp32 mask: 1.0 on row 0, 0.0 on rows 1..31."""
    m = torch.zeros(TILE, TILE, dtype=torch.float32)
    m[0, :] = 1.0
    return m


# ------------------------------------------------------------------ exact image, slot, & prompt preprocessing
def _to_chw_float01(img: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        arr = np.ascontiguousarray(img)
        if not arr.flags.writeable:
            arr = arr.copy()
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(arr)
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[-1] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1)
    if t.dtype == torch.uint8:
        return t.to(torch.float32) / 255.0
    tf = t.to(torch.float32)
    if tf.numel() > 0 and float(tf.max()) > 1.5:
        tf = tf / 255.0
    return tf


def preprocess_cameras_to_patches(images_rgb: Sequence[Union[np.ndarray, torch.Tensor]]) -> torch.Tensor:
    """Exact match to ``LingbotVLAV2ImageProcessorStep`` -> temporal-folded ``[N_cam, 256, 768]`` bf16 patches.

    Matches: ``tv_resize([256, 256], antialias=True)`` -> ``* 255.0`` -> rescale ``1/255`` ->
    normalize ``(x - 0.5) / 0.5`` -> merge-window patchify ``(8, 2, 16, 8, 2, 16)``.
    """
    outs = []
    for im in images_rgb:
        t = _to_chw_float01(im)
        if tuple(t.shape[-2:]) != (IMG_SIZE, IMG_SIZE):
            t = tv_resize(t, [IMG_SIZE, IMG_SIZE], antialias=True)
        # Qwen2VLImageProcessor: rescale(1/255) on (t * 255) == t, then (t - 0.5) / 0.5 = 2*t - 1
        y = t * 2.0 - 1.0  # [3, 256, 256]
        # Exact Qwen2VL patchify in merge-window order [8, 8, 2, 2, 3, 16, 16] -> [256, 768]
        p = (
            y.reshape(3, 8, 2, 16, 8, 2, 16)
            .permute(1, 4, 2, 5, 0, 3, 6)
            .contiguous()
            .reshape(PATCHES_PER_CAM, VIS_PE_K)
        )
        outs.append(p)
    return torch.stack(outs, dim=0).to(torch.bfloat16).contiguous()


def _to_canonical(
    raw: torch.Tensor,
    spans: Dict[str, List[List[int]]],
    canonical_joints: Dict[str, int],
    width: int,
) -> torch.Tensor:
    out = torch.zeros(*raw.shape[:-1], width, dtype=torch.float32)
    offset = 0
    for joint, dim in canonical_joints.items():
        pos = offset
        for start, end in spans.get(joint, []):
            out[..., pos : pos + end - start] = raw[..., start:end]
            pos += end - start
        offset += dim
    return out


def _from_canonical(
    canon: torch.Tensor,
    spans: Dict[str, List[List[int]]],
    canonical_joints: Dict[str, int],
) -> torch.Tensor:
    raw_dim = max(end for sp in spans.values() for _, end in sp)
    raw = torch.zeros(*canon.shape[:-1], raw_dim, dtype=torch.float32)
    offset = 0
    for joint, dim in canonical_joints.items():
        pos = offset
        for start, end in spans.get(joint, []):
            raw[..., start:end] = canon[..., pos : pos + end - start]
            pos += end - start
        offset += dim
    return raw


class LingBotVLAv2Preprocessor:
    """Exact standalone LeRobot v0.7.1 LingBot-VLA 2.0 preprocessor & postprocessor.

    Matches ``lerobot/lingbot_vla_v2_robotwin``'s ``policy_preprocessor.json`` &
    ``policy_postprocessor.json`` bit-for-bit without requiring GPU or transformers chat-template quirks:
      - Quantile state normalization ``2 * (x - q01) / (q99 - q01) - 1`` (or MEAN_STD if configured)
      - Canonical 55-D slot mapping (RoboTwin 14-D -> canonical 55-D)
      - Qwen3-VL 256x256 merge-window patchify
      - Qwen3 chat template ``<|im_start|>user\\n{task}<|im_end|>\\n`` right-padded to ``max_length=72``
      - Exact transformers-4.57 mRoPE position IDs (vision 2D grid, valid lang, pad=1, 16 align queries contiguous)
      - Inverse slot mapping + quantile unnormalization back to raw RoboTwin 14-D action space
    """

    def __init__(
        self,
        *,
        tokenizer_json_path: str | Path,
        config_json: Dict[str, Any],
        state_stats: Optional[Dict[str, torch.Tensor]] = None,
        action_stats: Optional[Dict[str, torch.Tensor]] = None,
        num_cameras: int = DEFAULT_NUM_CAMERAS,
        eps: float = 1e-8,
    ) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json_path))
        self.config_json = dict(config_json)
        self.num_cameras = int(num_cameras)
        self.eps = float(eps)

        self.tokenizer_max_length = int(config_json.get("tokenizer_max_length", DEFAULT_TOKENIZER_MAX_LENGTH))
        self.use_vision_boundaries = bool(config_json.get("qwen3vl_use_vision_boundaries", True))
        self.vlm_causal = bool(config_json.get("vlm_causal", True))
        self.use_align = bool(config_json.get("align_params"))
        self.num_align_tokens = self._count_align_tokens(config_json.get("align_params") or {})

        self.canonical_joints: Dict[str, int] = dict(config_json.get("canonical_joints") or DEFAULT_CANONICAL_JOINTS)
        self.max_state_dim = int(config_json.get("max_state_dim", MAX_STATE_DIM))
        self.max_action_dim = int(config_json.get("max_action_dim", MAX_ACTION_DIM))
        self.state_spans = self._parse_spans(config_json.get("state_slots"), "observation.state")
        self.action_spans = self._parse_spans(config_json.get("action_slots"), "action")

        norm_map = config_json.get("normalization_mapping") or {}
        self.state_norm_mode = str(norm_map.get("STATE", "QUANTILES")).upper()
        self.action_norm_mode = str(norm_map.get("ACTION", "QUANTILES")).upper()
        self.state_stats = state_stats or {}
        self.action_stats = action_stats or {}

        self._prompt_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}

    @staticmethod
    def _count_align_tokens(params: Dict[str, Any]) -> int:
        if not params:
            return 0
        n = int(params.get("num_task_tokens", 8))
        depth = params.get("depth") or {}
        video = {**depth, **(params.get("video") or {})}
        total = n  # current
        use_fv = bool(params.get("use_future_video", False))
        if use_fv:
            if bool(video.get("use_cls_loss", False)):
                total += 1
            if bool(video.get("use_patch_loss", True)) and not bool(video.get("share_future_depth_query", False)):
                total += n
        if bool(depth.get("use_future_depth", False)):
            total += n
        return total

    def _parse_spans(self, slots: Optional[Dict[str, Any]], key: str) -> Dict[str, List[List[int]]]:
        if not slots:
            spans: Dict[str, List[List[int]]] = {}
            offset = 0
            for joint, dim in self.canonical_joints.items():
                spans[joint] = [[offset, offset + dim]]
                offset += dim
            return spans
        out: Dict[str, List[List[int]]] = {}
        prefix = f"{key}."
        for name, mapping in slots.items():
            joint = name[len(prefix) :] if name.startswith(prefix) else name
            origin_keys = mapping.get("origin_keys", []) if isinstance(mapping, dict) else mapping.origin_keys
            out[joint] = [[int(sp["start"]), int(sp["end"])] for origin in origin_keys for sp in origin.values()]
        return out

    def normalize_state_to_canonical(self, raw_state: Union[np.ndarray, torch.Tensor, Sequence[float]]) -> torch.Tensor:
        """Normalize raw robot state (e.g. 14-D RoboTwin) and map onto 55-D canonical vector (fp32)."""
        s = torch.as_tensor(raw_state, dtype=torch.float32).reshape(-1)
        if self.state_stats:
            if self.state_norm_mode == "QUANTILES" and "q01" in self.state_stats and "q99" in self.state_stats:
                q01 = self.state_stats["q01"].float()
                q99 = self.state_stats["q99"].float()
                denom = q99 - q01
                denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
                s = 2.0 * (s - q01) / denom - 1.0
            elif self.state_norm_mode == "MEAN_STD" and "mean" in self.state_stats and "std" in self.state_stats:
                s = (s - self.state_stats["mean"].float()) / (self.state_stats["std"].float() + self.eps)
            elif self.state_norm_mode == "QUANTILE10" and "q10" in self.state_stats and "q90" in self.state_stats:
                q10 = self.state_stats["q10"].float()
                q90 = self.state_stats["q90"].float()
                denom = q90 - q10
                denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
                s = 2.0 * (s - q10) / denom - 1.0
        return _to_canonical(s, self.state_spans, self.canonical_joints, self.max_state_dim)

    def postprocess_actions(self, canonical_actions: torch.Tensor) -> np.ndarray:
        """Invert 55-D canonical slot mapping and unnormalize back to raw robot action space (e.g. [50, 14])."""
        a = canonical_actions.detach().to(torch.float32).cpu()
        if a.ndim == 3:
            a = a[0]
        raw = _from_canonical(a[:CHUNK_SIZE, : self.max_action_dim], self.action_spans, self.canonical_joints)
        if self.action_stats:
            if self.action_norm_mode == "QUANTILES" and "q01" in self.action_stats and "q99" in self.action_stats:
                q01 = self.action_stats["q01"].float()
                q99 = self.action_stats["q99"].float()
                denom = q99 - q01
                denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
                raw = (raw + 1.0) * denom / 2.0 + q01
            elif self.action_norm_mode == "MEAN_STD" and "mean" in self.action_stats and "std" in self.action_stats:
                raw = raw * (self.action_stats["std"].float() + self.eps) + self.action_stats["mean"].float()
        return raw.numpy().astype(np.float32, copy=False)

    def tokenize_prompt(self, instruction: Optional[str] = None) -> Tuple[List[int], List[bool]]:
        """Exact Qwen3 chat template + right-padding to ``tokenizer_max_length``."""
        task = DEFAULT_TASK if not instruction else str(instruction)
        chat = f"<|im_start|>user\n{task}<|im_end|>\n"
        enc = self.tok.encode(chat, add_special_tokens=False).ids[: self.tokenizer_max_length]
        valid_len = len(enc)
        pad_n = self.tokenizer_max_length - valid_len
        ids = list(enc) + [PAD_TOKEN_ID] * pad_n
        mask = [True] * valid_len + [False] * pad_n
        return ids, mask

    def build_prefix_and_expert_tensors(
        self,
        instruction: Optional[str],
        preset: LingBotVLAv2CompiledPreset,
    ) -> Dict[str, Any]:
        """Build and cache fixed-shape Stage 2 & Stage 3 tensors for ``(instruction, preset.prefix_len)``."""
        task = DEFAULT_TASK if not instruction else str(instruction)
        p = preset.prefix_len
        ck = (task, p)
        cached = self._prompt_cache.get(ck)
        if cached is not None:
            return cached

        lang_ids, lang_mask = self.tokenize_prompt(task)
        n_cam = preset.num_cameras
        # Build exact token stream:
        #   [cam0 (<vs>, 64 img, <ve>), cam1 (...), cam2 (...), lang(72), align(16)]
        tok_u32 = np.full((p,), PAD_TOKEN_ID, dtype=np.uint32)
        pad_mask = torch.zeros(p, dtype=torch.bool)
        pos3 = torch.ones(3, p, dtype=torch.long)  # transformers 4.57 convention: pad positions = 1

        cursor = 0
        mrope_cur = 0
        img_slot = 0
        grid_h = GRID_SIDE // SPATIAL_MERGE_SIZE  # 8
        grid_w = GRID_SIDE // SPATIAL_MERGE_SIZE  # 8

        for _cam in range(n_cam):
            if self.use_vision_boundaries:
                tok_u32[cursor] = VISION_START_TOKEN_ID
                pad_mask[cursor] = True
                pos3[:, cursor] = mrope_cur
                cursor += 1
                mrope_cur += 1
            for h in range(grid_h):
                for w in range(grid_w):
                    tok_u32[cursor] = IMG_SENTINEL_BIT | img_slot
                    pad_mask[cursor] = True
                    pos3[0, cursor] = mrope_cur
                    pos3[1, cursor] = mrope_cur + h
                    pos3[2, cursor] = mrope_cur + w
                    cursor += 1
                    img_slot += 1
            mrope_cur += max(grid_h, grid_w)
            if self.use_vision_boundaries:
                tok_u32[cursor] = VISION_END_TOKEN_ID
                pad_mask[cursor] = True
                pos3[:, cursor] = mrope_cur
                cursor += 1
                mrope_cur += 1

        for tid, vm in zip(lang_ids, lang_mask):
            tok_u32[cursor] = int(tid)
            pad_mask[cursor] = bool(vm)
            if vm:
                pos3[:, cursor] = mrope_cur
                mrope_cur += 1
            else:
                pos3[:, cursor] = 1
            cursor += 1

        for qi in range(self.num_align_tokens):
            tok_u32[cursor] = ALIGN_SENTINEL_BIT | qi
            pad_mask[cursor] = True
            pos3[:, cursor] = mrope_cur
            cursor += 1
            mrope_cur += 1

        seq_len = cursor
        if seq_len > p:
            raise ValueError(f"Prefix length {seq_len} exceeds compiled prompt_bucket={p}")

        # Exact causal 2D mask matching make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        qi_idx = torch.arange(p)[:, None]
        kj_idx = torch.arange(p)[None, :]
        causal = kj_idx <= qi_idx
        allow_2d = causal & pad_mask[None, :] & pad_mask[:, None]
        # Masked rows attend col 0 so softmax stays finite (no NaN)
        allow_2d[~pad_mask, :] = False
        allow_2d[~pad_mask, 0] = True
        prefix_mask_2d = torch.where(allow_2d, 0.0, MASK_NEG).to(torch.bfloat16).contiguous()

        cos_p, sin_p = build_text_mrope_cos_sin_signed(pos3)

        # Suffix prefix-KV attention mask [64, P] bf16: valid prefix cols = 0.0, pad cols = -1e4
        exp_pmask = torch.where(pad_mask, 0.0, MASK_NEG).to(torch.bfloat16)[None, :].expand(
            SUFFIX_RT * TILE, p
        ).contiguous()

        # Suffix RoPE positions [64]: prefix_offset + 0..50 for valid suffix rows, 1 for pad rows 51..63
        valid_pos = pos3.masked_fill(~pad_mask.unsqueeze(0), 0)
        prefix_offset = int(valid_pos.amax().item()) + 1
        suf_pos = torch.ones(SUFFIX_RT * TILE, dtype=torch.long)
        suf_pos[:SUFFIX_LEN] = prefix_offset + torch.arange(SUFFIX_LEN, dtype=torch.long)
        cos_e, sin_e = build_1d_rope_cos_sin_signed(suf_pos)

        res = {
            "tokens": torch.from_numpy(tok_u32.view(np.int32).reshape(1, p).copy()),
            "prefix_mask_2d": prefix_mask_2d,
            "cos_p": cos_p.to(torch.bfloat16).contiguous(),
            "sin_p": sin_p.to(torch.bfloat16).contiguous(),
            "exp_pmask": exp_pmask,
            "cos_e": cos_e.to(torch.bfloat16).contiguous(),
            "sin_e": sin_e.to(torch.bfloat16).contiguous(),
            "seq_len": seq_len,
            "valid_mask": pad_mask,
            "prefix_pos3": pos3,
            "prefix_offset": prefix_offset,
        }
        self._prompt_cache[ck] = res
        return res
