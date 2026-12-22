"""Bit-exact host pre-processing and post-processing for LaWAM (matches LeRobot LaWAM processor 0.0 diff).

Pre-processing:
  - Resizes RGB images to 256 x 256 (matching ``ImageCropResizeProcessorStep(resize_size=(256, 256))``).
  - Builds Qwen3-VL single-frame patches ``[512, 768]`` (temporal patch folded algebraically).
  - Builds DINOv3 ImageNet-normalized patches ``[288, 768]`` (rows 0..255 = 16x16 patches of primary cam,
    rows 256..287 = zeros; prefix tokens cls + 4 registers sit in ``posb`` rows 256..260).
  - Builds right-padded Qwen3-VL prompt tensors for bucket ``S_b``:
    - ``text_rows [S_b, 2048]`` (token embeddings with ``act_query`` / ``flow_action_query`` injected,
      image_pad and pad rows zeroed)
    - ``place [S_b, 128]`` (0/1 placement matrix for cam0 and cam1 merged tokens)
    - ``act_sel [32, S_b]`` (0/1 selector extracting the 8 ``act_placeholder`` rows of ``h_vlm``)
    - ``vlm_key_mask [32, S_b]`` (0.0 for valid VLM rows ``0..S_real-1``, ``-1e9`` for pad rows)
    - Static per-bucket ``rope [S_b, 256]`` (1D sequential RoPE ``0..S_b-1`` matching ``Qwen3VLModel``
      when called with ``inputs_embeds``) and static per-bucket causal ``mask [S_b, S_b]``.

Post-processing:
  - Exact LeRobot LaWAM pipeline: clip [-1, 1] -> pre_snap gripper (>= 0.5 -> 1.0 else 0.0)
    -> MIN_MAX unnormalise -> binarise gripper (2.0 * (g > 0.5) - 1.0).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    ACT_QUERIES,
    DEFAULT_BUCKETS,
    DEFAULT_INSTRUCTION,
    DINOV3_HEAD_DIM,
    DINOV3_PATCH,
    DINOV3_ROPE_THETA,
    DIT_ACTION_DIM,
    DIT_ACTION_HORIZON,
    DIT_OUT_ACTION_DIM,
    FLOW_QUERIES,
    IMAGE_HW,
    IMAGE_PAD_ID,
    MASK_NEG,
    MERGED_PER_CAM,
    PAD_TOKEN_ID,
    PLACEHOLDER_TOKEN,
    PLACEHOLDER_TOKEN_ID,
    QWEN_LLM_HEAD_DIM,
    QWEN_LLM_ROPE_THETA,
    QWEN_VISION_GRID_SIDE,
    QWEN_VISION_HEAD_DIM,
    QWEN_VISION_MERGE,
    QWEN_VISION_PATCH,
    QWEN_VISION_ROPE_THETA,
    QWEN_VISION_TEMPORAL_PATCH,
    bucket_for_length,
)

ImageLike = Union[np.ndarray, torch.Tensor]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
COT_BEFORE_WRIST = "Your task is {instruction}.\n\nFrom main-view observations, infer the robot arm's motion."
COT_AFTER_WRIST = "Then use observations and the inferred motion to produce the robot policy actions."


def to_float_chw(img: ImageLike) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(np.ascontiguousarray(img))
    if img.dtype == torch.uint8:
        if img.ndim != 3:
            raise ValueError(f"uint8 image must be HWC, got {tuple(img.shape)}")
        x = img.permute(2, 0, 1).float() / 255.0
    else:
        x = img.float()
    if x.ndim == 3 and x.shape[0] != 3 and x.shape[-1] == 3:
        x = x.permute(2, 0, 1)
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    if x.ndim != 3 or x.shape[0] != 3:
        raise ValueError(f"expected RGB [3, H, W] or [H, W, 3], got {tuple(x.shape)}")
    return x.contiguous()


def resize_256(x: torch.Tensor, hw: Tuple[int, int] = IMAGE_HW) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(hw):
        return x
    return F.interpolate(x[None], size=tuple(hw), mode="bilinear", align_corners=False)[0]


def qwen_single_frame_patchify(x_chw: torch.Tensor, patch: int = QWEN_VISION_PATCH, merge: int = QWEN_VISION_MERGE) -> torch.Tensor:
    """``[3, 256, 256]`` in [0, 1] -> ``[256, 768]`` Qwen3-VL merge-window single-frame patches."""
    x = (x_chw - 0.5) / 0.5
    c, h, w = x.shape
    gh, gw = h // patch, w // patch
    p = x.reshape(c, gh // merge, merge, patch, gw // merge, merge, patch)
    p = p.permute(1, 4, 2, 5, 0, 3, 6).contiguous()  # [8, 8, 2, 2, 3, 16, 16]
    return p.reshape(gh * gw, c * patch * patch)


def dino_patchify_padded(x_chw: torch.Tensor, patch: int = DINOV3_PATCH) -> torch.Tensor:
    """``[3, 256, 256]`` in [0, 1] -> ``[288, 768]`` ImageNet-normalized DINOv3 patches + 32 zero rows (row tile 8)."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]
    x = (x_chw - mean) / std
    c, h, w = x.shape
    gh, gw = h // patch, w // patch
    # Matches Conv2d(3, 768, kernel_size=16, stride=16).flatten(2).transpose(1, 2):
    # output token (r, col) sees patch [c, r*16:(r+1)*16, col*16:(col+1)*16] flattened in (c, ph, pw) order!
    p = x.reshape(c, gh, patch, gw, patch).permute(1, 3, 0, 2, 4).contiguous()
    patches = p.reshape(gh * gw, c * patch * patch)  # [256, 768]
    out = torch.zeros(288, c * patch * patch, dtype=torch.float32)
    out[:256] = patches
    return out


def fold_temporal_patch_weight(w: torch.Tensor, temporal_patch: int = QWEN_VISION_TEMPORAL_PATCH) -> torch.Tensor:
    """``[1024, 3, 2, 16, 16]`` -> ``[1024, 768]`` summed over t."""
    return w.float().sum(dim=2).reshape(w.shape[0], -1)


def _axis_taps(index: torch.Tensor, size: int, side: int) -> Tuple[torch.Tensor, torch.Tensor]:
    index = index.to(torch.float32)
    src = index * (side - 1) / max(size - 1, 1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    dist = (src[:, None] - floor[:, None] - offsets).abs()
    return taps, (1.0 - dist).clamp(min=0.0)


def vision_pos_embeds(pos_table: torch.Tensor, grid_thw: torch.Tensor, side: int = QWEN_VISION_GRID_SIDE, merge: int = QWEN_VISION_MERGE) -> torch.Tensor:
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


def vision_rope_tables(grid_thw: torch.Tensor, head_dim: int = QWEN_VISION_HEAD_DIM, merge: int = QWEN_VISION_MERGE, theta: float = QWEN_VISION_ROPE_THETA) -> Tuple[torch.Tensor, torch.Tensor]:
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


def dinov3_rope_table_padded(grid_h: int = 16, grid_w: int = 16, head_dim: int = DINOV3_HEAD_DIM, theta: float = DINOV3_ROPE_THETA) -> torch.Tensor:
    """``[288, 128]`` fp32 ``cos | signed_sin`` for permuted DINOv3 (rows 0..255 = patches, rows 256..287 = identity RoPE)."""
    coords_h = torch.arange(0.5, grid_h, dtype=torch.float32) / grid_h
    coords_w = torch.arange(0.5, grid_w, dtype=torch.float32) / grid_w
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
    coords = 2.0 * coords - 1.0
    inv_freq = 1.0 / (theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32))
    angles = (2.0 * math.pi * coords[:, :, None] * inv_freq[None, None, :]).flatten(1, 2).tile(2)
    cos = torch.ones(288, head_dim, dtype=torch.float32)
    sin = torch.zeros(288, head_dim, dtype=torch.float32)
    cos[: grid_h * grid_w] = torch.cos(angles)
    sin[: grid_h * grid_w] = torch.sin(angles)
    sgn = torch.ones(head_dim, dtype=torch.float32)
    sgn[: head_dim // 2] = -1.0
    return torch.cat([cos, sin * sgn], dim=-1)


def llm_1d_rope_table(seq_len: int, head_dim: int = QWEN_LLM_HEAD_DIM, theta: float = QWEN_LLM_ROPE_THETA) -> torch.Tensor:
    """``[seq_len, 256]`` fp32 ``cos | signed_sin`` for sequential 1D positions ``0..seq_len-1``
    (exact match to ``Qwen3VLModel.forward(inputs_embeds=...)`` without ``input_ids``)."""
    pos = torch.arange(seq_len, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = pos[:, None] * inv[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    sgn = torch.ones(head_dim, dtype=torch.float32)
    sgn[: head_dim // 2] = -1.0
    return torch.cat([cos, sin * sgn], dim=-1)


def llm_causal_mask(seq_len: int) -> torch.Tensor:
    """Static right-padded causal mask ``[seq_len, seq_len]`` (exact for every real token ``0..S_real-1``)."""
    allowed = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    m = torch.zeros(seq_len, seq_len, dtype=torch.float32)
    m.masked_fill_(~allowed, MASK_NEG)
    return m


class LaWAMTokenizer:
    """Fast tokenizers-backed Qwen3-VL tokenizer with ``<ACT_PH>`` added (bit-identical to HF AutoProcessor)."""

    def __init__(self, tokenizer_json_path: str | Path):
        from tokenizers import AddedToken, Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json_path))
        self.tok.add_special_tokens([AddedToken(PLACEHOLDER_TOKEN, special=True, normalized=False)])
        self.placeholder_id = int(self.tok.token_to_id(PLACEHOLDER_TOKEN))
        if self.placeholder_id != PLACEHOLDER_TOKEN_ID:
            raise ValueError(f"Expected <ACT_PH> id {PLACEHOLDER_TOKEN_ID}, got {self.placeholder_id}")

    def encode_prompt(self, instruction: str) -> torch.Tensor:
        act_ph = " ".join([PLACEHOLDER_TOKEN] * ACT_QUERIES)
        flow_ph = " ".join([PLACEHOLDER_TOKEN] * FLOW_QUERIES)
        t_before = f"{COT_BEFORE_WRIST.replace('{instruction}', instruction)}\n{act_ph}"
        t_after = f"{COT_AFTER_WRIST.replace('{instruction}', instruction)}\n{flow_ph}"
        img_blk = "<|vision_start|>" + "<|image_pad|>" * MERGED_PER_CAM + "<|vision_end|>"
        chat = f"<|im_start|>user\n{img_blk}{t_before}{img_blk}{t_after}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tok.encode(chat, add_special_tokens=False).ids
        return torch.tensor(ids, dtype=torch.long)


@dataclass
class FormattedPrompt:
    key: Tuple[str, int]
    instruction: str
    bucket: int
    real_len: int
    input_ids: torch.Tensor  # [S_b]
    text_rows: torch.Tensor  # [S_b, 2048] fp32 (with act_query/flow_query injected, image_pad/pad zeroed)
    place: torch.Tensor  # [S_b, 128] fp32 0/1
    act_sel: torch.Tensor  # [32, S_b] fp32 0/1 (rows 0..7 select the 8 act_placeholder rows)
    vlm_key_mask: torch.Tensor  # [32, S_b] fp32 (0 for valid, -1e9 for pad)
    act_indices: Tuple[int, ...]
    host_cache: Optional[Dict[str, Any]] = None


class LaWAMFormatter:
    """Formats cameras, instructions, noise, and caches instruction-dependent tensors per (instruction, bucket)."""

    CACHE_SIZE = 32

    def __init__(
        self,
        tokenizer: LaWAMTokenizer,
        embed_table: torch.Tensor,
        act_query: torch.Tensor,
        flow_query: torch.Tensor,
        post_stats: Dict[str, Dict[str, torch.Tensor]],
        config: Dict[str, Any],
        buckets: Sequence[int] = DEFAULT_BUCKETS,
    ):
        self.tok = tokenizer
        self.embed_table = embed_table.float()
        self.act_query = act_query.float()
        self.flow_query = flow_query.float()
        self.post_stats = post_stats
        self.config = config
        self.buckets = tuple(sorted(int(b) for b in buckets))
        self._cache: "OrderedDict[Tuple[str, Optional[int]], FormattedPrompt]" = OrderedDict()

    def format_prompt(self, instruction: Optional[str] = None, bucket: Optional[int] = None) -> FormattedPrompt:
        ins = DEFAULT_INSTRUCTION if instruction is None else str(instruction)
        ck = (ins, bucket)
        fp = self._cache.get(ck)
        if fp is not None:
            self._cache.move_to_end(ck)
            return fp

        ids_real = self.tok.encode_prompt(ins)
        real_len = int(ids_real.numel())
        s_b = bucket_for_length(real_len, self.buckets) if bucket is None else int(bucket)
        if s_b not in self.buckets:
            raise ValueError(f"Requested prompt_bucket={s_b} not in compiled buckets {self.buckets}")
        if real_len > s_b:
            raise ValueError(f"Prompt length {real_len} exceeds requested prompt_bucket={s_b}")

        ids = torch.full((s_b,), PAD_TOKEN_ID, dtype=torch.long)
        ids[:real_len] = ids_real

        img_pos = (ids_real == IMAGE_PAD_ID).nonzero(as_tuple=False).flatten()
        if int(img_pos.numel()) != 2 * MERGED_PER_CAM:
            raise ValueError(f"Expected {2 * MERGED_PER_CAM} image tokens, got {int(img_pos.numel())}")

        ph_pos = (ids_real == self.tok.placeholder_id).nonzero(as_tuple=False).flatten()
        if int(ph_pos.numel()) != ACT_QUERIES + FLOW_QUERIES:
            raise ValueError(f"Expected {ACT_QUERIES + FLOW_QUERIES} <ACT_PH> tokens, got {int(ph_pos.numel())}")
        act_pos = ph_pos[:ACT_QUERIES]
        flow_pos = ph_pos[ACT_QUERIES:]

        rows = torch.zeros(s_b, self.embed_table.shape[1], dtype=torch.float32)
        rows[:real_len] = self.embed_table[ids_real]
        rows[act_pos] = self.act_query
        rows[flow_pos] = self.flow_query
        rows[img_pos] = 0.0

        place = torch.zeros(s_b, 2 * MERGED_PER_CAM, dtype=torch.float32)
        place[img_pos, torch.arange(2 * MERGED_PER_CAM)] = 1.0

        act_sel = torch.zeros(32, s_b, dtype=torch.float32)
        act_sel[torch.arange(ACT_QUERIES), act_pos] = 1.0

        vlm_key_mask = torch.zeros(32, s_b, dtype=torch.float32)
        if real_len < s_b:
            vlm_key_mask[:, real_len:] = MASK_NEG

        fp = FormattedPrompt(
            key=(ins, s_b),
            instruction=ins,
            bucket=s_b,
            real_len=real_len,
            input_ids=ids,
            text_rows=rows,
            place=place,
            act_sel=act_sel,
            vlm_key_mask=vlm_key_mask,
            act_indices=tuple(int(x) for x in act_pos.tolist()),
        )
        self._cache[ck] = fp
        while len(self._cache) > self.CACHE_SIZE:
            self._cache.popitem(last=False)
        return fp

    def format_cameras(self, agentview_rgb: ImageLike, wrist_rgb: ImageLike) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(pix_qwen [2, 1, 256, 768], pix_dino [1, 1, 288, 768])``."""
        x0 = resize_256(to_float_chw(agentview_rgb))
        x1 = resize_256(to_float_chw(wrist_rgb))
        p0 = qwen_single_frame_patchify(x0)
        p1 = qwen_single_frame_patchify(x1)
        pix_qwen = torch.stack([p0, p1], dim=0).unsqueeze(1).contiguous()  # [2, 1, 256, 768]
        pix_dino = dino_patchify_padded(x0).reshape(1, 1, 288, 768).contiguous()
        return pix_qwen, pix_dino

    @staticmethod
    def format_noise(noise: Optional[torch.Tensor] = None, seed: Optional[int] = 0) -> torch.Tensor:
        """Returns ``[1, 1, 32, 32]`` fp32 noise tile (rows 0..7 x cols 0..31 valid, rows 8..31 zero)."""
        out = torch.zeros(32, 32, dtype=torch.float32)
        if noise is None:
            g = torch.Generator().manual_seed(0 if seed is None else int(seed))
            nz = torch.randn(DIT_ACTION_HORIZON, DIT_ACTION_DIM, generator=g, dtype=torch.float32)
        else:
            nz = torch.as_tensor(noise, dtype=torch.float32)
            if nz.ndim == 3:
                nz = nz[0]
            nz = nz[:DIT_ACTION_HORIZON, :DIT_ACTION_DIM]
        out[:DIT_ACTION_HORIZON, :DIT_ACTION_DIM] = nz
        return out.reshape(1, 1, 32, 32).contiguous()

    def postprocess_actions(self, actions_norm_8x7: torch.Tensor) -> torch.Tensor:
        """Exact LeRobot LaWAM postprocessor: clip -> pre_snap -> MIN_MAX unnorm -> binarize gripper."""
        a = actions_norm_8x7.float()[..., :DIT_OUT_ACTION_DIM].clone()
        g_dim = int(self.config.get("gripper_dim", 6))
        g_thr = float(self.config.get("gripper_threshold", 0.5))
        if self.config.get("clip_normalized_actions", True):
            a = a.clamp(-1.0, 1.0)
        if self.config.get("pre_snap_gripper_action", True) and a.shape[-1] > g_dim:
            a[..., g_dim] = (a[..., g_dim] >= g_thr).float()
        st = self.post_stats["action"]
        amin = st["min"].to(a.device, dtype=a.dtype)
        amax = st["max"].to(a.device, dtype=a.dtype)
        denom = torch.where((amax - amin) == 0, torch.tensor(1e-8, dtype=a.dtype, device=a.device), amax - amin)
        a = (a + 1.0) * 0.5 * denom + amin
        if self.config.get("binarize_gripper_action", True) and a.shape[-1] > g_dim:
            a[..., g_dim] = 2.0 * (a[..., g_dim] > g_thr).float() - 1.0
        return a
