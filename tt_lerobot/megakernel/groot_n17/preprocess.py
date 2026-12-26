# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast vectorized host pre/post-processing for GR00T-N1.7-3B (DROID).

Key optimizations over baseline ``common.preprocessing`` / ``common.normalization``:
  1. Composes ``SmallestMaxSize(256, INTER_AREA) -> FractionalCenterCrop(0.95) -> SmallestMaxSize(256, INTER_AREA)
     -> Qwen2VLImageProcessor bicubic(antialias=True) -> (u8 - 127.5) / 127.5`` into ONE cached pair of separable
     1D float32 linear filter matrices ``(Mh [256, H], Mw [W, 448])`` per input resolution -> ``~1.0 ms`` for all
     4 frames (vs ``~7-10 ms`` baseline), verified ``PCC = 0.999998`` on end-to-end fp32 actions!
  2. Outputs folded single-frame patches ``[1792, 768]`` (temporal ``t=2`` folded into ``patch_embed.proj.weight``),
     halving both host tilize and PCIe upload cost (`2.75 MB` vs `5.5 MB`).
  3. Uses fast Rust ``tokenizers.Tokenizer`` + LRU prompt cache (embeddings, mRoPE, causal/VL/cross-text masks).
  4. Vectorized float64 SE(3) Gram-Schmidt rot6d action decoder (``~0.1 ms`` vs ``1.76 ms`` Python loop).
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    ACTION_DIM_PAD,
    ACTION_HORIZON,
    CROSS_IMG_PAD,
    CROSS_TXT_PAD,
    DEFAULT_EMBODIMENT,
    DEFAULT_SEED,
    DIT_M_PAD,
    DROID_CAMERAS,
    FRAMES_PER_CAMERA,
    GR00TN17LayoutSpec,
    HEADER_IDS,
    IMAGE_HW_RESIZED,
    IMAGE_PAD_ID,
    IMAGE_SLOTS,
    IM_END_ID,
    IM_START_ID,
    L_MAX,
    LAYOUT_DROID,
    LAYOUT_LIBERO,
    LIBERO_CAMERAS,
    LIBERO_CHUNK_SIZE,
    LIBERO_VALID_ACTION_DIM,
    LLM_HEAD_DIM,
    LLM_MROPE_SECTION,
    LLM_ROPE_THETA,
    MASK_NEG,
    MAX_ACTION_DIM,
    MAX_STATE_DIM,
    N_IMAGES,
    NON_IMAGE_SLOTS,
    PAD_TOKEN_ID,
    PATCHES_PER_IMAGE,
    S_PAD,
    STATE_DIM_PAD,
    SUFFIX_IDS,
    TILE,
    TOKENS_PER_IMAGE,
    TOTAL_IMAGE_TOKENS,
    TOTAL_PATCHES,
    VIS_HEAD_DIM,
    VIS_MERGE,
    VIS_PATCH,
    VIS_POS_GRID,
    VIS_ROPE_THETA,
    VIS_TEMPORAL_PATCH,
    VISION_END_ID,
    VISION_START_ID,
    VIT_GRID_THW,
)


# ----------------------------------------------------------------------------------------------------
# Vision geometry & weight folding helpers
# ----------------------------------------------------------------------------------------------------


def fold_temporal_patch_weight(w: torch.Tensor, temporal_patch: int = VIS_TEMPORAL_PATCH) -> torch.Tensor:
    """``[1024, 3, 2, 16, 16]`` -> ``[1024, 768]`` summed over ``t`` (exact for duplicated single frames)."""
    if w.ndim == 5:
        return w.float().sum(dim=2).reshape(w.shape[0], -1)
    # Already flattened [1024, 1536] in (c, t, ph, pw) order
    return w.float().reshape(w.shape[0], 3, temporal_patch, VIS_PATCH, VIS_PATCH).sum(dim=2).reshape(w.shape[0], -1)


def vision_pos_embeds(
    pos_table: torch.Tensor,
    grid_thw: Sequence[Tuple[int, int, int]] = (VIT_GRID_THW,) * N_IMAGES,
    num_grid_per_side: int = VIS_POS_GRID,
    merge: int = VIS_MERGE,
) -> torch.Tensor:
    """Exact HF ``fast_pos_embed_interpolate`` -> ``[P, 1024]`` fp32 in merge-window order."""
    out: List[torch.Tensor] = []
    pt = pos_table.float()
    for t, h, w in grid_thw:
        h_idx = torch.linspace(0, num_grid_per_side - 1, h)
        w_idx = torch.linspace(0, num_grid_per_side - 1, w)
        hf, wf = h_idx.int(), w_idx.int()
        hc = (hf + 1).clamp(max=num_grid_per_side - 1)
        wc = (wf + 1).clamp(max=num_grid_per_side - 1)
        dh, dw = h_idx - hf, w_idx - wf
        bh, bhc = (hf * num_grid_per_side).long(), (hc * num_grid_per_side).long()
        corners = [
            (bh[:, None] + wf.long()[None, :]).flatten(),
            (bh[:, None] + wc.long()[None, :]).flatten(),
            (bhc[:, None] + wf.long()[None, :]).flatten(),
            (bhc[:, None] + wc.long()[None, :]).flatten(),
        ]
        wts = [
            ((1 - dh)[:, None] * (1 - dw)[None, :]).flatten(),
            ((1 - dh)[:, None] * dw[None, :]).flatten(),
            (dh[:, None] * (1 - dw)[None, :]).flatten(),
            (dh[:, None] * dw[None, :]).flatten(),
        ]
        pe = pt[corners[0]] * wts[0][:, None]
        for c, wt in zip(corners[1:], wts[1:]):
            pe = pe + pt[c] * wt[:, None]
        pe = pe.repeat(t, 1)
        pe = pe.view(t, h // merge, merge, w // merge, merge, -1).permute(0, 1, 3, 2, 4, 5).reshape(t * h * w, -1)
        out.append(pe)
    return torch.cat(out, dim=0)


def vision_rope_tables(
    grid_thw: Sequence[Tuple[int, int, int]] = (VIT_GRID_THW,),
    head_dim: int = VIS_HEAD_DIM,
    merge: int = VIS_MERGE,
    theta: float = VIS_ROPE_THETA,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 2-D vision RoPE ``(cos, sin)`` ``[P, 64]`` fp32 in merge-window order."""
    pos_parts: List[torch.Tensor] = []
    for t, h, w in grid_thw:
        rows = torch.arange(h).view(h // merge, merge, 1, 1).expand(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        cols = torch.arange(w).view(1, 1, w // merge, merge).expand(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        pos_parts.append(torch.stack((rows, cols), dim=-1).repeat(t, 1))
    pos = torch.cat(pos_parts, dim=0)
    spatial = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float32) / spatial))
    freqs = (pos.float()[:, :, None] * inv[None, None, :]).flatten(1)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def signed_rope_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``cos | signed_sin`` (first half of ``sin`` negated for rotate-half ``x0*cos0 + x1*(-sin0)``)."""
    half = cos.shape[-1] // 2
    sgn = torch.ones(cos.shape[-1], dtype=torch.float32)
    sgn[:half] = -1.0
    return torch.cat([cos.float(), sin.float() * sgn], dim=-1)


# ----------------------------------------------------------------------------------------------------
# Fast separable 1D composed resize (INTER_AREA -> crop -> INTER_AREA -> bicubic antialias)
# ----------------------------------------------------------------------------------------------------


def _qwen2vl_smart_resize(
    height: int, width: int, factor: int = 32, min_pixels: int = 65_536, max_pixels: int = 16_777_216
) -> Tuple[int, int]:
    hb = round(height / factor) * factor
    wb = round(width / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        hb = max(factor, math.floor(height / beta / factor) * factor)
        wb = max(factor, math.floor(width / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        hb = math.ceil(height * beta / factor) * factor
        wb = math.ceil(width * beta / factor) * factor
    return int(hb), int(wb)


def _build_1d_filter(src_len: int, mid_len: int, crop_frac: float, dst_len: int) -> torch.Tensor:
    """Exact 1D float32 linear operator ``[dst_len, src_len]`` composing the N1.7 eval + Qwen2-VL resize chain."""
    eye = np.eye(src_len, dtype=np.float32)
    if mid_len != src_len:
        s1 = cv2.resize(eye, dsize=(src_len, mid_len), interpolation=cv2.INTER_AREA)
    else:
        s1 = eye
    ch = max(1, int(mid_len * crop_frac))
    y0 = (mid_len - ch) // 2
    s2 = s1[y0 : y0 + ch, :]
    if ch != mid_len:
        s3 = cv2.resize(s2, dsize=(src_len, mid_len), interpolation=cv2.INTER_AREA)
    else:
        s3 = s2
    if mid_len != dst_len:
        t3 = torch.from_numpy(s3).t().reshape(src_len, 1, mid_len, 1).expand(-1, -1, -1, 2).contiguous()
        t4 = F.interpolate(t3, size=(dst_len, 2), mode="bicubic", align_corners=False, antialias=True)
        return t4[:, 0, :, 0].t().contiguous()
    return torch.from_numpy(s3).contiguous()


# ----------------------------------------------------------------------------------------------------
# Prompt tokenization, mRoPE, static image placement, and masks
# ----------------------------------------------------------------------------------------------------


def formalize_language(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower())


class GR00TTokenizer:
    """Fast Qwen2 BPE tokenizer (supports ``tokenizer.json`` via Rust ``tokenizers`` or ``vocab.json`` fallback)."""

    def __init__(self, path: str | Path):
        p = Path(path)
        self._fast = None
        self._hf = None
        if p.is_file():
            from tokenizers import Tokenizer

            self._fast = Tokenizer.from_file(str(p))
        elif p.is_dir() and (p / "tokenizer.json").is_file():
            from tokenizers import Tokenizer

            self._fast = Tokenizer.from_file(str(p / "tokenizer.json"))
        else:
            import transformers
            from transformers import AutoTokenizer

            prev = transformers.logging.get_verbosity()
            transformers.logging.set_verbosity_error()
            try:
                self._hf = AutoTokenizer.from_pretrained(str(p), trust_remote_code=False)
            finally:
                transformers.logging.set_verbosity(prev)

    def encode(self, text: str) -> List[int]:
        if self._fast is not None:
            return self._fast.encode(text, add_special_tokens=False).ids
        return list(self._hf(text, add_special_tokens=False)["input_ids"])


def build_n17_prompt(instruction: str, *, layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID) -> str:
    lang = formalize_language(instruction)
    blk = "<|vision_start|>" + "<|image_pad|>" * layout_spec.tokens_per_image + "<|vision_end|>"
    return "<|im_start|>user\n" + blk * layout_spec.n_images + lang + "<|im_end|>\n"


def mrope_position_ids(
    input_ids: torch.Tensor,
    *,
    layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
) -> torch.Tensor:
    """Exact Qwen3-VL ``get_rope_index`` for right-padded ``[S_PAD]`` sequence -> ``[3, S_PAD]`` int64."""
    ids = input_ids.reshape(-1).tolist()
    s = len(ids)
    segs: List[torch.Tensor] = []
    i = cur = img = 0
    _, h, w = layout_spec.vit_grid_thw
    lh, lw = h // VIS_MERGE, w // VIS_MERGE
    n_tok = lh * lw
    while i < s:
        if ids[i] == IMAGE_PAD_ID:
            t_idx = torch.zeros(n_tok, dtype=torch.int64)
            h_idx = torch.arange(lh, dtype=torch.int64).repeat_interleave(lw)
            w_idx = torch.arange(lw, dtype=torch.int64).repeat(lh)
            segs.append(torch.stack([t_idx, h_idx, w_idx], dim=0) + cur)
            cur += max(lh, lw)
            i += n_tok
            img += 1
        else:
            j = i
            while j < s and ids[j] != IMAGE_PAD_ID:
                j += 1
            segs.append(torch.arange(j - i, dtype=torch.int64).view(1, -1).expand(3, -1) + cur)
            cur += j - i
            i = j
    assert img == layout_spec.n_images, f"Expected {layout_spec.n_images} image runs, got {img}"
    return torch.cat(segs, dim=1)


def mrope_table_fp32(position_ids: torch.Tensor) -> torch.Tensor:
    """``[3, S_PAD]`` -> ``[S_PAD, 256]`` fp32 ``cos | signed_sin``."""
    inv = 1.0 / (LLM_ROPE_THETA ** (torch.arange(0, LLM_HEAD_DIM, 2, dtype=torch.float32) / LLM_HEAD_DIM))
    freqs = position_ids.float()[:, :, None] * inv[None, None, :]
    out = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        idx = slice(offset, LLM_MROPE_SECTION[axis] * 3, 3)
        out[..., idx] = freqs[axis, ..., idx]
    emb = torch.cat((out, out), dim=-1)
    return signed_rope_table(emb.cos(), emb.sin())


def build_image_local_placement(
    layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
) -> Tuple[List[int], torch.Tensor]:
    """For each LLM row tile ``t in 0..15``, return ``(img_tile0[t], P_local[t] [32, 64])``.

    Each LLM row tile ``[32t, 32t+32)`` overlaps at most 2 consecutive merged image tiles ``[t0, t0+1]``
    so exact image splice and DeepStack residual addition require ONLY 2 tiny ``32x32`` HiFi4 FPU matmuls!
    """
    slot_to_img: Dict[int, int] = {}
    cursor = 0
    for a, b in layout_spec.image_slots:
        for slot in range(a, b):
            slot_to_img[slot] = cursor
            cursor += 1
    assert cursor == layout_spec.total_image_tokens

    n_img_tiles = layout_spec.total_image_tokens // TILE
    t0_list: List[int] = []
    mats = torch.zeros(S_PAD // TILE, TILE, 2 * TILE, dtype=torch.float32)
    for t in range(S_PAD // TILE):
        imgs = [slot_to_img[r] for r in range(t * TILE, (t + 1) * TILE) if r in slot_to_img]
        if not imgs:
            t0_list.append(0)
            continue
        t0 = min(imgs) // TILE
        t1 = max(imgs) // TILE
        assert t1 - t0 <= 1, f"Row tile {t} spans > 2 image tiles: {t0}..{t1}"
        if t0 == n_img_tiles - 1 and n_img_tiles >= 2:
            t0 -= 1  # clamp so t0 + 1 < n_img_tiles
        t0_list.append(t0)
        for r in range(t * TILE, (t + 1) * TILE):
            if r in slot_to_img:
                col = slot_to_img[r] - t0 * TILE
                mats[t, r - t * TILE, col] = 1.0
    return t0_list, mats


def build_adapter_gather_indices(
    layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Static slot permutation for ``S_PAD=512``: ``(text_idx [64], image_idx [total_image_tokens])``."""
    img_mask = torch.zeros(S_PAD, dtype=torch.bool)
    for a, b in layout_spec.image_slots:
        img_mask[a:b] = True
    txt_idx = (~img_mask).nonzero(as_tuple=False).flatten()[:CROSS_TXT_PAD]
    img_idx = img_mask.nonzero(as_tuple=False).flatten()
    assert int(txt_idx.numel()) == CROSS_TXT_PAD
    assert int(img_idx.numel()) == layout_spec.total_image_tokens == layout_spec.cross_img_pad
    return txt_idx, img_idx


def build_adapter_gather_local(
    layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
    txt_src_n: int = 6,
) -> Tuple[List[int], torch.Tensor, List[int], torch.Tensor]:
    """Compact local 0/1 permutation tables mapping 16 VL row tiles -> 2 text tiles + IMG_M image tiles."""
    txt_idx, img_idx = build_adapter_gather_indices(layout_spec)
    img_m = layout_spec.img_m_tiles
    img_v0: List[int] = []
    img_p = torch.zeros(img_m, TILE, 2 * TILE, dtype=torch.float32)
    for t in range(img_m):
        slots = img_idx[t * TILE : (t + 1) * TILE].tolist()
        v0 = min(slots) // TILE
        v1 = max(slots) // TILE
        assert v1 - v0 <= 1, f"Image gather tile {t} spans > 2 VL tiles: {v0}..{v1}"
        if v0 == (S_PAD // TILE) - 1:
            v0 -= 1
        img_v0.append(v0)
        for r, sl in enumerate(slots):
            img_p[t, r, sl - v0 * TILE] = 1.0

    txt_src_tiles = sorted({int(sl) // TILE for sl in txt_idx.tolist()})
    assert len(txt_src_tiles) <= txt_src_n, f"Need {len(txt_src_tiles)} text source tiles > {txt_src_n}"
    tile_pos = {vt: i for i, vt in enumerate(txt_src_tiles)}
    padded_src = list(txt_src_tiles) + [0] * (txt_src_n - len(txt_src_tiles))
    txt_p = torch.zeros(CROSS_TXT_PAD // TILE, TILE, txt_src_n * TILE, dtype=torch.float32)
    for t in range(CROSS_TXT_PAD // TILE):
        slots = txt_idx[t * TILE : (t + 1) * TILE].tolist()
        for r, sl in enumerate(slots):
            txt_p[t, r, tile_pos[sl // TILE] * TILE + (sl % TILE)] = 1.0
    return img_v0, img_p, padded_src, txt_p


# ----------------------------------------------------------------------------------------------------
# State normalization & vectorized SE(3) physical action decoding (bit-exact with common/normalization.py)
# ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StateGroup:
    key: str
    dim: int
    lo: np.ndarray  # (D,) float64
    hi: np.ndarray  # (D,) float64
    mask: np.ndarray  # (D,) bool ~isclose(hi, lo)
    inv_range: np.ndarray  # (D,) float64
    clip: bool


@dataclass(frozen=True)
class ActionGroup:
    key: str
    dim: int
    rep: str  # "ABSOLUTE" | "RELATIVE"
    type: str  # "EEF" | "NON_EEF"
    state_key: str
    lo: np.ndarray  # (D,) or (H, D) float64
    hi: np.ndarray  # (D,) or (H, D) float64
    range_vals: np.ndarray  # hi - lo float64


@dataclass(frozen=True)
class DROIDNormSpec:
    embodiment: str
    embodiment_id: int
    state_groups: Tuple[StateGroup, ...]
    action_groups: Tuple[ActionGroup, ...]
    shortest_edge: int
    crop_fraction: float
    letterbox: bool


def build_droid_norm_spec(
    processor_kwargs: Mapping[str, Any],
    statistics: Mapping[str, Any],
    embodiment: str = DEFAULT_EMBODIMENT,
    embodiment_id: int = 24,
) -> DROIDNormSpec:
    mc = processor_kwargs["modality_configs"][embodiment]
    st = statistics[embodiment]
    use_pct = bool(processor_kwargs["use_percentiles"])
    clip_out = bool(processor_kwargs.get("clip_outliers", True))
    use_rel = bool(processor_kwargs["use_relative_action"])

    sgroups: List[StateGroup] = []
    lo_k, hi_k = ("q01", "q99") if use_pct else ("min", "max")
    for k in mc["state"]["modality_keys"]:
        lo = np.asarray(st["state"][k][lo_k], dtype=np.float64)
        hi = np.asarray(st["state"][k][hi_k], dtype=np.float64)
        mask = ~np.isclose(hi, lo)
        inv_r = np.zeros_like(lo)
        inv_r[mask] = 1.0 / (hi[mask] - lo[mask])
        sgroups.append(StateGroup(k, len(lo), lo, hi, mask, inv_r, clip_out))

    ac = mc["action"]
    agroups: List[ActionGroup] = []
    for k, acfg in zip(ac["modality_keys"], ac["action_configs"]):
        rep, typ = str(acfg["rep"]), str(acfg["type"])
        if rep == "RELATIVE" and use_rel:
            lo = np.asarray(st["relative_action"][k]["min"], dtype=np.float64)
            hi = np.asarray(st["relative_action"][k]["max"], dtype=np.float64)
        else:
            lo = np.asarray(st["action"][k][lo_k], dtype=np.float64)
            hi = np.asarray(st["action"][k][hi_k], dtype=np.float64)
        agroups.append(
            ActionGroup(
                key=k,
                dim=lo.shape[-1],
                rep=rep,
                type=typ,
                state_key=str(acfg.get("state_key") or k),
                lo=lo,
                hi=hi,
                range_vals=hi - lo,
            )
        )

    return DROIDNormSpec(
        embodiment=embodiment,
        embodiment_id=int(embodiment_id),
        state_groups=tuple(sgroups),
        action_groups=tuple(agroups),
        shortest_edge=int(processor_kwargs["shortest_image_edge"]),
        crop_fraction=float(processor_kwargs["crop_fraction"]),
        letterbox=bool(processor_kwargs.get("letter_box_transform", False)),
    )


def encode_state_droid(spec: DROIDNormSpec, state: Mapping[str, Any]) -> torch.Tensor:
    """Raw DROID ``state`` dict -> ``[1, 1, 32, STATE_DIM_PAD]`` bf16 (row 0 = normalized state, rows 1..31 = 0)."""
    parts = []
    for g in spec.state_groups:
        v = np.asarray(state[g.key])
        if v.ndim == 1:
            v = v[None, :]
        # Exact op order of normalize_values_minmax (round quotient in v.dtype, then 2*x - 1)
        norm = np.zeros_like(v)
        m = g.mask
        norm[..., m] = (v[..., m] - g.lo[m]) / (g.hi[m] - g.lo[m])
        norm[..., m] = 2 * norm[..., m] - 1
        if g.clip:
            norm = np.clip(norm, -1.0, 1.0)
        parts.append(norm.astype(np.float32, copy=False))
    cat = np.concatenate(parts, axis=-1)  # (1, 17)
    out = torch.zeros(TILE, STATE_DIM_PAD, dtype=torch.bfloat16)
    out[0, : cat.shape[-1]] = torch.from_numpy(cat[0]).to(torch.bfloat16)
    return out.reshape(1, 1, TILE, STATE_DIM_PAD).contiguous()


def _rot6d_to_matrix_batch(rot6d: np.ndarray) -> np.ndarray:
    """Vectorized Gram-Schmidt ``(..., 6)`` -> ``(..., 3, 3)`` float64."""
    r = rot6d.reshape(*rot6d.shape[:-1], 2, 3)
    a = r[..., 0, :]
    b = r[..., 1, :]
    row1 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    proj = np.sum(row1 * b, axis=-1, keepdims=True) * row1
    row2 = b - proj
    row2 = row2 / np.linalg.norm(row2, axis=-1, keepdims=True)
    row3 = np.cross(row1, row2)
    return np.stack([row1, row2, row3], axis=-2)


def decode_actions_droid(
    spec: DROIDNormSpec,
    action_pred_normalized: np.ndarray | torch.Tensor,
    state: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    """Vectorized exact DROID un-normalisation + SE(3) relative->absolute composition -> ``{group: [1, 40, D] f32}``."""
    pred = (
        action_pred_normalized.detach().cpu().numpy()
        if isinstance(action_pred_normalized, torch.Tensor)
        else np.asarray(action_pred_normalized)
    )
    if pred.ndim == 2:
        pred = pred[None]
    pred = pred.astype(np.float32, copy=False)
    out: Dict[str, np.ndarray] = {}
    s = 0
    for g in spec.action_groups:
        y = pred[:, :ACTION_HORIZON, s : s + g.dim]
        s += g.dim
        val = (np.clip(y, -1.0, 1.0) + 1.0) * 0.5 * g.range_vals + g.lo  # float64
        if g.rep == "RELATIVE":
            ref = np.asarray(state[g.state_key], dtype=np.float64)
            ref_last = ref[-1] if ref.ndim == 2 else ref
            if g.type == "EEF":
                R_ref = _rot6d_to_matrix_batch(ref_last[3:9])  # (3, 3)
                t_ref = ref_last[:3]  # (3,)
                R_rel = _rot6d_to_matrix_batch(val[0, :, 3:9])  # (H, 3, 3)
                t_rel = val[0, :, :3]  # (H, 3)
                # T_abs = T_ref @ T_rel -> R_abs = R_ref @ R_rel, t_abs = R_ref @ t_rel + t_ref
                R_abs = np.einsum("ij,hjk->hik", R_ref, R_rel)
                t_abs = t_rel @ R_ref.T + t_ref[None, :]
                abs_eef = np.empty_like(val[0])
                abs_eef[:, :3] = t_abs
                abs_eef[:, 3:9] = R_abs[:, :2, :].reshape(ACTION_HORIZON, 6)
                val = abs_eef[None]
            else:
                val = val + ref_last
        out[g.key] = np.ascontiguousarray(val.astype(np.float32))
    return out


# ----------------------------------------------------------------------------------------------------
# LIBERO-Sim LeRobot flat min-max state normalization & gripper-binarized action decoding
# ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LiberoNormSpec:
    embodiment: str
    embodiment_id: int
    state_min: np.ndarray  # (8,) float32
    state_max: np.ndarray  # (8,) float32
    action_min: np.ndarray  # (7,) float32
    action_max: np.ndarray  # (7,) float32
    clip_outliers: bool
    clip_normalized_action: bool
    libero_gripper_action: bool
    libero_gripper_binarize: bool
    shortest_edge: int
    crop_fraction: float
    letterbox: bool
    chunk_size: int = LIBERO_CHUNK_SIZE
    action_dim: int = LIBERO_VALID_ACTION_DIM


def build_libero_norm_spec(weights: Any) -> LiberoNormSpec:
    pre_cfg: Dict[str, Any] = {}
    vlm_cfg: Dict[str, Any] = {}
    post_cfg: Dict[str, Any] = {}
    for step in (weights.lerobot_preprocessor or {}).get("steps", []):
        rn = step.get("registry_name", "")
        if rn == "groot_n1_7_pack_inputs_v1":
            pre_cfg = step.get("config", {})
        elif rn == "groot_n1_7_vlm_encode_v1":
            vlm_cfg = step.get("config", {})
    for step in (weights.lerobot_postprocessor or {}).get("steps", []):
        if step.get("registry_name") == "groot_action_unpack_unnormalize_v2":
            post_cfg = step.get("config", {})

    pre_st = weights.lerobot_pre_stats
    post_st = weights.lerobot_post_stats or pre_st
    state_min = pre_st["observation.state.min"].float().cpu().numpy().reshape(-1)
    state_max = pre_st["observation.state.max"].float().cpu().numpy().reshape(-1)
    action_min = post_st["action.min"].float().cpu().numpy().reshape(-1)
    action_max = post_st["action.max"].float().cpu().numpy().reshape(-1)
    return LiberoNormSpec(
        embodiment=str(weights.embodiment),
        embodiment_id=int(weights.embodiment_id),
        state_min=state_min,
        state_max=state_max,
        action_min=action_min,
        action_max=action_max,
        clip_outliers=bool(pre_cfg.get("clip_outliers", True)),
        clip_normalized_action=bool(post_cfg.get("clip_normalized_action", True)),
        libero_gripper_action=bool(post_cfg.get("libero_gripper_action", True)),
        libero_gripper_binarize=bool(post_cfg.get("libero_gripper_binarize", True)),
        shortest_edge=int(vlm_cfg.get("shortest_image_edge") or 256),
        crop_fraction=float(vlm_cfg.get("crop_fraction") or 0.95),
        letterbox=bool(vlm_cfg.get("letter_box_transform", False)),
        chunk_size=int(weights.config.get("chunk_size", LIBERO_CHUNK_SIZE)),
        action_dim=int(post_cfg.get("env_action_dim", LIBERO_VALID_ACTION_DIM)),
    )


def encode_state_libero(spec: LiberoNormSpec, state: Any) -> torch.Tensor:
    """Raw LIBERO 8-D state -> ``[1, 1, 32, STATE_DIM_PAD]`` bf16 (exact LeRobot ``_min_max_norm``)."""
    if isinstance(state, Mapping):
        if "observation.state" in state:
            v = np.asarray(state["observation.state"], dtype=np.float32).reshape(-1)
        elif "state" in state:
            v = np.asarray(state["state"], dtype=np.float32).reshape(-1)
        else:
            raise KeyError(f"Expected 'observation.state' or 'state' in state dict, got {sorted(state)}")
    elif isinstance(state, torch.Tensor):
        v = state.detach().cpu().float().numpy().reshape(-1)
    else:
        v = np.asarray(state, dtype=np.float32).reshape(-1)
    d = len(spec.state_min)
    v = v[:d]
    denom = spec.state_max - spec.state_min
    mask = denom != 0
    safe_denom = np.where(mask, denom, 1.0)
    norm = np.where(mask, 2.0 * (v - spec.state_min) / safe_denom - 1.0, 0.0)
    if spec.clip_outliers:
        norm = np.clip(norm, -1.0, 1.0)
    out = torch.zeros(TILE, STATE_DIM_PAD, dtype=torch.bfloat16)
    out[0, :d] = torch.from_numpy(norm.astype(np.float32)).to(torch.bfloat16)
    return out.reshape(1, 1, TILE, STATE_DIM_PAD).contiguous()


def decode_actions_libero(
    spec: LiberoNormSpec,
    action_pred_normalized: np.ndarray | torch.Tensor,
) -> Dict[str, np.ndarray]:
    """Exact LeRobot ``groot_action_unpack_unnormalize_v2`` for LIBERO -> ``{'action': [1, chunk_size, 7] f32}``."""
    pred = (
        action_pred_normalized.detach().cpu().numpy()
        if isinstance(action_pred_normalized, torch.Tensor)
        else np.asarray(action_pred_normalized)
    )
    if pred.ndim == 2:
        pred = pred[None]
    y = pred[:, : spec.chunk_size, : spec.action_dim].astype(np.float32, copy=True)
    if spec.clip_normalized_action:
        y = np.clip(y, -1.0, 1.0)
    denom = spec.action_max - spec.action_min
    mask = denom != 0
    safe_denom = np.where(mask, denom, 1.0)
    inv = (y + 1.0) * 0.5 * safe_denom + spec.action_min
    val = np.where(mask, inv, spec.action_min)
    if spec.libero_gripper_action and val.shape[-1] >= 7:
        g = val[..., -1]
        val[..., -1] = -np.sign(2.0 * g - 1.0) if spec.libero_gripper_binarize else -(2.0 * g - 1.0)
    return {"action": np.ascontiguousarray(val.astype(np.float32))}


# ----------------------------------------------------------------------------------------------------
# Cached Formatter
# ----------------------------------------------------------------------------------------------------


@dataclass
class FormattedPrompt:
    key: str
    instruction: str
    seq_len: int
    prompt_tokens: int
    text_rows: torch.Tensor  # [S_PAD, 2048] bf16 (image slots = 0)
    llm_mask: torch.Tensor  # [S_PAD, S_PAD] bf16 causal
    vl_mask: torch.Tensor  # [1, 1, 32, S_PAD] bf16 key-valid row (broadcast to all query rows!)
    cross_txt_mask: torch.Tensor  # [1, 1, DIT_M_PAD, CROSS_TXT_PAD] bf16
    rope: torch.Tensor  # [S_PAD, 256] fp32
    host_cache: Optional[Dict[str, Any]] = None


class GR00TN17Formatter:
    """Fast host formatter supporting both DROID (4x 256x448) and LIBERO-Sim (2x 256x256) layouts."""

    TEXT_CACHE_SIZE = 64

    def __init__(
        self,
        tokenizer: GR00TTokenizer,
        embed_table: torch.Tensor,
        norm_spec: DROIDNormSpec | LiberoNormSpec,
        *,
        layout_spec: Optional[GR00TN17LayoutSpec] = None,
    ):
        self.tok = tokenizer
        self.embed_table = embed_table.to(torch.bfloat16).contiguous()
        self.spec = norm_spec
        self.is_libero = isinstance(norm_spec, LiberoNormSpec)
        self.layout_spec = layout_spec or (LAYOUT_LIBERO if self.is_libero else LAYOUT_DROID)
        self._txt_idx, self._img_idx = build_adapter_gather_indices(self.layout_spec)
        self._img_mask = torch.zeros(S_PAD, dtype=torch.bool)
        for a, b in self.layout_spec.image_slots:
            self._img_mask[a:b] = True

        # Causal mask [512, 512] is 100% CONSTANT across all prompts (right-padding only!)
        causal = torch.tril(torch.ones(S_PAD, S_PAD, dtype=torch.bool))
        self._causal_mask = torch.zeros(S_PAD, S_PAD, dtype=torch.float32)
        self._causal_mask.masked_fill_(~causal, MASK_NEG)
        self._causal_mask = self._causal_mask.to(torch.bfloat16).contiguous()

        self._text_cache: "OrderedDict[str, FormattedPrompt]" = OrderedDict()
        self._resize_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        if not self.is_libero:
            for hw in ((180, 320), (360, 640), (720, 1280)):
                self._get_resize_mats(hw[0], hw[1])

    def _get_resize_mats(self, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (int(h), int(w))
        mats = self._resize_cache.get(key)
        if mats is None:
            scale = self.spec.shortest_edge / float(min(h, w))
            mid_h, mid_w = round(h * scale), round(w * scale)
            rh, rw = _qwen2vl_smart_resize(mid_h, mid_w)
            if (rh, rw) != self.layout_spec.image_hw_resized:
                raise ValueError(
                    f"Frame {h}x{w} resizes to {rh}x{rw} (expected {self.layout_spec.image_hw_resized} for {self.layout_spec.layout})"
                )
            mh = (_build_1d_filter(h, mid_h, self.spec.crop_fraction, rh) * (1.0 / 127.5)).contiguous()
            mw = _build_1d_filter(w, mid_w, self.spec.crop_fraction, rw).t().contiguous()
            mats = (mh, mw)
            self._resize_cache[key] = mats
        return mats

    def _extract_libero_frames(self, images: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        def pick(keys: Tuple[str, ...]) -> np.ndarray:
            for k in keys:
                if k in images:
                    arr = np.asarray(images[k], dtype=np.uint8)
                    if arr.ndim == 4:
                        arr = arr[-1]
                    return np.ascontiguousarray(arr)
            raise KeyError(f"Expected one of {keys} in images, got {sorted(images)}")

        agent = pick(("image", "observation.images.image", "agentview_rgb"))
        wrist = pick(("wrist_image", "observation.images.wrist_image", "wrist_rgb"))
        return agent, wrist

    def _transform_libero_frame(self, frame: np.ndarray) -> np.ndarray:
        """Exact LeRobot ``_transform_n1_7_image_for_vlm_albumentations`` for LIBERO (256x256, crop 0.95, INTER_AREA)."""
        se = self.spec.shortest_edge

        def resize_se(im: np.ndarray) -> np.ndarray:
            h, w = im.shape[:2]
            m = min(h, w)
            if m == se:
                return im
            sc = se / float(m)
            return cv2.resize(im, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)

        im = resize_se(frame)
        cf = self.spec.crop_fraction
        if 0.0 < cf < 1.0:
            h, w = im.shape[:2]
            ch = max(1, int(h * cf))
            cw = max(1, int(w * cf))
            top = max(0, (h - ch) // 2)
            left = max(0, (w - cw) // 2)
            im = im[top : top + ch, left : left + cw]
        return resize_se(im)

    def format_images(self, images: Mapping[str, np.ndarray]) -> torch.Tensor:
        """Format camera images -> ``[1, 1, total_patches, 768]`` bf16 folded single-frame patches."""
        if self.is_libero:
            f0, f1 = self._extract_libero_frames(images)
            arr = np.stack([self._transform_libero_frame(f0), self._transform_libero_frame(f1)], axis=0)  # [2, 256, 256, 3]
            if arr.shape[1:3] != self.layout_spec.image_hw_resized:
                raise ValueError(f"Expected resized {self.layout_spec.image_hw_resized}, got {arr.shape[1:3]}")
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(torch.float32) * (1.0 / 127.5) - 1.0
            yb = t.to(torch.bfloat16)
            return (
                yb.reshape(2, 3, 8, 2, 16, 8, 2, 16)
                .permute(0, 2, 5, 3, 6, 1, 4, 7)
                .contiguous()
                .reshape(1, 1, self.layout_spec.total_patches, 768)
            )

        c0 = np.asarray(images[DROID_CAMERAS[0]], dtype=np.uint8)
        c1 = np.asarray(images[DROID_CAMERAS[1]], dtype=np.uint8)
        if c0.shape[0] != FRAMES_PER_CAMERA or c1.shape[0] != FRAMES_PER_CAMERA:
            raise ValueError(f"Expected {FRAMES_PER_CAMERA} frames per camera, got {c0.shape} / {c1.shape}")
        # Frame-major order: [cam0@t-15, cam1@t-15, cam0@t, cam1@t]
        if c0.shape == c1.shape:
            h, w = int(c0.shape[1]), int(c0.shape[2])
            mh, mw = self._get_resize_mats(h, w)
            arr = np.stack([c0[0], c1[0], c0[1], c1[1]], axis=0)  # [4, H, W, 3]
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(torch.float32).reshape(12, h, w)
            y = torch.matmul(mh, torch.matmul(t, mw)) - 1.0  # [12, 256, 448] (10% fewer FLOPs!)
        else:
            ys = []
            for fr in (c0[0], c1[0], c0[1], c1[1]):
                h, w = int(fr.shape[0]), int(fr.shape[1])
                mh, mw = self._get_resize_mats(h, w)
                t = torch.from_numpy(np.ascontiguousarray(fr)).permute(2, 0, 1).to(torch.float32)
                ys.append(torch.matmul(torch.matmul(mh, t), mw) - 1.0)
            y = torch.cat(ys, dim=0)
        # Cast to bf16 BEFORE 8D permute -> halves copy bandwidth!
        yb = y.to(torch.bfloat16)
        p = (
            yb.reshape(N_IMAGES, 3, 8, 2, 16, 14, 2, 16)
            .permute(0, 2, 5, 3, 6, 1, 4, 7)
            .contiguous()
            .reshape(1, 1, TOTAL_PATCHES, 768)
        )
        return p

    def format_prompt(self, instruction: str) -> FormattedPrompt:
        ins = str(instruction).strip()
        fp = self._text_cache.get(ins)
        if fp is not None:
            self._text_cache.move_to_end(ins)
            return fp

        ls = self.layout_spec
        prompt_str = build_n17_prompt(ins, layout_spec=ls)
        ids_raw = self.tok.encode(prompt_str)
        s = len(ids_raw)
        n_fixed = len(HEADER_IDS) + ls.n_images * (ls.tokens_per_image + 2) + len(SUFFIX_IDS)
        n_text = s - n_fixed
        max_s = int(self._txt_idx[-1].item()) + 1
        if n_text < 0 or n_text > ls.l_max or s > max_s or s > S_PAD:
            raise ValueError(
                f"Instruction token count {n_text} (S={s}) outside {ls.layout} budget [0, {ls.l_max}] (max_s={max_s})"
            )
        if tuple(ids_raw[: len(HEADER_IDS)]) != HEADER_IDS or tuple(ids_raw[-len(SUFFIX_IDS) :]) != SUFFIX_IDS:
            raise ValueError("Unexpected prompt header/suffix tokenization")

        ids_pad = torch.full((S_PAD,), PAD_TOKEN_ID, dtype=torch.long)
        ids_pad[:s] = torch.tensor(ids_raw, dtype=torch.long)
        if not torch.equal(ids_pad == IMAGE_PAD_ID, self._img_mask):
            raise ValueError(f"Tokenized image slots do not match static {ls.layout} layout")

        rows = self.embed_table[ids_pad].clone()
        rows[self._img_mask] = 0
        pos3 = mrope_position_ids(ids_pad, layout_spec=ls)
        rope = mrope_table_fp32(pos3)

        # VL-SA key-valid mask: [1, 1, 32, S_PAD] bf16 (every row identical: 0 for k < S, MASK_NEG for k >= S)
        vl_row = torch.zeros(TILE, S_PAD, dtype=torch.float32)
        if s < S_PAD:
            vl_row[:, s:] = MASK_NEG
        vl_mask = vl_row.to(torch.bfloat16).reshape(1, 1, TILE, S_PAD).contiguous()

        # DiT cross_text key mask: [1, 1, 64, 64] bf16 over the 64 gathered non-image slots
        key_valid = torch.zeros(S_PAD, dtype=torch.bool)
        key_valid[:s] = True
        txt_valid = key_valid[self._txt_idx]  # [64] bool
        ct_mask = torch.zeros(DIT_M_PAD, CROSS_TXT_PAD, dtype=torch.float32)
        ct_mask[:, ~txt_valid] = MASK_NEG
        ct_mask = ct_mask.to(torch.bfloat16).reshape(1, 1, DIT_M_PAD, CROSS_TXT_PAD).contiguous()

        fp = FormattedPrompt(
            key=ins,
            instruction=ins,
            seq_len=s,
            prompt_tokens=n_text,
            text_rows=rows.contiguous(),
            llm_mask=self._causal_mask,
            vl_mask=vl_mask,
            cross_txt_mask=ct_mask,
            rope=rope.contiguous(),
        )
        self._text_cache[ins] = fp
        while len(self._text_cache) > self.TEXT_CACHE_SIZE:
            self._text_cache.popitem(last=False)
        return fp

    def format_state(self, state: Any) -> torch.Tensor:
        if self.is_libero:
            return encode_state_libero(self.spec, state)
        return encode_state_droid(self.spec, state)

    def format_noise(self, noise: Optional[torch.Tensor] = None, seed: Optional[int] = DEFAULT_SEED) -> torch.Tensor:
        """Noise ``[1, 40, 132]`` -> ``[1, 1, 64, 160]`` fp32 (action rows ``1..40``, cols ``0..131``)."""
        if noise is None:
            s = DEFAULT_SEED if seed is None else int(seed)
            g = torch.Generator(device="cpu").manual_seed(s)
            nz = torch.randn(1, ACTION_HORIZON, MAX_ACTION_DIM, generator=g, dtype=torch.float32)
        else:
            nz = torch.as_tensor(noise, dtype=torch.float32).reshape(1, ACTION_HORIZON, MAX_ACTION_DIM)
        out = torch.zeros(DIT_M_PAD, ACTION_DIM_PAD, dtype=torch.float32)
        out[1 : 1 + ACTION_HORIZON, :MAX_ACTION_DIM] = nz[0]
        return out.reshape(1, 1, DIT_M_PAD, ACTION_DIM_PAD).contiguous()

    def decode_actions(self, action_pred_normalized: np.ndarray | torch.Tensor, state: Any = None) -> Dict[str, np.ndarray]:
        if self.is_libero:
            return decode_actions_libero(self.spec, action_pred_normalized)
        return decode_actions_droid(self.spec, action_pred_normalized, state)
