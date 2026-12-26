"""X-VLA architecture constants, compiled presets, and exact LeRobot / LIBERO pre/post-processing.

Strict zero-UMD at import time: this module never imports ``ttnn``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import CompiledPreset, TILE

# ----------------------------------------------------------------------------- Model constants
IMG_SIZE = 224
DAVIT_DEPTHS = (1, 1, 9, 1)
DAVIT_DIMS = (256, 512, 1024, 2048)
DAVIT_HEADS = (8, 16, 32, 64)
DAVIT_GROUPS = (8, 16, 32, 64)
DAVIT_HW = (56, 28, 14, 7)
DAVIT_WIN_SIZE = 12
DAVIT_WIN_TOKENS = 144  # 12 * 12 -> 5 tile rows (160)
DAVIT_WIN_T = 5
TOKENS_PER_VIEW = 50  # 1 spatial mean + 49 spatial tokens -> 2 tile rows (64)
VIEW_T = 2

# BART Encoder (Florence-2 language encoder)
BART_L = 12
BART_D = 1024
BART_DT = 32
BART_H = 16
BART_HD = 64
BART_HDT = 2
BART_FF = 4096
BART_FFT = 128
BART_POS_OFFSET = 2
BART_LN_EPS = 1e-5

# SoftPromptedTransformer (24-block flow-matching action head)
SPT_L = 24
SPT_D = 1024
SPT_DT = 32
SPT_H = 16
SPT_HD = 64
SPT_HDT = 2
SPT_FF = 4096
SPT_FFT = 128
SPT_LN_EPS = 1e-5
NUM_DOMAINS = 30
LEN_SOFT_PROMPTS = 32
DIM_TIME = 32
DIM_ACTION = 20
DIM_PROPRIO = 20
CHUNK_SIZE = 30
EE6D_GRIPPER_IDX = (9, 19)

MAX_NUM_STEPS = 16
MASK_NEG = -1.0e9
SUPPORTED_PROMPT_BUCKETS = (32, 50, 64)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# XVLA LIBERO controller frame rotation (exact copy of lerobot.policies.xvla.processor_xvla._EEF_TO_CONTROLLER)
EEF_TO_CONTROLLER = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class XVLACompiledPreset(CompiledPreset):
    """Compiled geometry for one ``(num_cameras, num_views, prompt_bucket)`` X-VLA trace."""

    num_views: int = 4  # lerobot/xvla-libero: 2 real cams + 2 zero-masked empty views -> 150 aux tokens
    bart_img_t: int = 2  # 50 valid + 14 masked
    bart_txt_t: int = 2  # ceil(prompt_bucket / 32)
    spt_mt: int = 11  # total tile rows in SoftPromptedTransformer

    @property
    def bart_mt(self) -> int:
        return self.bart_img_t + self.bart_txt_t

    @property
    def spt_ctx_mt(self) -> int:
        return self.spt_mt - 1


def compute_spt_layout(num_cameras: int, num_views: int, prompt_bucket: int) -> Dict[str, int]:
    """Tile-aligned bidirectional token layout with ZERO cross-tile boundary splits!

    Row layout in SoftPromptedTransformer (all full bidirectional attention -> permutation equivariant):
      - Tile row 0                    : action tokens [0..29] (30 valid, 2 masked)
      - Tile rows [1 .. 2]            : vlm_img0 [0..49] + spt_pos[30..79] (50 valid, 14 masked)
      - Tile rows [3 .. 3+txt_t-1]    : vlm_txt  [0..L-1] + spt_pos[80..80+L-1]
      - Dynamic aux views (cams 1..num_cameras-1):
          For each real aux cam c in 1..num_cameras-1: 2 tile rows (50 valid + optionally up to 14 empty aux!)
      - Constant tail (remaining empty aux views + 32 soft_prompts): ceil(n_const / 32) tile rows!
    """
    assert num_cameras >= 1 and num_views >= num_cameras
    txt_t = (prompt_bucket + TILE - 1) // TILE
    n_aux_real = num_cameras - 1
    n_aux_empty = num_views - num_cameras  # e.g. 4 - 2 = 2 empty views (100 tokens) for xvla-libero

    # If we have at least one real aux camera AND at least one empty aux view, the 14 zero-padded rows
    # (50..63) of the last real aux camera naturally produce aux_visual_proj(0) = b_aux, so they hold
    # the first 14 empty-aux tokens for FREE!
    empty_tokens_total = n_aux_empty * TOKENS_PER_VIEW
    folded_empty = min(14, empty_tokens_total) if (n_aux_real > 0 and empty_tokens_total > 0) else 0
    rem_empty = empty_tokens_total - folded_empty
    const_tokens = rem_empty + LEN_SOFT_PROMPTS
    const_t = (const_tokens + TILE - 1) // TILE

    dyn_aux_t = n_aux_real * VIEW_T
    bart_mt = VIEW_T + txt_t
    spt_mt = 1 + bart_mt + dyn_aux_t + const_t
    return {
        "txt_t": txt_t,
        "bart_mt": bart_mt,
        "n_aux_real": n_aux_real,
        "n_aux_empty": n_aux_empty,
        "folded_empty": folded_empty,
        "rem_empty": rem_empty,
        "const_tokens": const_tokens,
        "const_t": const_t,
        "dyn_aux_t": dyn_aux_t,
        "spt_mt": spt_mt,
    }


def make_preset(
    *,
    num_cameras: int = 2,
    num_views: int = 4,
    prompt_bucket: int = 50,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> XVLACompiledPreset:
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"Unsupported prompt_bucket={prompt_bucket} (expected in {SUPPORTED_PROMPT_BUCKETS})")
    lay = compute_spt_layout(num_cameras, num_views, prompt_bucket)
    return XVLACompiledPreset(
        name=f"c{num_cameras}_v{num_views}_l{prompt_bucket}",
        grid_x=grid_x,
        grid_y=grid_y,
        num_cameras=num_cameras,
        prompt_bucket=prompt_bucket,
        action_row_bucket=TILE,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        num_views=num_views,
        bart_img_t=VIEW_T,
        bart_txt_t=lay["txt_t"],
        spt_mt=lay["spt_mt"],
    )


def timestep_embedding(t: float, dim: int = DIM_TIME, max_period: int = 100) -> torch.Tensor:
    """Exact sinusoidal timestep embedding matching ``soft_transformer.timestep_embedding``."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half)
    args = float(t) * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros(1, dtype=torch.float32)], dim=-1)
    return emb


def preprocess_image_tensor(
    img: np.ndarray | torch.Tensor,
    *,
    flip_180: bool = False,
    already_normalized: bool = False,
) -> torch.Tensor:
    """Convert uint8/float RGB image -> ImageNet-normalized ``[1, 3, 224, 224]`` float32 (exact LeRobot order)."""
    if isinstance(img, np.ndarray):
        arr = np.ascontiguousarray(img[::-1, ::-1]) if flip_180 else np.ascontiguousarray(img)
        t = torch.from_numpy(arr)
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).contiguous()
        t = t.unsqueeze(0).to(torch.float32)
    else:
        t = img.detach().to(torch.float32)
        if t.ndim == 3:
            if t.shape[-1] == 3 and t.shape[0] != 3:
                t = t.permute(2, 0, 1).contiguous()
            t = t.unsqueeze(0)
        if flip_180:
            t = torch.flip(t, dims=[2, 3])

    if not already_normalized:
        if float(t.max()) > 1.0:
            t = t / 255.0
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        t = (t - mean) / std

    # Exact lerobot resize_with_pad (left/top pad with 0.0 after bilinear resize)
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
    return t.contiguous()


def image_to_conv0_im2col_row_aligned(img_1_3_224_224: torch.Tensor) -> torch.Tensor:
    """Host im2col for DaViT ``convs[0]`` (7x7 stride-4 pad-3) directly into Row-Aligned TILE_LAYOUT!

    Input : ``[1, 3, 224, 224]`` float32 (ImageNet normalized)
    Output: ``[56 * 64, 160]`` bfloat16 where row block ``y`` (64 rows = 2 tiles) holds ``ox = 0..55``
            in rows ``0..55`` and exact zeros in rows ``56..63``, and cols ``0..146`` hold the flattened
            ``[3, 7, 7]`` patch (exact match to ``nn.Conv2d(3, 256, 7, 4, 3)``), cols ``147..159`` zero!
    """
    # F.unfold produces [1, 3*7*7=147, 56*56]
    cols = F.unfold(img_1_3_224_224, kernel_size=7, padding=3, stride=4)  # [1, 147, 3136]
    cols = cols[0].transpose(0, 1).reshape(56, 56, 147)  # [H=56, W=56, 147]
    out = torch.zeros(56, 64, 160, dtype=torch.bfloat16)
    out[:, :56, :147] = cols.to(torch.bfloat16)
    return out.reshape(56 * 64, 160).contiguous()


def _rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Exact Rodrigues' rotation formula (matches scipy.spatial.transform.Rotation.from_rotvec to ~1e-15)."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + k + 0.5 * (k @ k)
    u = v / theta
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def libero_state8_to_xvla_proprio20(state8: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert canonical 8-D LIBERO state ``[eef_pos(3), rotvec(3), grip(2)]`` -> 20-D XVLA proprio."""
    s = np.asarray(state8, dtype=np.float64).reshape(-1)
    if s.shape[0] == 9:
        out = torch.zeros(DIM_PROPRIO, dtype=torch.float32)
        out[:9] = torch.from_numpy(s.astype(np.float32))
        out[list(EE6D_GRIPPER_IDX)] = 0.0
        return out
    if s.shape[0] == 20:
        out = torch.from_numpy(s.astype(np.float32)).clone()
        out[list(EE6D_GRIPPER_IDX)] = 0.0
        return out
    if s.shape[0] != 8:
        out = torch.zeros(DIM_PROPRIO, dtype=torch.float32)
        n = min(DIM_PROPRIO, s.shape[0])
        out[:n] = torch.from_numpy(s[:n].astype(np.float32))
        out[list(EE6D_GRIPPER_IDX)] = 0.0
        return out

    rot_mat = _rotvec_to_matrix(s[3:6]) @ EEF_TO_CONTROLLER
    rot6d = np.concatenate([rot_mat[:3, 0], rot_mat[:3, 1]], axis=-1).astype(np.float32)
    out = torch.zeros(DIM_PROPRIO, dtype=torch.float32)
    out[:3] = torch.from_numpy(s[:3].astype(np.float32))
    out[3:9] = torch.from_numpy(rot6d)
    out[list(EE6D_GRIPPER_IDX)] = 0.0
    return out


def _mat2quat(rmat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to (x, y, z, w) float quaternion (exact match to lerobot.policies.xvla.utils)."""
    mat = np.asarray(rmat).astype(np.float32)[:3, :3]
    m00, m01, m02 = mat[0, 0], mat[0, 1], mat[0, 2]
    m10, m11, m12 = mat[1, 0], mat[1, 1], mat[1, 2]
    m20, m21, m22 = mat[2, 0], mat[2, 1], mat[2, 2]
    k = np.array(
        [
            [m00 - m11 - m22, np.float32(0.0), np.float32(0.0), np.float32(0.0)],
            [m01 + m10, m11 - m00 - m22, np.float32(0.0), np.float32(0.0)],
            [m02 + m20, m12 + m21, m22 - m00 - m11, np.float32(0.0)],
            [m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22],
        ]
    )
    k /= 3.0
    w, v = np.linalg.eigh(k)
    q1 = v[[3, 0, 1, 2], np.argmax(w)]
    if q1[0] < 0.0:
        np.negative(q1, q1)
    return q1[[1, 2, 3, 0]]


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert (x, y, z, w) quaternion to (ax, ay, az) axis-angle (exact match to lerobot.policies.xvla.utils)."""
    q = np.array(quat, dtype=np.float64, copy=True)
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(max(0.0, 1.0 - float(q[3]) * float(q[3])))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(float(q[3]))) / den


def _rotate6d_to_axis_angle(r6d: np.ndarray) -> np.ndarray:
    """Self-contained 6D rotation -> axis-angle (exact match to lerobot.policies.xvla.utils.rotate6d_to_axis_angle)."""
    r6d = np.asarray(r6d, dtype=np.float64)
    squeeze = r6d.ndim == 1
    if squeeze:
        r6d = r6d[None, ...]
    a1 = r6d[:, 0:3]
    a2 = r6d[:, 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-6)
    b2_orth = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2_orth / (np.linalg.norm(b2_orth, axis=-1, keepdims=True) + 1e-6)
    b3 = np.cross(b1, b2, axis=-1)
    rmats = np.stack([b1, b2, b3], axis=-1)
    out = np.stack([_quat2axisangle(_mat2quat(rmats[i])) for i in range(rmats.shape[0])], axis=0)
    return out[0] if squeeze else out


def ee6d_to_libero_action7(actions_20d: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert postprocessed 20-D EE6D actions (sigmoid already applied to grip) -> 7-D LIBERO absolute actions."""
    arr = actions_20d.detach().cpu().float().numpy() if isinstance(actions_20d, torch.Tensor) else np.asarray(actions_20d, dtype=np.float32)
    target_eef = arr[:, :3]
    target_axis = _rotate6d_to_axis_angle(arr[:, 3:9])
    grip = np.where(arr[:, 9:10] > 0.5, 1.0, -1.0)
    return np.concatenate([target_eef, target_axis, grip], axis=-1).astype(np.float32)


def build_bart_attn_mask(prompt_bucket: int) -> torch.Tensor:
    """Build ``[TILE, bart_mt * TILE]`` additive attention mask for BART encoder (0 valid, -1e9 masked)."""
    txt_t = (prompt_bucket + TILE - 1) // TILE
    mt = VIEW_T + txt_t
    mask_1d = torch.full((mt * TILE,), MASK_NEG, dtype=torch.float32)
    mask_1d[:TOKENS_PER_VIEW] = 0.0
    mask_1d[VIEW_T * TILE : VIEW_T * TILE + prompt_bucket] = 0.0
    return mask_1d.unsqueeze(0).expand(TILE, -1).contiguous()


def build_spt_attn_mask(num_cameras: int, num_views: int, prompt_bucket: int) -> torch.Tensor:
    """Build ``[TILE, spt_mt * TILE]`` additive attention mask for SoftPromptedTransformer."""
    lay = compute_spt_layout(num_cameras, num_views, prompt_bucket)
    mt = lay["spt_mt"]
    mask_1d = torch.full((mt * TILE,), MASK_NEG, dtype=torch.float32)

    # Row 0: action (30 valid)
    mask_1d[0:CHUNK_SIZE] = 0.0
    cur = TILE
    # vlm_img0 (50 valid in 2 tile rows)
    mask_1d[cur : cur + TOKENS_PER_VIEW] = 0.0
    cur += VIEW_T * TILE
    # vlm_txt (prompt_bucket valid in txt_t tile rows)
    mask_1d[cur : cur + prompt_bucket] = 0.0
    cur += lay["txt_t"] * TILE
    # Real aux cameras
    n_aux_real = lay["n_aux_real"]
    for c in range(n_aux_real):
        valid_c = TOKENS_PER_VIEW + (lay["folded_empty"] if c == n_aux_real - 1 else 0)
        mask_1d[cur : cur + valid_c] = 0.0
        cur += VIEW_T * TILE
    # Constant tail (rem_empty + soft_prompts)
    mask_1d[cur : cur + lay["const_tokens"]] = 0.0
    return mask_1d.unsqueeze(0).expand(TILE, -1).contiguous()


class XVLATokenizerHelper:
    """Lazy BART tokenizer helper (zero UMD, caches tokenized prompts)."""

    def __init__(self, tokenizer_name: str = "facebook/bart-large") -> None:
        self.tokenizer_name = tokenizer_name
        self._tok = None
        self._cache: Dict[Tuple[int, str], List[int]] = {}

    def _ensure(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            candidates = []
            env_dir = os.environ.get("XVLA_TOKENIZER_DIR")
            if env_dir:
                candidates.append(env_dir)
            local_dir = Path(__file__).resolve().parent / "assets" / "bart-large-tokenizer"
            if local_dir.is_dir() and (local_dir / "tokenizer.json").is_file():
                candidates.append(str(local_dir))
            for cand in candidates:
                if Path(cand).is_dir():
                    self._tok = AutoTokenizer.from_pretrained(cand, local_files_only=True)
                    return self._tok
            try:
                self._tok = AutoTokenizer.from_pretrained(self.tokenizer_name, local_files_only=True)
            except Exception:
                self._tok = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tok

    def tokenize(self, instruction: str, max_length: int) -> List[int]:
        key = (int(max_length), str(instruction))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        tok = self._ensure()
        enc = tok(
            str(instruction),
            max_length=int(max_length),
            padding="max_length",
            truncation=True,
            return_tensors=None,
        )
        ids = [int(x) for x in enc["input_ids"]]
        self._cache[key] = ids
        return ids
