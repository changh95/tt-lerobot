"""G0.5 architecture constants, Compiled vs Runtime presets, and exact LeRobot preprocessing.

Matches ``lerobot/g05_libero`` (and ``lerobot/g05_base``) bit-for-bit:
  - Vision: 24L Qwen3.5 Vision Tower (`256x256`, `patch=16`, `temporal_patch=2`, `merge=2`,
    `256` patches/cam -> `64` merged tokens/cam, `hidden=1024`, `16` heads, `head_dim=64`,
    `MLP=4096`, `gelu_pytorch_tanh`, 2D axial RoPE) + PatchMerger (`LN(1024) -> 4096 -> GELU -> 2048`).
  - Prefix: 24L Hybrid Qwen3.5 VLM (`hidden=2048`, `MLP=6144`, `RMSNorm eps=1e-6`):
      * 18 `linear_attention` layers (`G05GatedDeltaNet`, `H=16`, `HD=128`, `conv_k=4`, `chunk=32`)
      * 6 `full_attention` layers at `{3, 7, 11, 15, 19, 23}` (`H_Q=8`, `H_KV=2`, `HD=256`, Q-gate,
        QK-norm, partial M-RoPE `rotary_dim=64`, `theta=1e7`, `mrope_section=[11, 11, 10]`).
  - Expert: 24L Flow Action Expert (`chunk_size=32`, `hidden=1024`, `MLP=4096`, `H_Q=8`, `H_KV=2`,
    `HD=256`, AdaRMS `PiGemmaRMSNorm`, Q-gate, QK-norm, partial RoPE `rotary_dim=64`, cross-KV on
    layers `{3, 7, 11, 15, 19, 23}` and self-only on the other 18 layers, `policy_action_dim=20`,
    `raw_action_dim=7`, LIBERO slots `(10, 11, 12, 13, 14, 15, 19)`, runtime `N` Euler steps `1..16`).
"""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as tvf

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, TILE

# ------------------------------------------------------------------ exact model constants
IMG_SIZE = 256
PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
SPATIAL_MERGE_SIZE = 2
GRID_SIDE = IMG_SIZE // PATCH_SIZE  # 16
PATCHES_PER_CAM = GRID_SIDE * GRID_SIDE  # 256 (8 row tiles)
PATCH_IN_DIM = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE  # 1536 (48 col tiles)
TOKENS_PER_CAM = (GRID_SIDE // SPATIAL_MERGE_SIZE) ** 2  # 64 (2 row tiles)

# Stage 1: Vision Tower (24L) + PatchMerger
V_PATCH_KT = PATCH_IN_DIM // TILE  # 48
V_CAM_MT = PATCHES_PER_CAM // TILE  # 8 row tiles per camera
V_HIDDEN = 1024
V_D = V_HIDDEN // TILE  # 32
V_HEADS = 16
V_HD_DIM = 64
V_HD = V_HD_DIM // TILE  # 2
V_NQKV = 3 * V_D  # 96 (48 pairs: Q 0..15, K 16..31, V 32..47)
V_I = 4096 // TILE  # 128
V_L = 24
V_LN_EPS = 1e-6
V_SHUF_CAM_MT = TOKENS_PER_CAM // TILE  # 2 row tiles per camera
V_SHUF_K = 4 * V_D  # 128 (4096)
V_OUT_DIM = 2048
V_OUT_D = V_OUT_DIM // TILE  # 64

# Stage 2: Hybrid Qwen3.5 VLM (24L: 18 GatedDeltaNet + 6 FullAttention)
P_HIDDEN = 2048
P_D = P_HIDDEN // TILE  # 64
P_I = 6144 // TILE  # 192
P_L = 24
P_RMS_EPS = 1e-6
P_FULL_LAYERS = (3, 7, 11, 15, 19, 23)
P_N_FULL = len(P_FULL_LAYERS)  # 6
P_FULL_MAP = {l: idx for idx, l in enumerate(P_FULL_LAYERS)}
P_HQ = 8
P_HKV = 2
P_GQA = P_HQ // P_HKV  # 4
P_HD_DIM = 256
P_HD = P_HD_DIM // TILE  # 8
P_NQ = P_HQ * P_HD  # 64
P_NKV = P_HKV * P_HD  # 16
P_FQKV_N = 2 * P_NQ + 2 * P_NKV  # 160 tiles ([Q(64)|Gate(64)|K(16)|V(16)])
P_ROPE_DIM = 64  # partial_rotary_factor = 0.25 * 256
P_ROPE_T = P_ROPE_DIM // TILE  # 2
P_ROPE_THETA = 10_000_000.0
P_MROPE_SECTION = (11, 11, 10)

# GatedDeltaNet constants
GDN_H = 16
GDN_HD_DIM = 128
GDN_HD = GDN_HD_DIM // TILE  # 4
GDN_DIM = GDN_H * GDN_HD_DIM  # 2048
GDN_DT = GDN_DIM // TILE  # 64
GDN_QKV_DT = 3 * GDN_DT  # 192 (6144)
GDN_IN_DT = 4 * GDN_DT  # 256 (QKV(192) + Z(64) = 8192 = 128 pairs)
GDN_CONV_K = 4
GDN_L2_EPS = 1e-6
GDN_Q_SCALE = 1.0 / math.sqrt(float(GDN_HD_DIM))
GDN_NORM_EPS = 1e-6

# Proprio embedder
PROPRIO_DIM = 20
PROPRIO_LN_EPS = 1e-5

# Stage 3: Flow Action Expert (24L)
E_HIDDEN = 1024
E_D = E_HIDDEN // TILE  # 32
E_I = 4096 // TILE  # 128
E_L = 24
E_RMS_EPS = 1e-6
E_HQ = 8
E_HKV = 2
E_GQA = E_HQ // E_HKV  # 4
E_HD_DIM = 256
E_HD = E_HD_DIM // TILE  # 8
E_NQ = E_HQ * E_HD  # 64
E_NKV = E_HKV * E_HD  # 16
E_QKV_N = 2 * E_NQ + 2 * E_NKV  # 160 tiles ([Q(64)|Gate(64)|K(16)|V(16)] = 80 pairs)
E_ROPE_DIM = 64
E_ROPE_T = E_ROPE_DIM // TILE  # 2
E_Q_SCALE = 1.0 / math.sqrt(float(E_HD_DIM))  # 0.0625
E_ADA_VECS_PER_STEP = 24 * 6 + 2  # 146 vectors: per layer (s1,b1,g1,s2,b2,g2) + final (sf,bf)

CHUNK_SIZE = 32
N_ACTION_STEPS = 10
POLICY_ACTION_DIM = 20
POLICY_STATE_DIM = 20
RAW_ACTION_DIM = 7
RAW_STATE_DIM = 7
LIBERO_SLOTS = (10, 11, 12, 13, 14, 15, 19)

# Prompt buckets = non-image token budget (P = num_cameras * 64 + prompt_bucket):
#   num_cameras=2 -> P in {192 (PT=6), 224 (PT=7), 256 (PT=8)}
SUPPORTED_PROMPT_BUCKETS = (64, 96, 128)
SUPPORTED_ACTION_BUCKETS = (32,)
MAX_NUM_STEPS = 16

# Token source flag bits for Stage 2 on-device embedding gather:
TOK_FLAG_VISION = 0x8000_0000
TOK_FLAG_PROPRIO = 0x4000_0000
TOK_FLAG_PAD = 0x2000_0000


@dataclass(frozen=True)
class G05CompiledPreset(CompiledPreset):
    """Static hardware/kernel geometry baked into persistent ``ttnn.generic_op`` binaries."""

    @property
    def prefix_len(self) -> int:
        """Total prefix tokens P = num_cameras * 64 + prompt_bucket."""
        return self.num_cameras * TOKENS_PER_CAM + self.prompt_bucket

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def rt(self) -> int:
        return self.action_row_bucket // TILE


def make_preset(
    *,
    num_cameras: int = 2,
    prompt_bucket: int = 64,
    action_row_bucket: int = 32,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 3,
    att_fidelity: int = 3,
) -> G05CompiledPreset:
    if num_cameras not in (1, 2, 3):
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 1..3)")
    if prompt_bucket not in SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(f"prompt_bucket={prompt_bucket} not in {SUPPORTED_PROMPT_BUCKETS}")
    if action_row_bucket not in SUPPORTED_ACTION_BUCKETS:
        raise ValueError(f"action_row_bucket={action_row_bucket} not in {SUPPORTED_ACTION_BUCKETS}")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    return G05CompiledPreset(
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
class G05RuntimeRequest(RuntimeRequest):
    """Dynamic per-call / per-boot values passed via runtime_args and fixed-address device buffers."""

    num_steps: int = 10
    dt: float = -0.1
    prompt_bucket: int = 64
    seed: Optional[int] = 0
    chunk_size: int = CHUNK_SIZE


# ------------------------------------------------------------------ exact image patchify & RoPE helpers
def preprocess_image_to_patches(img_rgb_u8_or_f32: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Exact match to ``G05ImageTransformStep`` + ``G05NativeBackend._patchify``.

    Returns ``[256, 1536]`` float32 patches in exact 2x2 spatial-merge block order.
    """
    if isinstance(img_rgb_u8_or_f32, np.ndarray):
        arr = (
            np.array(img_rgb_u8_or_f32, copy=True)
            if not img_rgb_u8_or_f32.flags.writeable
            else np.ascontiguousarray(img_rgb_u8_or_f32)
        )
        if arr.ndim == 3 and arr.shape[-1] == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(arr).unsqueeze(0)
        else:
            raise ValueError(f"Unexpected image shape {arr.shape}")
    else:
        t = img_rgb_u8_or_f32
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.ndim == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)

    was_fp = torch.is_floating_point(t)
    if tuple(t.shape[-2:]) != (IMG_SIZE, IMG_SIZE):
        t = tvf.resize(t, [IMG_SIZE, IMG_SIZE])
    t = t.float()
    if not was_fp:
        t = t / 255.0
    elif t.max() > 1.5:
        t = t / 255.0
    # mean=0.5, std=0.5 -> [-1, 1]
    t = (t - 0.5) / 0.5

    # EXACT G05NativeBackend._patchify layout (do NOT alter transpose/reshape order!)
    # t: [1, C=3, 256, 256] -> expand temporal_patch_size=2 -> [1, 3, 2, 256, 256]
    # then reshape(1, 2, 3, 8, 2, 16, 8, 2, 16).permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(256, 1536)
    gh = IMG_SIZE // PATCH_SIZE  # 16
    gw = IMG_SIZE // PATCH_SIZE  # 16
    m = SPATIAL_MERGE_SIZE  # 2
    temporal = t.unsqueeze(2).expand(-1, -1, TEMPORAL_PATCH_SIZE, -1, -1)
    patches = (
        temporal.reshape(1, TEMPORAL_PATCH_SIZE, 3, gh // m, m, PATCH_SIZE, gw // m, m, PATCH_SIZE)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(PATCHES_PER_CAM, PATCH_IN_DIM)
        .contiguous()
    )
    return patches


def build_vision_axial_rope_cos_sin_signed() -> Tuple[torch.Tensor, torch.Tensor]:
    """Build constant ``(cos, sin_signed)`` of shape ``[256, 64]`` fp32 for Qwen3.5 Vision 2D axial RoPE."""
    from transformers.vision_utils import get_vision_position_ids

    grid = torch.tensor([[1, GRID_SIDE, GRID_SIDE]], dtype=torch.long)
    pos_ids = get_vision_position_ids(grid, SPATIAL_MERGE_SIZE)  # [256, 2] (h, w)
    spatial_dim = V_HD_DIM // 2  # 32
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))  # [16]
    freqs = pos_ids[..., None].float() * inv_freq  # [256, 2, 16]
    freq_hw = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)  # [256, 32]
    c = freq_hw.cos()
    s = freq_hw.sin()
    cos_full = torch.cat([c, c], dim=-1)  # [256, 64]
    sin_signed = torch.cat([-s, s], dim=-1)  # [256, 64]
    return cos_full.contiguous(), sin_signed.contiguous()


def build_text_mrope_cos_sin_signed(positions_3_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin_signed)`` of shape ``[L, 64]`` fp32 matching ``Qwen3_5TextRotaryEmbedding``."""
    # positions_3_l: [3, L]
    inv_freq = 1.0 / (
        P_ROPE_THETA ** (torch.arange(0, P_ROPE_DIM, 2, dtype=torch.float32) / float(P_ROPE_DIM))
    )  # [32]
    freqs = positions_3_l[..., None].float() * inv_freq  # [3, L, 32]
    cos_raw = freqs.cos()
    sin_raw = freqs.sin()

    def _recomp(f: torch.Tensor) -> torch.Tensor:
        out = f[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = P_MROPE_SECTION[dim] * 3
            idx = slice(offset, length, 3)
            out[..., idx] = f[dim, ..., idx]
        return out

    c = _recomp(cos_raw)  # [L, 32]
    s = _recomp(sin_raw)  # [L, 32]
    cos_full = torch.cat([c, c], dim=-1)  # [L, 64]
    sin_signed = torch.cat([-s, s], dim=-1)  # [L, 64]
    return cos_full.contiguous(), sin_signed.contiguous()


def compute_mrope_positions(
    token_types: Sequence[int],
    *,
    num_cameras: int = 2,
    pad_to: int = 192,
) -> Tuple[torch.Tensor, int]:
    """Exact match to ``G05NativeBackend._mrope_positions`` for right-padded sequence of length ``pad_to``.

    Returns ``(positions [3, pad_to] int64, max_valid_pos int)``.
    """
    positions = torch.zeros(3, pad_to, dtype=torch.long)
    grid_h = GRID_SIDE // SPATIAL_MERGE_SIZE  # 8
    grid_w = GRID_SIDE // SPATIAL_MERGE_SIZE  # 8
    cursor = 0
    for token_type, entries in itertools.groupby(enumerate(token_types), key=lambda item: item[1]):
        run = list(entries)
        start, stop = run[0][0], run[-1][0] + 1
        tt = int(token_type)
        if tt == 0:  # PADDING
            continue
        length = stop - start
        if tt == 1:  # IMAGE
            height = torch.arange(grid_h).repeat_interleave(grid_w)[:length] + cursor
            width = torch.arange(grid_w).repeat(grid_h)[:length] + cursor
            positions[0, start:stop] = cursor
            positions[1, start:stop] = height
            positions[2, start:stop] = width
            cursor += max(grid_h, grid_w)
        else:
            text_pos = torch.arange(length, dtype=torch.long) + cursor
            positions[:, start:stop] = text_pos
            cursor = int(text_pos[-1]) + 1
    valid_len = sum(1 for t in token_types if int(t) != 0)
    max_pos = int(positions[:, :valid_len].amax().item()) if valid_len > 0 else 0
    return positions, max_pos


def encode_flow_timestep(t_val: float, hidden_size: int = E_HIDDEN) -> torch.Tensor:
    """Exact match to ``G05ActionExpert.encode_time`` sinusoidal phase before time_mlp."""
    half = hidden_size // 2
    fraction = torch.linspace(0.0, 1.0, half, dtype=torch.float32)
    periods = 4e-3 * (4.0 / 4e-3) ** fraction
    phase = float(t_val) * (2.0 * math.pi / periods)
    return torch.cat((phase.sin(), phase.cos()), dim=-1).to(torch.float32)


def make_libero_dim_valid_mask() -> torch.Tensor:
    """``[32, 32]`` fp32 tile with 1.0 on active LIBERO slots ``(10..15, 19)``, 0.0 elsewhere."""
    m = torch.zeros(TILE, TILE, dtype=torch.float32)
    for s in LIBERO_SLOTS:
        m[:, s] = 1.0
    return m


# ------------------------------------------------------------------ standalone G0.5 tokenizer fallback (zero lerobot dep)
class _G05TokenType:
    PADDING = 0
    IMAGE = 1
    PROPRIO = 2
    ACTION = 3
    TEXT = 4
    COT = 5
    PRED_TEXT = 6


@dataclass
class _G05Segment:
    kind: str
    content: str = ""
    sample_key: str = ""
    processor: str = ""
    masked: bool = False
    max_tokens: Optional[int] = None


def _g05_codec_parts(at_config: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    parts = [key for key, width in at_config["parts_meta"].items() if width is not None]
    patterns = tuple(at_config.get("rule_based_key_patterns") or ())
    rule_parts = [key for key in parts if any(pattern in key for pattern in patterns)]
    neural_parts = [key for key in parts if key not in rule_parts]
    levels = int(at_config["model_arch"]["n_codebooks"])
    markers = [f"<{part}_{level}>" for level in range(levels) for part in neural_parts]
    return neural_parts, rule_parts, markers + [f"<{part}>" for part in rule_parts]


class _StandaloneG05Tokenizer:
    """Exact standalone equivalent of ``lerobot.policies.g05.tokenizer_g05.G05Tokenizer``."""

    _PLACEHOLDER = re.compile(r"<([^<>|]+)>")
    _IGNORE_INDEX = -100

    def __init__(self, processor_path: str | Path, model_config: Dict[str, Any]) -> None:
        from transformers import AutoTokenizer

        self.processor_path = Path(processor_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.processor_path,
            trust_remote_code=False,
            local_files_only=True,
        )
        self.model_config = model_config
        at_config = model_config["AT_CONFIG"]
        architecture = at_config["model_arch"]

        self.action_tokens = [f"<action{index:04d}>" for index in range(int(architecture["codebook_size"]))]
        self.neural_parts, self.rule_parts, self.group_tokens = _g05_codec_parts(at_config)
        self.tokenizer.add_tokens(self.action_tokens + self.group_tokens + ["<EOV>", "<state>"])

        self.pad_token_id = int(model_config["pad_token_id"])
        self.eos_token_id = int(model_config["eos_token_id"])
        self.image_token_id = int(model_config["image_token_index"])
        self.vision_start_token_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_start|>"))
        self.vision_end_token_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_end|>"))
        self.eov_token_id = int(self.tokenizer.convert_tokens_to_ids("<EOV>"))
        self.state_token_id = int(self.tokenizer.convert_tokens_to_ids("<state>"))

    def encode_text(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    @staticmethod
    def _resolve_template(template: str) -> str:
        replacements = {
            "<bos>": "",
            "<eos>": "<|endoftext|>",
            "<chat_user_prefix>": "",
            "<chat_user_suffix>": "",
            "<chat_assistant_prefix>": "",
        }
        for placeholder, value in replacements.items():
            template = template.replace(placeholder, value)
        return template

    def _parse(self, template: str) -> List[_G05Segment]:
        template = self._resolve_template(template)
        segments: List[_G05Segment] = []
        last = 0
        for match in self._PLACEHOLDER.finditer(template):
            if match.start() > last:
                segments.append(_G05Segment("static", template[last : match.start()]))
            raw = match.group(1).strip()
            if raw in {"EOC", "EOV"}:
                segments.append(_G05Segment("control", raw))
                last = match.end()
                continue

            max_tokens = None
            limit = re.match(r"^(.+)_(\d+)$", raw)
            if limit:
                raw, max_tokens = limit.group(1), int(limit.group(2))
            masked = raw.endswith("_!")
            key = raw[:-2] if masked else raw
            if "_" not in key:
                token = f"<{raw}>"
                token_id = self.tokenizer.convert_tokens_to_ids(token)
                if token_id is None:
                    raise ValueError(f"Unknown G0.5 template token {token!r}.")
                segments.append(_G05Segment("static", token))
            else:
                sample_key, processor = key.rsplit("_", 1)
                segments.append(
                    _G05Segment(
                        "dynamic",
                        sample_key=sample_key,
                        processor=processor,
                        masked=masked,
                        max_tokens=max_tokens,
                    )
                )
            last = match.end()
        if last < len(template):
            segments.append(_G05Segment("static", template[last:]))
        return segments

    @staticmethod
    def _slice_segments(segments: List[_G05Segment], mode: Optional[str], *, pred_eov: bool) -> List[_G05Segment]:
        eoc = next((i for i, s in enumerate(segments) if s.kind == "control" and s.content == "EOC"), None)
        eov = next((i for i, s in enumerate(segments) if s.kind == "control" and s.content == "EOV"), None)

        def strip(values: List[_G05Segment], keep_eov: bool) -> List[_G05Segment]:
            output: List[_G05Segment] = []
            after_eoc = False
            for seg in values:
                if seg.kind == "control":
                    if seg.content == "EOC":
                        after_eoc = True
                    elif seg.content == "EOV" and keep_eov:
                        output.append(_G05Segment("dynamic", content="<EOV>", processor="text", masked=not pred_eov))
                    continue
                if after_eoc and seg.kind == "static":
                    output.append(_G05Segment("dynamic", content=seg.content, processor="text", masked=False))
                else:
                    output.append(seg)
            return output

        if mode == "context":
            return strip(segments if eoc is None else segments[:eoc], keep_eov=True)
        if mode == "prefix":
            return strip(segments if eov is None else segments[: eov + 1], keep_eov=True)
        if mode == "suffix":
            return [] if eov is None else strip(segments[eov + 1 :], keep_eov=False)
        return strip(segments, keep_eov=True)

    def _serialize_segment(
        self,
        segment: _G05Segment,
        sample: Dict[str, Any],
        *,
        action_codec: Any = None,
        action_ids: Optional[List[int]] = None,
    ) -> Tuple[List[int], List[int], List[float]]:
        if segment.kind == "static":
            ids = self.encode_text(segment.content)
            return ids, [self._IGNORE_INDEX] * len(ids), [float(_G05TokenType.TEXT)] * len(ids)

        if segment.sample_key:
            if segment.sample_key not in sample:
                raise KeyError(f"G0.5 prompt is missing sample field {segment.sample_key!r}.")
            value = sample[segment.sample_key]
        else:
            value = segment.content

        if segment.processor == "text":
            ids = self.encode_text(value if isinstance(value, str) else str(value))
            token_type = _G05TokenType.TEXT if segment.masked else _G05TokenType.PRED_TEXT
            labels = [self._IGNORE_INDEX] * len(ids) if segment.masked else ids.copy()
        elif segment.processor == "image":
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise ValueError("G0.5 image placeholders require an (height, width) pair.")
            height, width = (int(item) for item in value)
            vision = self.model_config["vision"]
            count = (height // int(vision["patch_size"]) // int(vision["spatial_merge_size"])) * (
                width // int(vision["patch_size"]) // int(vision["spatial_merge_size"])
            )
            ids = [self.vision_start_token_id] + [self.image_token_id] * count + [self.vision_end_token_id]
            labels = [self._IGNORE_INDEX] * len(ids)
            types = [float(_G05TokenType.TEXT)] + [float(_G05TokenType.IMAGE)] * count + [float(_G05TokenType.TEXT)]
            return ids, labels, types
        elif segment.processor == "proprio":
            state = value["value"] if isinstance(value, dict) else value
            count = 1 if torch.as_tensor(state).ndim <= 1 else int(torch.as_tensor(state).shape[0])
            ids = [self.state_token_id] * count
            labels = [self._IGNORE_INDEX] * count
            token_type = _G05TokenType.PROPRIO
        elif segment.processor == "action":
            if action_ids is None:
                raise RuntimeError("This G0.5 template has an ActionCodec target but the sample has no action.")
            ids = list(action_ids)
            labels = ids.copy()
            token_type = _G05TokenType.ACTION
        else:
            ids = self.encode_text(value if isinstance(value, str) else str(value))
            labels = [self._IGNORE_INDEX] * len(ids) if segment.masked else ids.copy()
            token_type = _G05TokenType.COT

        if segment.max_tokens is not None:
            ids = ids[: segment.max_tokens]
            labels = labels[: segment.max_tokens]
        return ids, labels, [float(token_type)] * len(ids)

    def _serialize(
        self,
        sample: Dict[str, Any],
        *,
        mode: Optional[str],
        action_codec: Any = None,
        action_ids: Optional[List[int]] = None,
        drop_proprio: bool = False,
    ) -> Tuple[List[int], List[int], List[float]]:
        pred_eov = bool(self.model_config.get("input_preprocessor", {}).get("pred_eov", False))
        segments = self._slice_segments(self._parse(sample["template"]), mode, pred_eov=pred_eov)
        ids: List[int] = []
        labels: List[int] = []
        types: List[float] = []
        for seg in segments:
            if drop_proprio and seg.processor == "proprio":
                continue
            s_ids, s_labels, s_types = self._serialize_segment(
                seg, sample, action_codec=action_codec, action_ids=action_ids
            )
            ids.extend(s_ids)
            labels.extend(s_labels)
            types.extend(s_types)
        return ids, labels, types


# ------------------------------------------------------------------ exact G0.5 preprocessor & postprocessor
class G05Preprocessor:
    """Exact standalone LeRobot G0.5 preprocessor & postprocessor (no GPU required, cached tokenizer).

    Matches ``lerobot/g05_libero``'s ``policy_preprocessor.json`` & ``policy_postprocessor.json``:
      - Camera order: ``(observation.images.image, observation.images.wrist_image)``
      - State projection: raw LIBERO state ``[:7]`` -> policy slots ``(10, 11, 12, 13, 14, 15, 19)``
      - State normalization: quantile ``2*(x - q01)/(q99 - q01) - 1`` clamped to ``[-5, 5]``
      - Prompt template: ``G05Tokenizer`` exact System-1 serialization
      - Action unnormalization: stepwise quantile ``action.q01[32,20]``, ``action.q99[32,20]``
      - Inverse projection: gather slots ``(10, 11, 12, 13, 14, 15, 19)`` -> ``[32, 7]``
      - Gripper binarization: ``libero_gripper_binarize=True`` (``-1.0`` open, ``+1.0`` close)
    """

    def __init__(
        self,
        *,
        snapshot_dir: str | Path,
        state_q01: torch.Tensor,
        state_q99: torch.Tensor,
        action_q01: torch.Tensor,
        action_q99: torch.Tensor,
        config_json: Dict[str, Any],
        eps: float = 1e-8,
    ) -> None:
        try:
            from lerobot.policies.g05.tokenizer_g05 import G05Tokenizer
        except ImportError:
            G05Tokenizer = _StandaloneG05Tokenizer  # type: ignore[misc,assignment]

        self.snapshot_dir = Path(snapshot_dir)
        self.config_json = config_json
        self.embodiment = str(config_json.get("embodiment", "libero"))
        self.num_cameras = int(config_json.get("num_input_images", 2))
        self.prompt_template = str(config_json["prompt_template"])
        self.clip_min, self.clip_max = tuple(float(x) for x in (config_json.get("normalization_clip") or (-5.0, 5.0)))
        self.libero_gripper_binarize = bool(config_json.get("libero_gripper_binarize", True))
        self.eps = float(eps)

        self.state_q01 = state_q01.float().clone()  # [20]
        self.state_q99 = state_q99.float().clone()  # [20]
        self.action_q01 = action_q01.float().clone()  # [32, 20]
        self.action_q99 = action_q99.float().clone()  # [32, 20]

        author_cfg = dict(config_json["author_model_config"])
        author_cfg["embodiment"] = self.embodiment
        author_cfg["predict_cot"] = False
        self.tokenizer = G05Tokenizer(self.snapshot_dir / "hf_processor", author_cfg)
        self._seq_cache: Dict[str, Tuple[List[int], List[int]]] = {}

    def serialize_instruction(self, instruction: str) -> Tuple[List[int], List[int]]:
        """Return ``(input_ids, token_types)`` for one System-1 instruction (cached)."""
        cached = self._seq_cache.get(instruction)
        if cached is not None:
            return cached
        sample: Dict[str, Any] = {
            "template": self.prompt_template,
            "command": str(instruction),
            "embodiment": self.embodiment,
            "proprio": {"value": torch.zeros(1, POLICY_STATE_DIM)},
        }
        for i in range(self.num_cameras):
            sample[f"image{i}"] = (IMG_SIZE, IMG_SIZE)
        ids, _, types = self.tokenizer._serialize(sample, mode="context", action_codec=None)
        res = ([int(x) for x in ids], [int(x) for x in types])
        self._seq_cache[instruction] = res
        return res

    def normalize_state(self, raw_state: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Project LIBERO raw state (7 or 8 dims) -> 20-dim policy state, quantile-norm, clamp [-5, 5]."""
        s = torch.as_tensor(raw_state, dtype=torch.float32).reshape(-1)
        if self.embodiment == "libero" and s.numel() == 8:
            s = s[:7]
        if s.numel() == len(LIBERO_SLOTS):
            proj = torch.zeros(POLICY_STATE_DIM, dtype=torch.float32)
            proj[list(LIBERO_SLOTS)] = s
        elif s.numel() == POLICY_STATE_DIM:
            proj = s.clone()
        else:
            raise ValueError(f"Expected 7, 8, or 20 state dims for G0.5 LIBERO, got {s.numel()}")
        denom = self.state_q99 - self.state_q01
        denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
        norm = 2.0 * (proj - self.state_q01) / denom - 1.0
        return norm.clamp(self.clip_min, self.clip_max).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)

    def unnormalize_actions(self, actions_norm_20: torch.Tensor) -> np.ndarray:
        """Stepwise quantile unnormalize ``[32, 20]`` -> LIBERO ``[32, 7]`` + gripper binarize."""
        a = actions_norm_20.to(torch.float32).cpu()
        t_len = a.shape[0]
        q01 = self.action_q01[:t_len]
        q99 = self.action_q99[:t_len]
        denom = q99 - q01
        denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
        unnorm = (a + 1.0) * denom / 2.0 + q01
        raw7 = unnorm[:, list(LIBERO_SLOTS)].clone()
        if self.libero_gripper_binarize:
            val = raw7[:, -1]
            in_unit = (val >= 0.0) & (val <= 1.0)
            open_g = torch.where(in_unit, val > 0.5, val > 0.0)
            raw7[:, -1] = torch.where(open_g, torch.full_like(val, -1.0), torch.full_like(val, 1.0))
        return raw7.numpy()


def build_prefix_and_expert_prompt_tensors(
    *,
    input_ids: Sequence[int],
    token_types: Sequence[int],
    prefix_len: int,
    num_cameras: int = 2,
) -> Dict[str, Any]:
    """Build all fixed-shape Stage 2 (Prefix) & Stage 3 (Expert) prompt tensors for one bucket ``P``."""
    valid_len = len(input_ids)
    if valid_len > prefix_len:
        raise ValueError(f"Sequence length {valid_len} exceeds compiled prefix_len={prefix_len}")

    # Token source array [P] uint32 for Stage 2 on-device gather:
    tok_src = torch.full((prefix_len,), TOK_FLAG_PAD, dtype=torch.int32)
    img_idx = 0
    for i in range(valid_len):
        tt = int(token_types[i])
        if tt == 1:  # IMAGE
            tok_src[i] = int(np.int32(np.uint32(TOK_FLAG_VISION | img_idx)))
            img_idx += 1
        elif tt == 2:  # PROPRIO
            tok_src[i] = int(np.int32(np.uint32(TOK_FLAG_PROPRIO)))
        elif tt == 0:  # PADDING
            tok_src[i] = int(np.int32(np.uint32(TOK_FLAG_PAD)))
        else:
            tok_src[i] = int(input_ids[i])

    # M-RoPE positions [3, P] and cos/sin_signed [P, 64]
    positions, max_valid_pos = compute_mrope_positions(token_types, num_cameras=num_cameras, pad_to=prefix_len)
    cos_p, sin_p = build_text_mrope_cos_sin_signed(positions)

    # Causal 2D attention mask [P, P] for VLM FullAttention (padded rows attend col 0 to stay finite)
    valid = torch.zeros(prefix_len, dtype=torch.bool)
    for i in range(valid_len):
        if int(token_types[i]) != 0:
            valid[i] = True
    causal = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
    allow_2d = causal & valid[None, :] & valid[:, None]
    row_any = allow_2d.any(dim=-1)
    allow_2d[~row_any, 0] = True
    vlm_mask_2d = torch.where(allow_2d, 0.0, -1e4).to(torch.bfloat16)

    # Linear attention 1D valid mask [P, 32] (row-broadcasted 1.0 valid / 0.0 pad)
    gdn_valid_mask = valid.float()[:, None].expand(prefix_len, TILE).to(torch.bfloat16).contiguous()

    # Action Expert prefix key mask [32, P] (row-broadcast: 0.0 valid prefix, -1e4 pad)
    exp_pmask = torch.where(valid, 0.0, -1e4).to(torch.bfloat16)[None, :].expand(TILE, prefix_len).contiguous()

    # Action Expert RoPE at positions = max_valid_pos + [1..32]
    act_pos_1d = torch.arange(1, CHUNK_SIZE + 1, dtype=torch.long) + int(max_valid_pos)
    act_pos_3 = act_pos_1d[None, :].expand(3, -1)
    cos_e, sin_e = build_text_mrope_cos_sin_signed(act_pos_3)  # [32, 64]

    return {
        "tok_src": tok_src.reshape(1, prefix_len),
        "vlm_mask_2d": vlm_mask_2d,
        "gdn_valid_mask": gdn_valid_mask,
        "cos_p": cos_p.to(torch.bfloat16),
        "sin_p": sin_p.to(torch.bfloat16),
        "exp_pmask": exp_pmask,
        "cos_e": cos_e.to(torch.bfloat16),
        "sin_e": sin_e.to(torch.bfloat16),
        "valid_len": valid_len,
        "max_valid_pos": max_valid_pos,
    }
