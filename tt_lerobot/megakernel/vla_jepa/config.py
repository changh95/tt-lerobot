# SPDX-License-Identifier: Apache-2.0
"""Compiled vs Runtime parameter contracts and architectural constants for VLA-JEPA on Blackhole.

Explicit Compiled vs Runtime separation:
  - **Compiled (`VLAJEPACompiledPreset`)**: fixed when the 3 persistent ``ttnn.generic_op`` device programs & Metal
    traces are built (worker grid ``11x10`` scalable Tensix or ``12x10`` ETH, ``num_cameras=2``,
    ``prompt_buckets=(224, 256, 288, 320)``, math fidelity).
  - **Runtime (`VLAJEPARuntimeRequest`)**: varies per request WITHOUT recompiling any kernel binary AND WITHOUT
    recapturing any Metal trace (``num_steps`` in ``1..16`` via fixed 64B DRAM ``ctrl_buf`` + sealed ``step_mod``
    and ``enc_bias`` buffers, ``dt = 1 / num_steps``, ``prompt_bucket``, ``seed`` / ``noise``, camera frames,
    robot state, and natural-language instruction).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, kernel_source_digest

DEFAULT_WEIGHTS_REPO = "lerobot/VLA-JEPA-Pretrain"
DEFAULT_DEMO_WEIGHTS_REPO = "lerobot/VLA-JEPA-LIBERO"
QWEN3_VL_REPO = "Qwen/Qwen3-VL-2B-Instruct"

REPO_REVISIONS: Dict[str, str] = {
    "lerobot/VLA-JEPA-Pretrain": "e946c3e5b538d760f4b4ff239d1b1c12090c041d",
    "lerobot/VLA-JEPA-LIBERO": "735d9f692981e286ade093b5046627eda876e5d0",
}

DEFAULT_NUM_CAMERAS = 2
DEFAULT_BUCKETS: Tuple[int, ...] = (224, 256, 288, 320)
BUCKET_TABLE: Dict[int, Tuple[int, ...]] = {
    1: (160, 192, 224, 256),
    2: (224, 256, 288, 320),
}
DEFAULT_NUM_STEPS = 4
STEP_RANGE = (1, 16)
MAX_NUM_STEPS = 16
DEFAULT_INSTRUCTION = "Execute the robot action."
DEFAULT_SEED = 0

# Qwen3-VL-2B Vision Tower (24L ViT + 3 DeepStack + Final Merger)
QWEN_VISION_DEPTH = 24
QWEN_VISION_HIDDEN = 1024
QWEN_VISION_HEADS = 16
QWEN_VISION_HEAD_DIM = 64
QWEN_VISION_MLP = 4096
QWEN_VISION_DEEPSTACK_IDX = (5, 11, 17)
QWEN_VISION_PATCH = 16
QWEN_VISION_MERGE = 2
QWEN_VISION_TEMPORAL_PATCH = 2
QWEN_VISION_GRID_SIDE = 48
QWEN_VISION_ROPE_THETA = 10000.0
QWEN_VISION_EPS = 1e-6

# Qwen3-VL-2B Language Model (28L LM, conditioning = layer 27 pre-final-norm at 32 embodied rows)
QWEN_LLM_LAYERS = 28
QWEN_LLM_HIDDEN = 2048
QWEN_LLM_HEADS = 16
QWEN_LLM_KV_HEADS = 8
QWEN_LLM_HEAD_DIM = 128
QWEN_LLM_MLP = 6144
QWEN_LLM_ROPE_THETA = 5_000_000.0
QWEN_LLM_MROPE_SECTION = (24, 20, 20)
QWEN_LLM_EPS = 1e-6
QWEN_DEEPSTACK_LAYERS = (0, 1, 2)

# VLA-JEPA DiT-B Flow-Matching Action Head
DIT_INNER = 768
DIT_HEADS = 12
DIT_HEAD_DIM = 64
DIT_MLP = 3072
DIT_LAYERS = 16
DIT_HIDDEN = 1024  # proj_out_2 / dec1 / state_encoder hidden
CHUNK_SIZE = 7
ACTION_DIM = 7
N_FUTURE = 32
COND_DIM = 2048
TIMESTEP_BUCKETS = 1000
TEMB_CHANNELS = 256
DIT_BLK_EPS = 1e-5
DIT_OUT_EPS = 1e-6
DIT_ROWS = 64  # 2 row tiles: rows 0..6 actions, row 7 state (LIBERO), rows 8..31 pad, rows 32..63 future
ACT_ROWS = tuple(range(CHUNK_SIZE))
STATE_ROW = 7
FUTURE_ROW0 = 32

# Token / Prompt constants
PAD_TOKEN_ID = 151643
IM_START_ID = 151644
IM_END_ID = 151645
VISION_START_ID = 151652
VISION_END_ID = 151653
IMAGE_PAD_ID = 151655
BASE_VOCAB_LEN = 151669
N_ACTION_TOKENS = 28
ACTION_TOKENS_PER_STEP = 8
N_ACTION_PROMPT_STEPS = 3
N_EMBODIED = 32
ACTION_TOKEN_IDS = tuple(BASE_VOCAB_LEN + i for i in range(N_ACTION_TOKENS))
EMBODIED_TOKEN_ID = BASE_VOCAB_LEN + N_ACTION_TOKENS

PROMPT_TEMPLATE = (
    "Your task is {instruction}. Infer the temporal dynamics from frames {actions} and produce the corresponding "
    "policy actions {e_actions}."
)

IMAGE_CAMERA_HW = (224, 224)
IMAGE_QWEN_HW = (256, 256)
QWEN_MIN_PIXELS = 65536
QWEN_MAX_PIXELS = 16777216
PATCHES_PER_CAM = 256
MERGED_PER_CAM = 64
CAM_ROWS = MERGED_PER_CAM + 2  # <|vision_start|> + 64 <|image_pad|> + <|vision_end|>
S_TRIM_BASE = 209
MASK_NEG = -1e9
TILE = 32


@dataclass(frozen=True)
class ServingConfig:
    """Per-checkpoint serving flags read directly from ``config.json`` and ``policy_postprocessor.json``."""

    camera_hw: Tuple[int, int] = IMAGE_CAMERA_HW
    image_keys: Tuple[str, ...] = ("observation.images.image", "observation.images.image2")
    has_state_input: bool = True
    state_dim: int = 8
    gripper_dim: int = 6
    gripper_threshold: float = 0.5
    clip_normalized_actions: bool = True
    pre_snap_gripper_action: bool = True
    binarize_gripper_action: bool = True
    norm_eps: float = 1e-8
    default_num_steps: int = DEFAULT_NUM_STEPS


def load_serving_config(ckpt_dir: str | Path) -> ServingConfig:
    """Read and validate serving config from a LeRobot VLA-JEPA checkpoint directory."""
    d = Path(ckpt_dir)
    cj = json.loads((d / "config.json").read_text())
    post = json.loads((d / "policy_postprocessor.json").read_text())
    feats = cj.get("input_features") or {}
    img_keys = tuple(k for k, f in feats.items() if f.get("type") == "VISUAL")
    has_state = "observation.state" in feats
    state_dim = int(cj.get("state_dim", 8)) if has_state else 0
    steps = {s["registry_name"]: s for s in post.get("steps", [])}
    clip = "vla_jepa_clip_actions" in steps if steps else bool(cj.get("clip_normalized_actions", True))
    pre_snap = "vla_jepa_pre_snap_gripper" in steps if steps else bool(cj.get("pre_snap_gripper_action", True))
    binarize = "vla_jepa_binarize_gripper" in steps if steps else bool(cj.get("binarize_gripper_action", True))
    g_dim = int(cj.get("gripper_dim", 6))
    g_thr = float(cj.get("gripper_threshold", 0.5))
    un = (steps.get("unnormalizer_processor") or {}).get("config", {})
    eps = float(un.get("eps", 1e-8))
    resize = cj.get("resize_images_to") or list(IMAGE_CAMERA_HW)
    return ServingConfig(
        camera_hw=(int(resize[0]), int(resize[1])),
        image_keys=img_keys,
        has_state_input=has_state,
        state_dim=state_dim,
        gripper_dim=g_dim,
        gripper_threshold=g_thr,
        clip_normalized_actions=clip,
        pre_snap_gripper_action=pre_snap,
        binarize_gripper_action=binarize,
        norm_eps=eps,
        default_num_steps=int(cj.get("num_inference_timesteps", DEFAULT_NUM_STEPS)),
    )


@dataclass(frozen=True)
class VLAJEPACompiledPreset:
    """Compile-time parameters baked into the 3 persistent ``ttnn.generic_op`` binaries."""

    grid_x: int = 11
    grid_y: int = 10
    num_cameras: int = DEFAULT_NUM_CAMERAS
    buckets: Tuple[int, ...] = DEFAULT_BUCKETS
    mm_fidelity: int = 2  # HiFi2 default (LoFi MLP, HiFi4 stats/masks)
    att_fidelity: int = 2

    def to_common_preset(self, prompt_bucket: int) -> CompiledPreset:
        return CompiledPreset(
            name=f"vla_jepa_c{self.num_cameras}_s{prompt_bucket}_g{self.grid_x}x{self.grid_y}",
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=self.num_cameras,
            prompt_bucket=int(prompt_bucket),
            action_row_bucket=DIT_ROWS,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
        )


@dataclass
class VLAJEPARuntimeRequest:
    """Runtime parameters varying per request without recompiling or recapturing Metal traces."""

    num_steps: int = DEFAULT_NUM_STEPS
    prompt_bucket: Optional[int] = None
    seed: Optional[int] = DEFAULT_SEED

    @property
    def dt(self) -> float:
        return 1.0 / float(self.num_steps)

    def to_common_request(self, resolved_bucket: int) -> RuntimeRequest:
        return RuntimeRequest(
            num_steps=int(self.num_steps),
            dt=self.dt,
            prompt_bucket=int(resolved_bucket),
            seed=self.seed,
        )


@dataclass
class VLAJEPAOutput:
    """Single inference output matching ``tt_lerobot`` VLA megakernel conventions."""

    actions: Any  # numpy float32 [7, 7] post-processed physical actions
    actions_norm: Any  # numpy float32 [7, 7] normalized model outputs
    prompt_bucket: int
    num_tokens: int
    num_steps: int
    seed: Optional[int]
    preprocess_ms: float
    upload_ms: float
    device_ms: float
    readback_post_ms: float
    total_ms: float
    timing_ms: Dict[str, float] = field(default_factory=dict)


def vla_jepa_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files: List[Path] = []
    for sub in ("mk_vision", "mk_prefix", "mk_expert"):
        kdir = root / sub / "kernels"
        if kdir.is_dir():
            files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def vla_jepa_kernel_digest() -> str:
    files = vla_jepa_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def buckets_for_cameras(num_cameras: int) -> Tuple[int, ...]:
    if num_cameras not in BUCKET_TABLE:
        raise ValueError(f"num_cameras={num_cameras} not in {sorted(BUCKET_TABLE)}")
    return BUCKET_TABLE[num_cameras]


def image_rows(num_cameras: int = DEFAULT_NUM_CAMERAS) -> Tuple[int, ...]:
    return tuple(r for c in range(num_cameras) for r in range(4 + CAM_ROWS * c, 4 + CAM_ROWS * c + MERGED_PER_CAM))


def bucket_for_length(seq_len: int, buckets: Sequence[int] = DEFAULT_BUCKETS) -> int:
    for b in sorted(buckets):
        if seq_len <= b:
            return int(b)
    raise ValueError(f"Prompt length {seq_len} exceeds largest compiled bucket {max(buckets)}")


def preset_metadata_dict(preset: VLAJEPACompiledPreset, runtime: VLAJEPARuntimeRequest) -> Dict[str, Any]:
    return {
        "compiled": {
            "grid": f"{preset.grid_x}x{preset.grid_y}",
            "num_cameras": preset.num_cameras,
            "buckets": list(preset.buckets),
            "vision_layers": QWEN_VISION_DEPTH,
            "llm_layers": QWEN_LLM_LAYERS,
            "dit_layers": DIT_LAYERS,
            "chunk_size": CHUNK_SIZE,
            "action_dim": ACTION_DIM,
            "mm_fidelity": f"HiFi{preset.mm_fidelity}",
            "att_fidelity": f"HiFi{preset.att_fidelity}",
        },
        "runtime": {
            "num_steps": runtime.num_steps,
            "dt": runtime.dt,
            "step_range": list(STEP_RANGE),
            "zero_recapture_ctrl_buf": True,
        },
        "kernel_digest": vla_jepa_kernel_digest(),
    }
