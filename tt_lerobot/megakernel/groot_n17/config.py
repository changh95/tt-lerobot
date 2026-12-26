# SPDX-License-Identifier: Apache-2.0
"""Compiled vs Runtime parameter contracts and architectural constants for GR00T-N1.7-3B on Blackhole.

4-stage 100% persistent ``bfloat8_b`` ``ttnn.generic_op`` pipeline captured in ONE unified Metal trace:
  1. ``GR00T_VISION``  (`VisionMK`):  24L Qwen3-VL-2B ViT + 3 DeepStack + Final Merger (4 images x 448 patches = 1792 -> 448 tokens)
  2. ``GR00T_PREFIX``  (`PrefixMK`):  16L Qwen3-VL-2B LM (S_pad=512, interleaved mRoPE, DeepStack adds after L0..2, no final norm)
  3. ``GR00T_ADAPTER`` (`AdapterMK`): vlln + 4L VL Self-Attention (32x64, FF 8192) + 16x Cross-Attn K/V Hoist
  4. ``GR00T_DIT``     (`DiTMK`):     State Encoder + 32L AlternateVLDiT x runtime N=1..16 Euler steps + Action Encoder/Decoder
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, kernel_source_digest

DEFAULT_WEIGHTS_REPO = "nvidia/GR00T-N1.7-3B"
DEFAULT_WEIGHTS_REVISION = "2fc962b973bccdd5d8ce4f67cc63b264d6886495"
LIBERO_WEIGHTS_REPO = "nvidia/gr00t17-lerobot-libero_spatial-640"
QWEN3_VL_REPO = "Qwen/Qwen3-VL-2B-Instruct"
QWEN3_VL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"

DEFAULT_EMBODIMENT = "oxe_droid_relative_eef_relative_joint"
DEFAULT_EMBODIMENT_ID = 24
DEFAULT_LAYOUT = "droid"
LIBERO_EMBODIMENT = "libero_sim"
LIBERO_EMBODIMENT_ID = 2
LIBERO_LAYOUT = "libero_sim"
LIBERO_CAMERAS: Tuple[str, ...] = ("image", "wrist_image")
LIBERO_CHUNK_SIZE = 16
LIBERO_VALID_ACTION_DIM = 7
LIBERO_STATE_DIM = 8
DEFAULT_SEED = 42
DEFAULT_NUM_STEPS = 4
STEP_RANGE = (1, 16)
MAX_NUM_STEPS = 16
TIMESTEP_BUCKETS = 1000

TILE = 32
MASK_NEG = -1e9

# Camera / Vision geometry (DROID: 2 cameras x 2 frames = 4 images of 16x28 = 448 patches)
DROID_CAMERAS: Tuple[str, ...] = ("exterior_image_1_left", "wrist_image_left")
FRAMES_PER_CAMERA = 2
N_IMAGES = 4
VIT_GRID_THW: Tuple[int, int, int] = (1, 16, 28)
PATCHES_PER_IMAGE = 448  # 14 row tiles
TOTAL_PATCHES = N_IMAGES * PATCHES_PER_IMAGE  # 1792 = 56 row tiles
TOKENS_PER_IMAGE = 112
TOTAL_IMAGE_TOKENS = N_IMAGES * TOKENS_PER_IMAGE  # 448 = 14 row tiles
IMAGE_HW_RESIZED = (256, 448)

# Qwen3-VL-2B Vision Tower
VIS_LAYERS = 24
VIS_HIDDEN = 1024
VIS_HEADS = 16
VIS_HEAD_DIM = 64
VIS_MLP = 4096
VIS_PATCH = 16
VIS_TEMPORAL_PATCH = 2
VIS_MERGE = 2
VIS_POS_GRID = 48
VIS_ROPE_THETA = 10000.0
VIS_EPS = 1e-6
VIS_DEEPSTACK_LAYERS: Tuple[int, ...] = (5, 11, 17)
MRG_IN_DIM = 4096
MRG_HIDDEN = 4096
MRG_OUT_DIM = 2048

# Qwen3-VL-2B Truncated LM (16 layers, pre-final-norm, S_pad = 512)
LLM_LAYERS = 16
LLM_HIDDEN = 2048
LLM_HEADS = 16
LLM_KV_HEADS = 8
LLM_HEAD_DIM = 128
LLM_MLP = 6144
LLM_EPS = 1e-6
LLM_ROPE_THETA = 5_000_000.0
LLM_MROPE_SECTION: Tuple[int, int, int] = (24, 20, 20)
LLM_VOCAB = 151_936
LLM_DEEPSTACK_LAYERS: Tuple[int, ...] = (0, 1, 2)
S_PAD = 512  # 16 row tiles
L_MAX = 51
IMAGE_SLOTS: Tuple[Tuple[int, int], ...] = ((4, 116), (118, 230), (232, 344), (346, 458))
NON_IMAGE_SLOTS = 64  # 2 row tiles
CROSS_IMG_PAD = 448  # 14 row tiles
CROSS_TXT_PAD = 64  # 2 row tiles

# Prompt special token IDs
PAD_TOKEN_ID = 151643
IM_START_ID = 151644
IM_END_ID = 151645
NEWLINE_ID = 198
VISION_START_ID = 151652
VISION_END_ID = 151653
IMAGE_PAD_ID = 151655
HEADER_IDS: Tuple[int, ...] = (151644, 872, 198)  # <|im_start|>user\n
SUFFIX_IDS: Tuple[int, ...] = (151645, 198)  # <|im_end|>\n

# VL Adapter (vlln + 4L VL Self-Attention)
VLSA_LAYERS = 4
VLSA_DIM = 2048
VLSA_HEADS = 32
VLSA_HEAD_DIM = 64
VLSA_FF = 8192
VLSA_EPS = 1e-5

# AlternateVLDiT (32 layers: even=cross [idx%4==0 text, idx%4==2 image], odd=self)
DIT_LAYERS = 32
DIT_WIDTH = 1536
DIT_HEADS = 32
DIT_HEAD_DIM = 48
DIT_HEAD_DIM_PAD = 64
DIT_INNER_PAD = DIT_HEADS * DIT_HEAD_DIM_PAD  # 2048
DIT_FF = 6144
DIT_OUT_DIM = 1024
DIT_BLOCK_EPS = 1e-5
DIT_OUT_EPS = 1e-6
DIT_TEMB_DIM = 256
DIT_M_LOGICAL = 41  # 1 state + 40 actions
DIT_M_PAD = 64  # 2 row tiles
ACTION_HORIZON = 40
ACTION_ROW0 = 1
MAX_STATE_DIM = 132
MAX_ACTION_DIM = 132
STATE_DIM_PAD = 160  # 5 tiles
ACTION_DIM_PAD = 160  # 5 tiles
ENC_HIDDEN = 1024
TAU_DIM = 1536
DROID_ACTION_GROUPS: Tuple[str, ...] = ("eef_9d", "gripper_position", "joint_position")
DROID_VALID_ACTION_DIM = 17

# Checkpoint prefixes
PREFIX_VISION = "backbone.model.model.visual."
PREFIX_LLM = "backbone.model.model.language_model."
PREFIX_ACTION_HEAD = "action_head."
PREFIX_VLLN = "action_head.vlln."
PREFIX_VLSA = "action_head.vl_self_attention."
PREFIX_DIT = "action_head.model."


@dataclass(frozen=True)
class GR00TN17LayoutSpec:
    """Static vision/prompt/cross-attention layout contract for a GR00T-N1.7 embodiment family."""

    layout: str
    cameras: Tuple[str, ...]
    frames_per_camera: int
    n_images: int
    vit_grid_thw: Tuple[int, int, int]
    image_hw_resized: Tuple[int, int]
    patches_per_image: int
    total_patches: int
    tokens_per_image: int
    total_image_tokens: int
    image_slots: Tuple[Tuple[int, int], ...]
    l_max: int
    cross_img_pad: int
    chunk_size: int
    valid_action_dim: int

    @property
    def img_m_tiles(self) -> int:
        return self.cross_img_pad // TILE

    @property
    def kv_img_blk_tiles(self) -> int:
        # 32 heads * 2 (K,V) * img_m_tiles * 2 (HD_T)
        return VLSA_HEADS * 2 * self.img_m_tiles * (VLSA_HEAD_DIM // TILE)


LAYOUT_DROID = GR00TN17LayoutSpec(
    layout="droid",
    cameras=DROID_CAMERAS,
    frames_per_camera=FRAMES_PER_CAMERA,
    n_images=N_IMAGES,
    vit_grid_thw=VIT_GRID_THW,
    image_hw_resized=IMAGE_HW_RESIZED,
    patches_per_image=PATCHES_PER_IMAGE,
    total_patches=TOTAL_PATCHES,
    tokens_per_image=TOKENS_PER_IMAGE,
    total_image_tokens=TOTAL_IMAGE_TOKENS,
    image_slots=IMAGE_SLOTS,
    l_max=L_MAX,
    cross_img_pad=CROSS_IMG_PAD,
    chunk_size=ACTION_HORIZON,
    valid_action_dim=DROID_VALID_ACTION_DIM,
)

LAYOUT_LIBERO = GR00TN17LayoutSpec(
    layout="libero_sim",
    cameras=LIBERO_CAMERAS,
    frames_per_camera=1,
    n_images=2,
    vit_grid_thw=(1, 16, 16),
    image_hw_resized=(256, 256),
    patches_per_image=256,
    total_patches=512,
    tokens_per_image=64,
    total_image_tokens=128,
    image_slots=((4, 68), (70, 134)),
    l_max=55,
    cross_img_pad=128,
    chunk_size=LIBERO_CHUNK_SIZE,
    valid_action_dim=LIBERO_VALID_ACTION_DIM,
)

LAYOUT_SPECS: Dict[str, GR00TN17LayoutSpec] = {
    "droid": LAYOUT_DROID,
    "libero_sim": LAYOUT_LIBERO,
    "libero": LAYOUT_LIBERO,
}


def get_layout_spec(layout: str = DEFAULT_LAYOUT) -> GR00TN17LayoutSpec:
    key = str(layout).strip().lower()
    if key not in LAYOUT_SPECS:
        raise ValueError(f"Unsupported GR00T-N1.7 layout {layout!r}; supported: {sorted(LAYOUT_SPECS)}")
    return LAYOUT_SPECS[key]


@dataclass(frozen=True)
class GR00TN17CompiledPreset:
    """Compile-time parameters baked into the 4 persistent ``ttnn.generic_op`` binaries."""

    grid_x: int = 11
    grid_y: int = 10
    layout: str = DEFAULT_LAYOUT
    embodiment: str = DEFAULT_EMBODIMENT
    embodiment_id: int = DEFAULT_EMBODIMENT_ID
    mm_fidelity: int = 2  # HiFi2 default for QKV/O/SDPA
    mlp_fidelity: int = 0  # LoFi default for MLP (configurable to HiFi2)
    att_fidelity: int = 2

    def to_common_preset(self) -> CompiledPreset:
        return CompiledPreset(
            name=f"groot_n17_{self.layout}_e{self.embodiment_id}_g{self.grid_x}x{self.grid_y}",
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=len(DROID_CAMERAS),
            prompt_bucket=S_PAD,
            action_row_bucket=DIT_M_PAD,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
        )


@dataclass
class GR00TN17RuntimeRequest:
    """Runtime parameters varying per request without recompiling or recapturing Metal traces."""

    num_steps: int = DEFAULT_NUM_STEPS
    seed: Optional[int] = DEFAULT_SEED

    @property
    def dt(self) -> float:
        return 1.0 / float(self.num_steps)

    def to_common_request(self) -> RuntimeRequest:
        return RuntimeRequest(
            num_steps=int(self.num_steps),
            dt=self.dt,
            prompt_bucket=S_PAD,
            seed=self.seed,
        )


@dataclass
class GR00TN17Output:
    """Single inference output matching GR00T-N1.7-3B DROID physical action structure."""

    actions: Dict[str, Any]  # {group: numpy float32 [1, 40, D]}
    action_pred_normalized: Any  # numpy float32 [1, 40, 132]
    seq_len: int
    prompt_tokens: int
    num_steps: int
    seed: Optional[int]
    preprocess_ms: float
    upload_ms: float
    device_ms: float
    readback_post_ms: float
    total_ms: float
    timing_ms: Dict[str, float] = field(default_factory=dict)


def groot_n17_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files: List[Path] = []
    for sub in ("mk_vision", "mk_prefix", "mk_adapter", "mk_dit"):
        kdir = root / sub / "kernels"
        if kdir.is_dir():
            files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def groot_n17_kernel_digest() -> str:
    files = groot_n17_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def groot_n17_libero_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files: List[Path] = []
    kdir = root / "kernels_libero"
    if kdir.is_dir():
        files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    pdir = root / "mk_prefix" / "kernels"
    if pdir.is_dir():
        files.extend(sorted(p for p in pdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def groot_n17_libero_kernel_digest() -> str:
    files = groot_n17_libero_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def preset_metadata_dict(preset: GR00TN17CompiledPreset, runtime: GR00TN17RuntimeRequest) -> Dict[str, Any]:
    lspec = get_layout_spec(preset.layout)
    return {
        "compiled": {
            "grid": f"{preset.grid_x}x{preset.grid_y}",
            "layout": lspec.layout,
            "embodiment": preset.embodiment,
            "embodiment_id": preset.embodiment_id,
            "n_images": lspec.n_images,
            "vit_grid_thw": list(lspec.vit_grid_thw),
            "s_pad": S_PAD,
            "vision_layers": VIS_LAYERS,
            "llm_layers": LLM_LAYERS,
            "vlsa_layers": VLSA_LAYERS,
            "dit_layers": DIT_LAYERS,
            "action_horizon": ACTION_HORIZON,
            "chunk_size": lspec.chunk_size,
            "mm_fidelity": f"HiFi{preset.mm_fidelity}" if preset.mm_fidelity else "LoFi",
            "mlp_fidelity": f"HiFi{preset.mlp_fidelity}" if preset.mlp_fidelity else "LoFi",
            "att_fidelity": f"HiFi{preset.att_fidelity}" if preset.att_fidelity else "LoFi",
        },
        "runtime": {
            "num_steps": runtime.num_steps,
            "dt": runtime.dt,
            "step_range": list(STEP_RANGE),
            "zero_recapture_ctrl_buf": True,
        },
        "kernel_digest": groot_n17_kernel_digest() if lspec.layout == "droid" else groot_n17_libero_kernel_digest(),
    }
