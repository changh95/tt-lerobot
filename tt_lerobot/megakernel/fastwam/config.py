# SPDX-License-Identifier: Apache-2.0
"""Compiled vs Runtime parameter contracts and static geometry for the FastWAM Blackhole megakernel.

Explicit Compiled vs Runtime separation:
  - **Compiled (`FastWAMCompiledPreset`)**: fixed when device programs & Metal traces are built
    (worker grid ``11x10`` scalable or ``12x10`` eth-dispatch, ``num_cameras=2``, ``image_size=(224, 448)``,
    ``context_len=128`` (+1 proprio = 129), ``video_layers=30``, ``action_layers=30``, ``action_horizon=32``,
    math fidelity).
  - **Runtime (`FastWAMRuntimeRequest`)**: varies per boot or per request WITHOUT recompiling any kernel binary
    (``num_steps`` in ``1..16``, ``sigma_shift`` default ``5.0``, per-step ``deltas``, ``seed`` / ``noise``,
    2 RGB camera frames, 8-dim proprio state, and natural language task instruction).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, kernel_source_digest

DEFAULT_BASE_WEIGHTS_REPO = "lerobot/fastwam_base"
DEFAULT_DEMO_WEIGHTS_REPO = "lerobot/fastwam_libero_uncond_2cam224"
WAN22_DIFFUSERS_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_T5_TOKENIZER_REPO = "google/umt5-xxl"

DEFAULT_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)
DEFAULT_INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"

DEFAULT_NUM_CAMERAS = 2
CAM_H = 224
CAM_W = 224
FULL_H = 224
FULL_W = 448
PATCH_H = FULL_H // 2  # 112 (after VAE 2x2 patchify)
PATCH_W = FULL_W // 2  # 224
LATENT_H = FULL_H // 16  # 14
LATENT_W = FULL_W // 16  # 28
VIDEO_GRID_F = 1
VIDEO_GRID_H = LATENT_H // 2  # 7
VIDEO_GRID_W = LATENT_W // 2  # 14
VIDEO_SEQ_LEN = VIDEO_GRID_F * VIDEO_GRID_H * VIDEO_GRID_W  # 98
VIDEO_MT = 4  # ceil(98 / 32) = 4 -> 128 rows padded

TEXT_LEN = 128
CONTEXT_LEN = 129  # 128 text tokens + 1 proprio token
CONTEXT_MT = 5  # ceil(129 / 32) = 5 -> 160 rows padded
TEXT_DIM = 4096
TEXT_DT = TEXT_DIM // 32  # 128

PROPRIO_DIM = 8
ACTION_DIM = 7
ACTION_HORIZON = 32
ACTION_MT = 1  # exactly 32 rows = 1 tile!
N_ACTION_STEPS = 32

# Wan2.2-TI2V-5B Video DiT constants
V_LAYERS = 30
V_HIDDEN = 3072
V_DT = V_HIDDEN // 32  # 96
V_FFN = 14336
V_FT = V_FFN // 32  # 448
V_HEADS = 24
V_HD = 128
V_HD_T = V_HD // 32  # 4
V_FREQ_DIM = 256
V_EPS = 1e-6

# ActionDiT constants
A_LAYERS = 30
A_HIDDEN = 1024
A_DT = A_HIDDEN // 32  # 32
A_ATTN = 3072  # 24 * 128
A_AT = A_ATTN // 32  # 96
A_FFN = 4096
A_FT = A_FFN // 32  # 128
A_HEADS = 24
A_HD = 128
A_HD_T = A_HD // 32  # 4
A_FREQ_DIM = 256
A_EPS = 1e-6

# Flow-matching scheduler constants
DEFAULT_NUM_STEPS = 10
DEFAULT_SIGMA_SHIFT = 5.0
NUM_TRAIN_TIMESTEPS = 1000
MAX_NUM_STEPS = 16
STEP_RANGE = (1, MAX_NUM_STEPS)
DEFAULT_INFERENCE_SEED = 42

MASK_NEG = -1e9


@dataclass(frozen=True)
class FastWAMCompiledPreset:
    """Compile-time parameters baked into the 3 persistent ``ttnn.generic_op`` binaries."""

    grid_x: int = 11
    grid_y: int = 10
    num_cameras: int = DEFAULT_NUM_CAMERAS
    context_bucket: int = CONTEXT_MT * 32  # 160 (129 valid: 128 text + 1 proprio)
    video_tokens: int = VIDEO_SEQ_LEN  # 98 (padded to 128)
    action_horizon: int = ACTION_HORIZON  # 32 (exact 1 tile)
    video_layers: int = V_LAYERS
    action_layers: int = A_LAYERS
    mm_fidelity: int = 3  # HiFi3 for bfp8 matmuls
    att_fidelity: int = 3  # HiFi3 for SDPA

    def to_common_preset(self) -> CompiledPreset:
        return CompiledPreset(
            name=f"fastwam_c{self.num_cameras}_v{self.video_tokens}_ctx{self.context_bucket}_a{self.action_horizon}_g{self.grid_x}x{self.grid_y}",
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=self.num_cameras,
            prompt_bucket=self.context_bucket,
            action_row_bucket=self.action_horizon,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
            extra_defines=(
                ("FW_NCOL", str(self.grid_x)),
                ("FW_MM_FID", str(self.mm_fidelity)),
                ("FW_ATT_FID", str(self.att_fidelity)),
            ),
        )


@dataclass
class FastWAMRuntimeRequest:
    """Runtime parameters varying per boot or per request without recompiling any kernel."""

    num_steps: int = DEFAULT_NUM_STEPS
    sigma_shift: float = DEFAULT_SIGMA_SHIFT
    seed: Optional[int] = DEFAULT_INFERENCE_SEED

    @property
    def dt_mean(self) -> float:
        return -1.0 / float(self.num_steps)

    def to_common_request(self) -> RuntimeRequest:
        return RuntimeRequest(
            num_steps=int(self.num_steps),
            dt=self.dt_mean,
            prompt_bucket=CONTEXT_MT * 32,
            seed=self.seed,
            extra_rt_args={"sigma_shift": float(self.sigma_shift)},
        )


def fastwam_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files = []
    common_hpp = root / "fw_common.hpp"
    if common_hpp.is_file():
        files.append(common_hpp)
    for sub in ("mk_vae", "mk_video", "mk_action"):
        kdir = root / sub / "kernels"
        if kdir.is_dir():
            files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def fastwam_kernel_digest() -> str:
    files = fastwam_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def preset_metadata_dict(preset: FastWAMCompiledPreset, runtime: FastWAMRuntimeRequest) -> Dict[str, Any]:
    return {
        "compiled": {
            "grid": f"{preset.grid_x}x{preset.grid_y}",
            "num_cameras": preset.num_cameras,
            "image_size": [FULL_H, FULL_W],
            "video_tokens": preset.video_tokens,
            "context_bucket": preset.context_bucket,
            "action_horizon": preset.action_horizon,
            "video_layers": preset.video_layers,
            "action_layers": preset.action_layers,
            "mm_fidelity": f"HiFi{preset.mm_fidelity}",
            "att_fidelity": f"HiFi{preset.att_fidelity}",
        },
        "runtime": {
            "num_steps": int(runtime.num_steps),
            "sigma_shift": float(runtime.sigma_shift),
            "seed": runtime.seed,
        },
        "kernel_digest": fastwam_kernel_digest(),
    }
