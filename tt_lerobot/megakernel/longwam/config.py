# SPDX-License-Identifier: Apache-2.0
"""Compiled vs Runtime parameter contracts and static geometry for the Long-WAM Blackhole megakernel.

Explicit Compiled vs Runtime separation:
  - **Compiled (`LongWAMCompiledPreset`)**: fixed when device programs & Metal traces are built
    (worker grid ``11x10`` scalable or ``12x10`` eth-dispatch, ``num_cameras=2``, ``image_size=(224, 448)``,
    ``vae_in_frames=13`` -> ``clean_frames=4`` (392 tokens, MT=13), ``future_frames=2`` (196 tokens, MT=7),
    ``context_len=129`` (MT=5), ``action_horizon=80`` (MT=3), ``video_layers=30``, ``action_layers=30``,
    math fidelity).
  - **Runtime (`LongWAMRuntimeRequest`)**: varies per boot or per request WITHOUT recompiling any kernel binary
    (``num_steps`` in ``1..16``, ``imagine_steps`` in ``0..8``, ``imagine_sigma``, ``flow_shift``,
    per-step Euler ``deltas``, ``seed`` / noise, 13-frame camera history, 8-dim proprio state,
    and natural language task instruction).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, kernel_source_digest

DEFAULT_BASE_WEIGHTS_REPO = "Efficient-Large-Model/Long-WAM-LIBERO-IDM-LeRobot"
DEFAULT_DEMO_WEIGHTS_REPO = "Efficient-Large-Model/Long-WAM-LIBERO-IDM-LeRobot"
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
PATCH_H = FULL_H // 2  # 112 (after VAE 2x2 spatial patchify)
PATCH_W = FULL_W // 2  # 224
LATENT_H = FULL_H // 16  # 14
LATENT_W = FULL_W // 16  # 28

# History & latent video geometry
PAST_OBS_STEPS = 48
VIDEO_STRIDE = 4
VAE_IN_FRAMES = PAST_OBS_STEPS // VIDEO_STRIDE + 1  # 13 RGB frames -> 4 latent frames
CLEAN_FRAMES = PAST_OBS_STEPS // 16 + 1  # 4 clean latent frames
FUTURE_VIDEO_STEPS = 32
FUTURE_FRAMES = FUTURE_VIDEO_STEPS // 16  # 2 future latent frames
TOTAL_FRAMES = CLEAN_FRAMES + FUTURE_FRAMES  # 6 latent frames

VIDEO_GRID_H = LATENT_H // 2  # 7
VIDEO_GRID_W = LATENT_W // 2  # 14
TOKENS_PER_FRAME = VIDEO_GRID_H * VIDEO_GRID_W  # 98

CLEAN_TOKENS = CLEAN_FRAMES * TOKENS_PER_FRAME  # 392
CLEAN_MT = (CLEAN_TOKENS + 31) // 32  # 13 tiles (416 rows, pad 392..415)
FUTURE_TOKENS = FUTURE_FRAMES * TOKENS_PER_FRAME  # 196
FUTURE_MT = (FUTURE_TOKENS + 31) // 32  # 7 tiles (224 rows, pad 196..223)
TOTAL_VIDEO_KV_MT = CLEAN_MT + FUTURE_MT  # 20 tiles (640 rows)

TEXT_LEN = 128
CONTEXT_LEN = 129  # 128 text tokens + 1 proprio token
CONTEXT_MT = 5  # ceil(129 / 32) = 5 -> 160 rows padded
TEXT_DIM = 4096
TEXT_DT = TEXT_DIM // 32  # 128

PROPRIO_DIM = 8
ACTION_DIM = 7
ACTION_HORIZON = 80  # inference_action_horizon = 80
ACTION_MT = (ACTION_HORIZON + 31) // 32  # 3 tiles (96 rows, pad 80..95)
TOTAL_ACTION_MIX_KV_MT = TOTAL_VIDEO_KV_MT + ACTION_MT  # 23 tiles (736 cols)
N_ACTION_STEPS = 10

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
V_IN_CHANNELS = 48
V_PATCH_DIM = V_IN_CHANNELS * 4  # 192 (48 * 1 * 2 * 2)
V_PT = V_PATCH_DIM // 32  # 6

# ActionExpert constants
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

# Flow-matching scheduler constants (IDM mode)
DEFAULT_IMAGINE_STEPS = 4
DEFAULT_IMAGINE_SIGMA = 0.9
MAX_IMAGINE_STEPS = 8
DEFAULT_NUM_STEPS = 10
DEFAULT_FLOW_SHIFT = 5.0
NUM_TRAIN_TIMESTEPS = 1000
MAX_NUM_STEPS = 16
STEP_RANGE = (1, MAX_NUM_STEPS)
DEFAULT_INFERENCE_SEED = 1

MASK_NEG = -1e9


@dataclass(frozen=True)
class LongWAMCompiledPreset:
    """Compile-time parameters baked into the 4 persistent ``ttnn.generic_op`` binaries."""

    grid_x: int = 11
    grid_y: int = 10
    num_cameras: int = DEFAULT_NUM_CAMERAS
    context_bucket: int = CONTEXT_MT * 32  # 160 (129 valid: 128 text + 1 proprio)
    clean_tokens: int = CLEAN_TOKENS  # 392 (MT=13)
    future_tokens: int = FUTURE_TOKENS  # 196 (MT=7)
    action_horizon: int = ACTION_HORIZON  # 80 (MT=3)
    video_layers: int = V_LAYERS
    action_layers: int = A_LAYERS
    mm_fidelity: int = 2  # HiFi2 for fast bfp8 matmuls (configurable 2 or 3)
    att_fidelity: int = 2  # HiFi2 for SDPA (configurable 2 or 3)

    def to_common_preset(self) -> CompiledPreset:
        return CompiledPreset(
            name=(
                f"longwam_c{self.num_cameras}_v{self.clean_tokens}p{self.future_tokens}"
                f"_ctx{self.context_bucket}_a{self.action_horizon}_g{self.grid_x}x{self.grid_y}"
            ),
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=self.num_cameras,
            prompt_bucket=self.context_bucket,
            action_row_bucket=ACTION_MT * 32,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
            extra_defines=(
                ("LW_NCOL", str(self.grid_x)),
                ("LW_MM_FID", str(self.mm_fidelity)),
                ("LW_ATT_FID", str(self.att_fidelity)),
            ),
        )


@dataclass
class LongWAMRuntimeRequest:
    """Runtime parameters varying per boot or per request without recompiling any kernel."""

    num_steps: int = DEFAULT_NUM_STEPS
    imagine_steps: int = DEFAULT_IMAGINE_STEPS
    imagine_sigma: float = DEFAULT_IMAGINE_SIGMA
    flow_shift: float = DEFAULT_FLOW_SHIFT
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
            extra_rt_args={
                "imagine_steps": int(self.imagine_steps),
                "imagine_sigma": float(self.imagine_sigma),
                "flow_shift": float(self.flow_shift),
            },
        )


def longwam_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files = []
    common_hpp = root / "lw_common.hpp"
    if common_hpp.is_file():
        files.append(common_hpp)
    for sub in ("mk_vae", "mk_video", "mk_action"):
        kdir = root / sub / "kernels"
        if kdir.is_dir():
            files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def longwam_kernel_digest() -> str:
    files = longwam_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def preset_metadata_dict(preset: LongWAMCompiledPreset, runtime: LongWAMRuntimeRequest) -> Dict[str, Any]:
    return {
        "compiled": {
            "grid": f"{preset.grid_x}x{preset.grid_y}",
            "num_cameras": preset.num_cameras,
            "image_size": [FULL_H, FULL_W],
            "vae_in_frames": VAE_IN_FRAMES,
            "clean_tokens": preset.clean_tokens,
            "future_tokens": preset.future_tokens,
            "context_bucket": preset.context_bucket,
            "action_horizon": preset.action_horizon,
            "video_layers": preset.video_layers,
            "action_layers": preset.action_layers,
            "mm_fidelity": f"HiFi{preset.mm_fidelity}",
            "att_fidelity": f"HiFi{preset.att_fidelity}",
        },
        "runtime": {
            "num_steps": int(runtime.num_steps),
            "imagine_steps": int(runtime.imagine_steps),
            "imagine_sigma": float(runtime.imagine_sigma),
            "flow_shift": float(runtime.flow_shift),
            "seed": runtime.seed,
        },
        "kernel_digest": longwam_kernel_digest(),
    }
