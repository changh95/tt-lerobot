"""Compiled vs Runtime parameter contracts and static geometry for the LaWAM Blackhole megakernel.

Explicit Compiled vs Runtime separation:
  - **Compiled (`LaWAMCompiledPreset`)**: fixed when device programs & Metal traces are built
    (worker grid ``11x10`` scalable or ``12x10`` eth-dispatch, ``num_cameras=2``, ``prompt_buckets=(224,256,288,320)``,
    ``llm_layers=16``, ``dino_layers=11``, ``lam_dec_layers=12``, ``dit_layers=16``, ``action_horizon=8``, math fidelity).
  - **Runtime (`LaWAMRuntimeRequest`)**: varies per boot or per request WITHOUT recompiling any kernel binary
    (``num_steps`` in ``1..16``, ``dt = 1 / num_steps``, ``embodiment_id`` in ``0..31``, ``prompt_bucket``,
    ``seed`` / ``noise``, camera frames, and natural language instruction).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, RuntimeRequest, kernel_source_digest

DEFAULT_WEIGHTS_REPO = "jialei02/lawam-pretrain-lerobot"
DEFAULT_DEMO_WEIGHTS_REPO = "jialei02/lawam-libero-sft-lerobot"
QWEN3_VL_REPO = "Qwen/Qwen3-VL-2B-Instruct"

DEFAULT_NUM_CAMERAS = 2
DEFAULT_BUCKETS: Tuple[int, ...] = (224, 256, 288, 320)
DEFAULT_NUM_STEPS = 10
STEP_RANGE = (1, 16)
DEFAULT_EMBODIMENT_ID = 25
DEFAULT_ACTION_HZ = 20.0
DEFAULT_INSTRUCTION = "Execute the robot action."

# Architectural constants of LaWAM (jialei02/lawam-libero-sft-lerobot / lawam-pretrain-lerobot)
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

QWEN_LLM_LAYERS = 16
QWEN_LLM_HIDDEN = 2048
QWEN_LLM_HEADS = 16
QWEN_LLM_KV_HEADS = 8
QWEN_LLM_HEAD_DIM = 128
QWEN_LLM_MLP = 6144
QWEN_LLM_ROPE_THETA = 5000000.0
QWEN_LLM_EPS = 1e-6

DINOV3_ACTIVE_LAYERS = 11  # latent_layer_to_use = -2 => output of layer 10 (0-indexed)
DINOV3_HIDDEN = 768
DINOV3_HEADS = 12
DINOV3_HEAD_DIM = 64
DINOV3_MLP = 3072
DINOV3_NUM_REGISTERS = 4
DINOV3_PATCH = 16
DINOV3_ROPE_THETA = 100.0
DINOV3_EPS = 1e-5

LAM_DEC_LAYERS = 12
LAM_DEC_DIM = 1024
LAM_DEC_HEADS = 16
LAM_DEC_HEAD_DIM = 64
LAM_DEC_MLP = 4096
LAM_DEC_CODE_DIM = 32
LAM_DEC_TOKENS = 256
LAM_DEC_ADALN_EPS = 1e-6
LAM_DEC_LAST_LN_EPS = 1e-5

DIT_LAYERS = 16
DIT_DIM = 1024
DIT_HEADS = 16
DIT_HEAD_DIM = 64
DIT_MLP = 4096
DIT_CROSS_DIM = 768
DIT_ACTION_DIM = 32
DIT_OUT_ACTION_DIM = 7
DIT_ACTION_HORIZON = 8
DIT_TIMESTEP_BUCKETS = 1000
DIT_BLK_EPS = 1e-5
DIT_OUT_EPS = 1e-6
DIT_NUM_EMBODIMENTS = 32

IMAGE_HW = (256, 256)
PATCHES_PER_CAM = 256
MERGED_PER_CAM = 64
ACT_QUERIES = 8
FLOW_QUERIES = 8
PLACEHOLDER_TOKEN = "<ACT_PH>"
IMAGE_PAD_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653
PAD_TOKEN_ID = 151643
PLACEHOLDER_TOKEN_ID = 151669

MASK_NEG = -1e9


@dataclass(frozen=True)
class LaWAMCompiledPreset:
    """Compile-time parameters baked into the 5 persistent ``ttnn.generic_op`` binaries."""

    grid_x: int = 11
    grid_y: int = 10
    num_cameras: int = DEFAULT_NUM_CAMERAS
    buckets: Tuple[int, ...] = DEFAULT_BUCKETS
    llm_layers: int = QWEN_LLM_LAYERS
    dino_layers: int = DINOV3_ACTIVE_LAYERS
    lam_dec_layers: int = LAM_DEC_LAYERS
    dit_layers: int = DIT_LAYERS
    action_horizon: int = DIT_ACTION_HORIZON
    mm_fidelity: int = 2  # HiFi2 default (LoFi MLP, HiFi4 stats/norm/masks) across all persistent programs

    def to_common_preset(self, prompt_bucket: int) -> CompiledPreset:
        return CompiledPreset(
            name=f"lawam_c{self.num_cameras}_s{prompt_bucket}_g{self.grid_x}x{self.grid_y}",
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=self.num_cameras,
            prompt_bucket=int(prompt_bucket),
            action_row_bucket=32,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.mm_fidelity,
            extra_defines=(
                ("QWEN_LLM_LAYERS", str(self.llm_layers)),
                ("DINOV3_LAYERS", str(self.dino_layers)),
                ("LAM_DEC_LAYERS", str(self.lam_dec_layers)),
                ("DIT_LAYERS", str(self.dit_layers)),
            ),
        )


@dataclass
class LaWAMRuntimeRequest:
    """Runtime parameters varying per boot or per request without recompiling any kernel."""

    num_steps: int = DEFAULT_NUM_STEPS
    embodiment_id: int = DEFAULT_EMBODIMENT_ID
    action_hz: float = DEFAULT_ACTION_HZ
    prompt_bucket: Optional[int] = None
    seed: Optional[int] = 0

    @property
    def dt(self) -> float:
        return 1.0 / float(self.num_steps)

    def to_common_request(self, resolved_bucket: int) -> RuntimeRequest:
        return RuntimeRequest(
            num_steps=int(self.num_steps),
            dt=self.dt,
            prompt_bucket=int(resolved_bucket),
            seed=self.seed,
            extra_rt_args={
                "embodiment_id": int(self.embodiment_id),
                "action_hz": float(self.action_hz),
            },
        )


def lawam_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files = []
    for sub in ("mk_vision", "mk_prefix", "mk_dinov3", "mk_lam_dec", "mk_dit"):
        kdir = root / sub / "kernels"
        if kdir.is_dir():
            files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def lawam_kernel_digest() -> str:
    files = lawam_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def bucket_for_length(seq_len: int, buckets: Sequence[int] = DEFAULT_BUCKETS) -> int:
    for b in sorted(buckets):
        if seq_len <= b:
            return int(b)
    raise ValueError(f"Prompt length {seq_len} exceeds largest compiled bucket {max(buckets)}")


def preset_metadata_dict(preset: LaWAMCompiledPreset, runtime: LaWAMRuntimeRequest) -> Dict[str, Any]:
    return {
        "compiled": {
            "grid": f"{preset.grid_x}x{preset.grid_y}",
            "num_cameras": preset.num_cameras,
            "buckets": list(preset.buckets),
            "llm_layers": preset.llm_layers,
            "dino_layers": preset.dino_layers,
            "lam_dec_layers": preset.lam_dec_layers,
            "dit_layers": preset.dit_layers,
            "action_horizon": preset.action_horizon,
            "mm_fidelity": f"HiFi{preset.mm_fidelity}",
        },
        "runtime": {
            "num_steps": runtime.num_steps,
            "dt": runtime.dt,
            "embodiment_id": runtime.embodiment_id,
            "action_hz": runtime.action_hz,
        },
        "kernel_digest": lawam_kernel_digest(),
    }
