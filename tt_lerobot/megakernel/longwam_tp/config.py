# SPDX-License-Identifier: Apache-2.0
"""Compiled vs Runtime parameter contracts for Multi-Chip Tensor-Parallel Long-WAM (``TP in {2, 4}``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

from tt_lerobot.megakernel.common import kernel_source_digest
from tt_lerobot.megakernel.longwam import config as C


@dataclass(frozen=True)
class LongWAMTPCompiledPreset:
    """Compile-time parameters baked into the 4 persistent multi-chip ``ttnn.generic_op`` binaries."""

    tp_size: int = 2
    parallel_mode: str = "1x2_tp"
    grid_x: int = 11
    grid_y: int = 10
    num_cameras: int = C.DEFAULT_NUM_CAMERAS
    context_bucket: int = C.CONTEXT_MT * 32
    clean_tokens: int = C.CLEAN_TOKENS
    future_tokens: int = C.FUTURE_TOKENS
    action_horizon: int = C.ACTION_HORIZON
    video_layers: int = C.V_LAYERS
    action_layers: int = C.A_LAYERS
    mm_fidelity: int = 2
    att_fidelity: int = 2
    vae_tp: bool = False  # False = exact replicated VAE, True = exact 1-row H-halo TP VAE

    @property
    def video_heads_per_chip(self) -> int:
        return C.V_HEADS // self.tp_size

    @property
    def video_dt_per_chip(self) -> int:
        return C.V_DT // self.tp_size

    @property
    def video_ft_per_chip(self) -> int:
        return C.V_FT // self.tp_size

    @property
    def action_heads_per_chip(self) -> int:
        return C.A_HEADS // self.tp_size

    @property
    def action_att_per_chip(self) -> int:
        return C.A_AT // self.tp_size

    @property
    def action_ft_per_chip(self) -> int:
        return C.A_FT // self.tp_size

    def to_base_preset(self) -> C.LongWAMCompiledPreset:
        return C.LongWAMCompiledPreset(
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=self.num_cameras,
            context_bucket=self.context_bucket,
            clean_tokens=self.clean_tokens,
            future_tokens=self.future_tokens,
            action_horizon=self.action_horizon,
            video_layers=self.video_layers,
            action_layers=self.action_layers,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
        )


def make_tp_preset(
    *,
    tp_size: int = 2,
    grid_x: int = 11,
    grid_y: int = 10,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
    vae_tp: bool = False,
) -> LongWAMTPCompiledPreset:
    if tp_size not in (2, 4):
        raise ValueError(f"Unsupported tp_size={tp_size} (expected 2 or 4)")
    return LongWAMTPCompiledPreset(
        tp_size=int(tp_size),
        parallel_mode="1x2_tp" if tp_size == 2 else "1x4_tp_ring",
        grid_x=int(grid_x),
        grid_y=int(grid_y),
        mm_fidelity=int(mm_fidelity),
        att_fidelity=int(att_fidelity),
        vae_tp=bool(vae_tp),
    )


def longwam_tp_kernel_files() -> Tuple[Path, ...]:
    root = Path(__file__).resolve().parent
    files = []
    lw_common = root.parent / "longwam" / "lw_common.hpp"
    if lw_common.is_file():
        files.append(lw_common)
    fab_hpp = root.parent / "fabric_tp" / "kernels" / "fabric_tp.hpp"
    if fab_hpp.is_file():
        files.append(fab_hpp)
    kdir = root / "kernels"
    if kdir.is_dir():
        files.extend(sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp")))
    return tuple(files)


def longwam_tp_kernel_digest() -> str:
    files = longwam_tp_kernel_files()
    if not files:
        return "0000000000000000"
    return kernel_source_digest(files)


def tp_preset_metadata_dict(preset: LongWAMTPCompiledPreset, runtime: C.LongWAMRuntimeRequest) -> Dict[str, Any]:
    return {
        "compiled": {
            "tp_size": preset.tp_size,
            "parallel_mode": preset.parallel_mode,
            "mesh_shape": f"1x{preset.tp_size}",
            "grid": f"{preset.grid_x}x{preset.grid_y}",
            "num_cameras": preset.num_cameras,
            "image_size": [C.FULL_H, C.FULL_W],
            "vae_in_frames": C.VAE_IN_FRAMES,
            "vae_tp": preset.vae_tp,
            "clean_tokens": preset.clean_tokens,
            "future_tokens": preset.future_tokens,
            "context_bucket": preset.context_bucket,
            "action_horizon": preset.action_horizon,
            "video_layers": preset.video_layers,
            "action_layers": preset.action_layers,
            "video_heads_per_chip": preset.video_heads_per_chip,
            "video_ffn_tiles_per_chip": preset.video_ft_per_chip,
            "action_heads_per_chip": preset.action_heads_per_chip,
            "action_ffn_tiles_per_chip": preset.action_ft_per_chip,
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
        "kernel_digest": longwam_tp_kernel_digest(),
    }
