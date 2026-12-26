"""Tensor-Parallel Cosmos3-Nano presets & geometry helpers (supports ``TP in (2, 4)``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tt_lerobot.megakernel.common import CompiledPreset, TILE, kernel_source_digest
from tt_lerobot.megakernel.cosmos3_nano import config as C
from tt_lerobot.megakernel.fabric_tp.mesh import KDIR_FABRIC_TP

SUPPORTED_TP_SIZES = (2, 4)


@dataclass(frozen=True)
class Cosmos3NanoTPPreset(CompiledPreset):
    """Compile-time parameters baked into Stage 1 (``C3N_PREFIX_TP``) & Stage 2 (``C3N_GEN_DENOISE_TP``)."""

    pt: int = 6
    gt: int = C.GEN_TILES
    tp_size: int = 2


def make_tp_preset(
    *,
    prompt_bucket: int = 192,
    tp_size: int = 2,
    grid_x: int = 11,
    grid_y: int = 10,
    num_cameras: int = C.NUM_CAMERAS,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Cosmos3NanoTPPreset:
    if tp_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"Unsupported tp_size={tp_size} (expected in {SUPPORTED_TP_SIZES})")
    if prompt_bucket not in C.SUPPORTED_PROMPT_BUCKETS:
        raise ValueError(
            f"Unsupported prompt_bucket={prompt_bucket} (expected in {C.SUPPORTED_PROMPT_BUCKETS})"
        )
    pt = prompt_bucket // TILE
    return Cosmos3NanoTPPreset(
        name=f"tp{tp_size}_c{num_cameras}_p{prompt_bucket}_g{C.GEN_ROWS_PAD}",
        grid_x=int(grid_x),
        grid_y=int(grid_y),
        num_cameras=int(num_cameras),
        prompt_bucket=int(prompt_bucket),
        action_row_bucket=TILE,
        mm_fidelity=int(mm_fidelity),
        att_fidelity=int(att_fidelity),
        pt=int(pt),
        gt=C.GEN_TILES,
        tp_size=int(tp_size),
    )


def cosmos3_nano_tp_kernel_digest() -> str:
    kdir = Path(__file__).resolve().parent / "kernels"
    srcs = sorted(p for p in kdir.iterdir() if p.suffix in (".cpp", ".hpp"))
    srcs.append(KDIR_FABRIC_TP / "fabric_tp.hpp")
    return kernel_source_digest(srcs)
