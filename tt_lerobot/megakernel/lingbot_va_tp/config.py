"""Tensor-Parallel LingBot-VA presets & geometry helpers (``TP=2`` ``1x2``, ``TP=4`` ``1x4``, & ``2x2_hybrid``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from tt_lerobot.megakernel.common import CompiledPreset, kernel_source_digest
from tt_lerobot.megakernel.fabric_tp.mesh import KDIR_FABRIC_TP
from tt_lerobot.megakernel.lingbot_va import config as C

SUPPORTED_TP_SIZES: Tuple[int, ...] = (2, 4)
PARALLEL_MODES: Tuple[str, ...] = ("1x2_tp", "1x4_tp", "2x2_hybrid")

KDIR_LVA_TP = Path(__file__).resolve().parent / "kernels"


@dataclass(frozen=True)
class LingBotVATPCompiledPreset(CompiledPreset):
    """Compile-time parameters baked into the 5 persistent multi-chip LingBot-VA megakernel stages."""

    tp_size: int = 2
    parallel_mode: str = "1x2_tp"
    frame_chunk_size: int = C.FRAME_CHUNK_SIZE
    action_per_frame: int = C.ACTION_PER_FRAME
    max_kv_tiles: int = C.MAX_KV_TILES
    txt_kv_tiles: int = C.TXT_KV_TILES
    num_layers: int = C.NUM_LAYERS
    cam_parallel_vae: bool = True
    ar_fp32_action: bool = False
    ar_fp32_video: bool = False

    @property
    def heads_per_chip(self) -> int:
        return C.NUM_HEADS // self.tp_size

    @property
    def d_tiles_per_chip(self) -> int:
        return C.D_T // self.tp_size

    @property
    def f_tiles_per_chip(self) -> int:
        return C.F_T // self.tp_size

    @property
    def k_block_o(self) -> int:
        return 8 if self.tp_size == 4 else C.K_BLOCK

    @property
    def vid_tokens(self) -> int:
        return self.frame_chunk_size * C.TOKENS_PER_VID_FRAME

    @property
    def act_tokens(self) -> int:
        return self.frame_chunk_size * self.action_per_frame


def make_tp_preset(
    *,
    tp_size: int = 2,
    parallel_mode: str = "auto",
    grid_x: int = 11,
    grid_y: int = 10,
    num_cameras: int = C.NUM_CAMERAS,
    mm_fidelity: int = 0,
    att_fidelity: int = 0,
    cam_parallel_vae: bool = True,
    ar_fp32_action: bool = False,
    ar_fp32_video: bool = False,
) -> LingBotVATPCompiledPreset:
    if tp_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"Unsupported tp_size={tp_size} (expected in {SUPPORTED_TP_SIZES})")
    if grid_x not in (11, 12) or grid_y != 10:
        raise ValueError(f"grid={grid_x}x{grid_y} unsupported (expected 11x10 or 12x10)")
    if num_cameras != 2:
        raise ValueError(f"num_cameras={num_cameras} unsupported (expected 2)")
    if parallel_mode == "auto":
        mode = "1x2_tp" if tp_size == 2 else "1x4_tp"
    else:
        mode = str(parallel_mode)
    if mode not in PARALLEL_MODES:
        raise ValueError(f"Unsupported parallel_mode={mode!r} (expected in {PARALLEL_MODES})")
    if mode == "1x2_tp" and tp_size != 2:
        raise ValueError("parallel_mode='1x2_tp' requires tp_size=2")
    if mode in ("1x4_tp", "2x2_hybrid") and tp_size != 4:
        raise ValueError(f"parallel_mode={mode!r} requires tp_size=4")

    return LingBotVATPCompiledPreset(
        name=f"tp{tp_size}_{mode}_c{num_cameras}_f{C.FRAME_CHUNK_SIZE}_a{C.ACTION_PER_FRAME}_kv{C.MAX_KV_TILES}_g{grid_x}x{grid_y}",
        grid_x=int(grid_x),
        grid_y=int(grid_y),
        num_cameras=int(num_cameras),
        prompt_bucket=C.TXT_KV_SLOTS,
        action_row_bucket=32,
        mm_fidelity=int(mm_fidelity),
        att_fidelity=int(att_fidelity),
        extra_defines=(
            ("LVA_NCOL", str(grid_x)),
            ("LVA_TP_SIZE", str(tp_size)),
            ("LVA_MM_FID", str(int(mm_fidelity))),
            ("LVA_ATT_FID", str(int(att_fidelity))),
        ),
        tp_size=int(tp_size),
        parallel_mode=mode,
        cam_parallel_vae=bool(cam_parallel_vae),
        ar_fp32_action=bool(ar_fp32_action),
        ar_fp32_video=bool(ar_fp32_video),
    )


def lingbot_va_tp_kernel_digest() -> str:
    srcs = []
    if KDIR_LVA_TP.is_dir():
        srcs.extend(sorted(p for p in KDIR_LVA_TP.iterdir() if p.suffix in (".cpp", ".hpp")))
    srcs.append(KDIR_FABRIC_TP / "fabric_tp.hpp")
    lva_common = Path(__file__).resolve().parent.parent / "lingbot_va" / "kernels" / "lva_common.hpp"
    if lva_common.exists():
        srcs.append(lva_common)
    return kernel_source_digest(srcs)
