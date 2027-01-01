"""Modular persistent ``ttnn.generic_op`` device programs for the 30-layer LingBot-VA Wan2.2 DiT.

Four specialized persistent stages share ONE single 4.50 GB 30-layer bfp8 bank-striped weight arena
and ONE single 1.84 GB head-first streaming KV cache inside a sealed ``PersistentBufferRegistry``:
  1. ``LVA_VIDEO_LOOP``    (``MT=8, B_CFG=2, ACTION_MODE=0, KV_COMMIT=0``): multi-step CFG Video denoising + clean t=0 pred-KV pass
  2. ``LVA_ACTION_LOOP``   (``MT=1, B_CFG=1, ACTION_MODE=1, KV_COMMIT=0``): multi-step Action denoising
  3. ``LVA_VIDEO_COMMIT``  (``MT=8, B_CFG=2, ACTION_MODE=0, KV_COMMIT=1``): 1-pass real video KV-cache commit (B=2 CFG)
  4. ``LVA_ACTION_COMMIT`` (``MT=2, B_CFG=2, ACTION_MODE=1, KV_COMMIT=1``): 1-pass executed action KV-cache commit (B=2 CFG)

All per-chunk and per-step runtime parameters (``num_steps``, ``active_kv_tiles``, ``kv_write_slot``,
``is_first_chunk``, ``guidance_scale``, ``step_deltas[]``) are read at boot from fixed-address ``CTRL_BUF``,
so each stage is captured in ONE Metal trace at init and replayed across ALL chunks & runtime schedules!
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import (
    LingBotVAFoldedWeights,
    pack_kblock_regions,
    pack_layer_bfp8_arena,
    pack_layer_vec_tiles,
    row_bcast_tiles,
    w_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
LVA_KERNELS = {r: str(KDIR / f"lva_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match lva_defs.hpp!
CB_W8, CB_W16, CB_S16, CB_S32, CB_X32, CB_STAT = 0, 1, 2, 3, 4, 5
CB_Q, CB_KV, CB_PEER, CB_PART, CB_TMP, CB_SS, CB_M = 6, 7, 8, 9, 10, 11, 12
CB_OACC, CB_OCUR, CB_MACC, CB_LACC, CB_MCUR = 13, 14, 15, 16, 17
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 18, 19, 20, 21
CB_ACT, CB_XRES, CB_XLOC, CB_FF, CB_QK, CB_STAT_MC = 22, 23, 24, 25, 26, 27
CB_O16, CB_O32, CB_SUM, CB_O8 = 28, 29, 30, 31

CST_N = 42
OPD_BYTES = 256
SYNC_ALLOC = 1024
CTRL_WORDS = 80
T8, T16, T32 = 1088, 2048, 4096

# CTRL_BUF word indices (must match lva_defs.hpp!)
CTRL_NUM_STEPS = 0
CTRL_DO_PRED_KV = 1
CTRL_IS_FIRST = 2
CTRL_ACTIVE_KV = 3
CTRL_WRITE_SLOT = 4
CTRL_PRED_ACTIVE_KV = 5
CTRL_PRED_WRITE_SLOT = 6
CTRL_G_POS_BITS = 7
CTRL_G_NEG_BITS = 8
CTRL_DELTA0 = 10
CTRL_KV_BITS0 = 62
CTRL_PRED_KV_BITS0 = 67


def make_constants_tensor(device):
    """Build static 26-tile ``CB_CONST`` bf16 tensor on Blackhole DRAM."""
    import ttnn

    ct = torch.zeros(CST_N, TILE, TILE, dtype=torch.float32)
    ct[0] = 1.0  # CST_ONES
    ct[1] = torch.eye(TILE)  # CST_IDENT
    ct[2] = 0.0  # CST_ZERO
    ct[3][:, 0] = 1.0  # CST_L0: sum across cols -> col 0
    ct[4][:, 1] = 1.0  # CST_L1: sum across cols -> col 1
    ct[5][0, :] = 1.0  # CST_B0 (legacy alias)
    ct[6][8, :] = 1.0  # CST_B1
    for k in range(6):
        ct[7 + k][:, k] = 1.0  # CST_E0..E5: row k (t=t_s) broadcast to all 32 rows
        ct[13 + k][:, 6 + k] = 1.0  # CST_E6..E11: row 6+k (t=0) broadcast to all 32 rows
        # CST_EF0..EF5: rows 0..3 pick row 6+k (t=0), rows 4..31 pick row k (t=t_s) (Action is_first)
        ct[19 + k][:4, 6 + k] = 1.0
        ct[19 + k][4:, k] = 1.0
    # CST_ACT_MSK (tile 25): cols 0..15 = 0.0, cols 16..31 = -1e4 (Action half-valid KV tile mask!)
    ct[25][:, C.ACT_TOKENS_PER_CHUNK :] = C.MASK_NEG
    # CST_R0..R15 (tiles 26..41): 1.0 in row k (all 32 cols) -> extract compact stat col k from P^T!
    for k in range(16):
        ct[26 + k][k, :] = 1.0
    return ttnn.from_torch(
        ct.to(torch.bfloat16).reshape(-1, TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _pack_kv_codes(codes: Optional[List[int]], active_kv: int) -> List[int]:
    words = [0, 0, 0, 0, 0]
    if codes is None:
        # Default interleaved [4 video (1), 1 action (2)] pattern for warmup/benchmarking!
        codes = [2 if (kt % C.TILES_PER_COMMITTED_CHUNK == C.VID_MT_SINGLE) else 1 for kt in range(active_kv)]
    for kt, code in enumerate(codes[: C.MAX_KV_TILES]):
        words[kt >> 4] |= (int(code) & 3) << ((kt & 15) << 1)
    return words


def build_ctrl_tensor(
    *,
    num_steps: int,
    do_pred_kv: bool = False,
    is_first: bool = False,
    active_kv: int = 4,
    write_slot: int = 0,
    pred_active_kv: int = 4,
    pred_write_slot: int = 0,
    guidance_scale: float = 1.0,
    deltas: Optional[torch.Tensor] = None,
    kv_codes: Optional[List[int]] = None,
    pred_kv_codes: Optional[List[int]] = None,
):
    """Build host ``[1, 80]`` uint32 ROW_MAJOR control block for fixed-address ``CTRL_BUF``."""
    import ttnn

    w = torch.zeros(CTRL_WORDS, dtype=torch.int64)
    w[CTRL_NUM_STEPS] = int(num_steps)
    w[CTRL_DO_PRED_KV] = 1 if do_pred_kv else 0
    w[CTRL_IS_FIRST] = 1 if is_first else 0
    w[CTRL_ACTIVE_KV] = int(active_kv)
    w[CTRL_WRITE_SLOT] = int(write_slot)
    w[CTRL_PRED_ACTIVE_KV] = int(pred_active_kv)
    w[CTRL_PRED_WRITE_SLOT] = int(pred_write_slot)
    if guidance_scale > 1.0:
        w[CTRL_G_POS_BITS] = f32_bits(guidance_scale)
        w[CTRL_G_NEG_BITS] = f32_bits(1.0 - guidance_scale)
    else:
        w[CTRL_G_POS_BITS] = f32_bits(1.0)
        w[CTRL_G_NEG_BITS] = f32_bits(0.0)
    if deltas is not None:
        d_list = deltas.float().reshape(-1).tolist()
        for i, dv in enumerate(d_list[: CTRL_KV_BITS0 - CTRL_DELTA0]):
            w[CTRL_DELTA0 + i] = f32_bits(dv)
    for i, bw in enumerate(_pack_kv_codes(kv_codes, int(active_kv))):
        w[CTRL_KV_BITS0 + i] = bw
    for i, bw in enumerate(_pack_kv_codes(pred_kv_codes if pred_kv_codes is not None else kv_codes, int(pred_active_kv))):
        w[CTRL_PRED_KV_BITS0 + i] = bw
    t_i32 = w.to(torch.uint32).view(torch.int32).reshape(1, CTRL_WORDS).contiguous()
    return ttnn.from_torch(t_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)


class WanDiTWeightsOnDevice:
    """All shared 30-layer bfp8 weight arenas, streaming KV cache, text KV cache, & persistent I/O buffers."""

    def __init__(
        self,
        device,
        weights: LingBotVAFoldedWeights,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.weights = weights
        dram = ttnn.DRAM_MEMORY_CONFIG

        # 1. Upload 30-layer DiT weights in bfp8 8-bank striped arenas (~4.50 GB total!)
        self.wl = []
        for l, lay in enumerate(weights.layers):
            arena = pack_layer_bfp8_arena(lay)  # [8, 17664, 32, 32] bf16
            self.wl.append(
                registry.register(f"lva/wl_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )

        # 2. Per-layer bias & norm vectors [30 * 96 * 15 * 32, 32] bf16 (~86 MB)
        lvec_t = pack_layer_vec_tiles(weights.layers)
        self.lvec = registry.register(
            "lva/lvec",
            ttnn.from_torch(lvec_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )

        # 3. Video & Action input/output projections (bf16 8-bank arenas + biases)
        def pack_win(w_kn: torch.Tensor):
            wt = w_tiles(w_kn)  # [K_IN, 96, 32, 32]
            return pack_kblock_regions([[wt[:, n] for n in range(C.D_T)]], dtype=torch.bfloat16)

        def pack_wout(w_kn: torch.Tensor):
            wt = w_tiles(w_kn)  # [96, K_IN, 32, 32]
            k_in = wt.shape[1]
            items = [
                wt[q * C.K_BLOCK : (q + 1) * C.K_BLOCK, col]
                for q in range(C.N_KB_D)
                for col in range(k_in)
            ]
            return pack_kblock_regions([items], dtype=torch.bfloat16)

        self.win_vid = registry.register(
            "lva/win_vid", upload_bank_striped_arena(device, pack_win(weights.w_patch_emb), dtype=ttnn.bfloat16)
        )
        self.bin_vid = registry.register(
            "lva/bin_vid",
            ttnn.from_torch(
                row_bcast_tiles(weights.b_patch_emb).reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.wout_vid = registry.register(
            "lva/wout_vid", upload_bank_striped_arena(device, pack_wout(weights.w_proj_out), dtype=ttnn.bfloat16)
        )
        self.bout_vid = registry.register(
            "lva/bout_vid",
            ttnn.from_torch(
                row_bcast_tiles(weights.b_proj_out).reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.win_act = registry.register(
            "lva/win_act", upload_bank_striped_arena(device, pack_win(weights.w_action_emb), dtype=ttnn.bfloat16)
        )
        self.bin_act = registry.register(
            "lva/bin_act",
            ttnn.from_torch(
                row_bcast_tiles(weights.b_action_emb).reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.wout_act = registry.register(
            "lva/wout_act",
            upload_bank_striped_arena(device, pack_wout(weights.w_action_proj_out), dtype=ttnn.bfloat16),
        )
        self.bout_act = registry.register(
            "lva/bout_act",
            ttnn.from_torch(
                row_bcast_tiles(weights.b_action_proj_out).reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.consts = registry.register("lva/consts", make_constants_tensor(device))

        def alloc(name: str, shape: List[int], dtype):
            return registry.register(
                name, ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram)
            )

        def alloc_ctrl(name: str):
            return registry.register(
                name,
                ttnn.from_torch(
                    torch.zeros(1, CTRL_WORDS, dtype=torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=dram,
                ),
            )

        # 4. Head-first streaming bfp8 KV cache (30 layers x 2 CFG x 24 heads x 80 tiles x 128 dims bfp8 = 0.98 GB!)
        kv_rows = C.NUM_LAYERS * 2 * C.NUM_HEADS * C.MAX_KV_TILES * TILE
        self.k_cache = alloc("lva/k_cache", [kv_rows, C.HEAD_DIM], ttnn.bfloat8_b)
        self.v_cache = alloc("lva/v_cache", [kv_rows, C.HEAD_DIM], ttnn.bfloat8_b)
        self.kv_mask = alloc("lva/kv_mask", [TILE, TILE], ttnn.bfloat16)  # unused dummy (2-bit codes in CTRL_BUF!)

        # 5. Precomputed pad-collapsed Text Cross-Attention KV (30 x 2 x 24 x 64 x 128 bf16 = 47 MB)
        txt_rows = C.NUM_LAYERS * 2 * C.NUM_HEADS * C.TXT_KV_SLOTS
        self.k_txt = alloc("lva/k_txt", [txt_rows, C.HEAD_DIM], ttnn.bfloat16)
        self.v_txt = alloc("lva/v_txt", [txt_rows, C.HEAD_DIM], ttnn.bfloat16)
        self.txt_mask = alloc("lva/txt_mask", [2 * TILE, C.TXT_KV_SLOTS], ttnn.bfloat16)

        # 6. Head-first Q scratch (sized for max: B=2 x 24 heads x 4 rows x 128 = 24,576 x 128 bf16 = 6 MB)
        self.q_buf = alloc("lva/q_buf", [2 * C.NUM_HEADS * C.VID_MT_SINGLE * TILE, C.HEAD_DIM], ttnn.bfloat16)

        # 7. Compact 1-tile modulation tables (Video, Action, and fixed t=0 for KV commits!)
        #    Video: MAX_VIDEO_STEPS + 1 (extra slot for clean t=0 pred-KV pass!)
        self.mod_vid = alloc(
            "lva/mod_vid", [(C.MAX_VIDEO_STEPS + 1) * (C.NUM_LAYERS + 1) * C.D_T * TILE, TILE], ttnn.bfloat16
        )
        self.mod_act = alloc(
            "lva/mod_act", [C.MAX_ACTION_STEPS * (C.NUM_LAYERS + 1) * C.D_T * TILE, TILE], ttnn.bfloat16
        )
        t0_v = weights.precompute_mod_table_packed(torch.zeros(1), action_mode=False).reshape(-1, TILE).contiguous()
        t0_a = weights.precompute_mod_table_packed(torch.zeros(1), action_mode=True).reshape(-1, TILE).contiguous()
        self.mod_t0_vid = registry.register(
            "lva/mod_t0_vid",
            ttnn.from_torch(t0_v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.mod_t0_act = registry.register(
            "lva/mod_t0_act",
            ttnn.from_torch(t0_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )

        # 8. Fixed-address per-stage CTRL blocks & I/O buffers
        self.ctrl_vid = alloc_ctrl("lva/ctrl_vid")
        self.ctrl_act = alloc_ctrl("lva/ctrl_act")
        self.ctrl_vcom = alloc_ctrl("lva/ctrl_vcom")
        self.ctrl_acom = alloc_ctrl("lva/ctrl_acom")

        self.noise_vid = alloc("lva/noise_vid", [C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM], ttnn.float32)
        self.xt_vid = alloc("lva/xt_vid", [C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM], ttnn.float32)
        self.out_vid = alloc("lva/out_vid", [C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM], ttnn.float32)

        self.noise_act = alloc("lva/noise_act", [TILE, C.ACTION_DIM_PAD], ttnn.float32)
        self.xt_act = alloc("lva/xt_act", [TILE, C.ACTION_DIM_PAD], ttnn.float32)
        self.out_act = alloc("lva/out_act", [TILE, C.ACTION_DIM_PAD], ttnn.float32)

        self.cos_vid = alloc("lva/cos_vid", [C.VID_TOKENS_PER_CHUNK, C.HEAD_DIM], ttnn.bfloat16)
        self.sin_vid = alloc("lva/sin_vid", [C.VID_TOKENS_PER_CHUNK, C.HEAD_DIM], ttnn.bfloat16)
        self.cos_act = alloc("lva/cos_act", [TILE, C.HEAD_DIM], ttnn.bfloat16)
        self.sin_act = alloc("lva/sin_act", [TILE, C.HEAD_DIM], ttnn.bfloat16)
        self.act_mask = alloc("lva/act_mask", [TILE, C.ACTION_DIM_PAD], ttnn.bfloat16)

        self.upload_time_s = time.perf_counter() - t0
        self._vid_sched_key: Optional[Tuple[int, float]] = None
        self._act_sched_key: Optional[Tuple[int, float]] = None
        self.vid_deltas: torch.Tensor = torch.zeros(1)
        self.act_deltas: torch.Tensor = torch.zeros(1)

    def upload_video_schedule(self, num_video_steps: int, snr_shift: float) -> torch.Tensor:
        """Precompute & upload compact Video MOD_TAB for runtime ``(num_video_steps, snr_shift)``."""
        import ttnn

        n = int(num_video_steps)
        if not 1 <= n <= C.MAX_VIDEO_STEPS:
            raise ValueError(f"num_video_steps={n} outside 1..{C.MAX_VIDEO_STEPS}")
        key = (n, float(snr_shift))
        if self._vid_sched_key == key:
            return self.vid_deltas
        _, timesteps, deltas = C.compute_flow_match_schedule(n, shift=float(snr_shift))
        # Append t=0.0 at index n for the clean pred-KV pass!
        ts_plus0 = torch.cat([timesteps, torch.zeros(1, dtype=torch.float32)], dim=0)
        tab = self.weights.precompute_mod_table_packed(ts_plus0, action_mode=False)  # [n+1, 31, 96, 32, 32]
        full = torch.zeros(C.MAX_VIDEO_STEPS + 1, C.NUM_LAYERS + 1, C.D_T, TILE, TILE, dtype=torch.bfloat16)
        full[: n + 1] = tab
        ht = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht, self.mod_vid)
        self._vid_sched_key = key
        self.vid_deltas = deltas
        return deltas

    def upload_action_schedule(self, num_action_steps: int, action_snr_shift: float) -> torch.Tensor:
        """Precompute & upload compact Action MOD_TAB for runtime ``(num_action_steps, action_snr_shift)``."""
        import ttnn

        n = int(num_action_steps)
        if not 1 <= n <= C.MAX_ACTION_STEPS:
            raise ValueError(f"num_action_steps={n} outside 1..{C.MAX_ACTION_STEPS}")
        key = (n, float(action_snr_shift))
        if self._act_sched_key == key:
            return self.act_deltas
        _, timesteps, deltas = C.compute_flow_match_schedule(n, shift=float(action_snr_shift))
        tab = self.weights.precompute_mod_table_packed(timesteps, action_mode=True)  # [n, 31, 96, 32, 32]
        full = torch.zeros(C.MAX_ACTION_STEPS, C.NUM_LAYERS + 1, C.D_T, TILE, TILE, dtype=torch.bfloat16)
        full[:n] = tab
        ht = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht, self.mod_act)
        self._act_sched_key = key
        self.act_deltas = deltas
        return deltas


def _has_llk_in1_column_stride() -> bool:
    for root in (os.environ.get("TT_METAL_HOME"), os.environ.get("TT_METAL_RUNTIME_ROOT")):
        if not root:
            continue
        hdr = Path(root) / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_unpack_AB_matmul_api.h"
        if hdr.is_file():
            return "llk_unpack_AB_matmul_set_in1_column_stride" in hdr.read_text(errors="ignore")
    try:
        import ttnn

        for base in Path(ttnn.__file__).resolve().parents[:4]:
            hdr = base / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_unpack_AB_matmul_api.h"
            if hdr.is_file():
                return "llk_unpack_AB_matmul_set_in1_column_stride" in hdr.read_text(errors="ignore")
    except Exception:
        pass
    return True


class WanDiTStageProgram:
    """One specialized persistent ``ttnn.generic_op`` stage for LingBot-VA."""

    def __init__(
        self,
        device,
        shared: WanDiTWeightsOnDevice,
        preset: C.LingBotVACompiledPreset,
        *,
        stage_name: str,
        mt: int,
        b_cfg: int,
        action_mode: int,
        kv_commit: int,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.stage_name = stage_name
        self.ncol = preset.grid_x
        self.mt = int(mt)
        self.b_cfg = int(b_cfg)
        self.action_mode = int(action_mode)
        self.kv_commit = int(kv_commit)

        # Arena covers max(K_FF1 = 400 KB w/ W_SLOTS=4 + 2*5*MT CB_PART, K_ATTN1 = 330 KB w/ 4-way Split-K)
        self.arena_bytes = 425_984

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x,
            y,
            y * self.ncol + x,
            hub[0],
            hub[1],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _select_stage_tensors(self) -> Dict[str, Any]:
        sh = self.shared
        if self.action_mode == 0:
            return {
                "ctrl": sh.ctrl_vcom if self.kv_commit else sh.ctrl_vid,
                "noise": sh.noise_vid,
                "xt": sh.xt_vid,
                "out": sh.out_vid,
                "cos": sh.cos_vid,
                "sin": sh.sin_vid,
                "mod_tab": sh.mod_t0_vid if self.kv_commit else sh.mod_vid,
                "win": sh.win_vid,
                "bin": sh.bin_vid,
                "wout": sh.wout_vid,
                "bout": sh.bout_vid,
            }
        return {
            "ctrl": sh.ctrl_acom if self.kv_commit else sh.ctrl_act,
            "noise": sh.noise_act,
            "xt": sh.xt_act,
            "out": sh.out_act,
            "cos": sh.cos_act,
            "sin": sh.sin_act,
            "mod_tab": sh.mod_t0_act if self.kv_commit else sh.mod_act,
            "win": sh.win_act,
            "bin": sh.bin_act,
            "wout": sh.wout_act,
            "bout": sh.bout_act,
        }

    def _common_args(self) -> List[int]:
        sh = self.shared
        st = self._select_stage_tensors()
        addr = lambda t: int(t.buffer_address())
        return [
            addr(st["ctrl"]),
            addr(st["noise"]),
            addr(st["xt"]),
            addr(st["out"]),
            addr(sh.q_buf),
            addr(sh.k_cache),
            addr(sh.v_cache),
            addr(sh.kv_mask),
            addr(sh.k_txt),
            addr(sh.v_txt),
            addr(sh.txt_mask),
            addr(st["cos"]),
            addr(st["sin"]),
            addr(st["mod_tab"]),
            addr(sh.act_mask),
            addr(sh.lvec),
            addr(st["win"]),
            addr(st["bin"]),
            addr(st["wout"]),
            addr(st["bout"]),
            addr(sh.consts),
            *[addr(t) for t in sh.wl],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
        ]

    def io_tensors(self) -> List[Any]:
        sh = self.shared
        st = self._select_stage_tensors()
        return [
            st["ctrl"],
            st["noise"],
            st["xt"],
            st["out"],
            sh.q_buf,
            sh.k_cache,
            sh.v_cache,
            sh.kv_mask,
            sh.k_txt,
            sh.v_txt,
            sh.txt_mask,
            st["cos"],
            st["sin"],
            st["mod_tab"],
            sh.act_mask,
            sh.lvec,
            st["win"],
            st["bin"],
            st["wout"],
            st["bout"],
            sh.consts,
            *sh.wl,
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        cbs = [
            cbd(CST_N * T16, CB_CONST, bf16, T16),
            cbd(SYNC_ALLOC, CB_SYNC, bf16, SYNC_ALLOC),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W8, bfp8, T8),
            cbd(T8, CB_O8, bfp8, T8),
        ]
        # Virtual descriptors (each re-pointed into CB_ARENA at runtime; NEVER alias across distinct producer/mode groups!)
        for idx in (CB_W16, CB_S16, CB_O16):
            cbs.append(cbd(T16, idx, bf16, T16))
        cbs.append(
            ttnn.CBDescriptor(
                total_size=T16,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=bf16, page_size=T16)
                    for idx in (CB_Q, CB_KV, CB_PEER)
                ],
            )
        )
        cbs.append(
            ttnn.CBDescriptor(
                total_size=T16,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=bf16, page_size=T16)
                    for idx in (CB_SS, CB_M)
                ],
            )
        )
        # Distinct fp32 descriptors for Default-unpack (FPU operand) vs UnpackToDestFp32 CBs
        for idx in (CB_X32, CB_STAT, CB_O32, CB_SUM, CB_S32):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(
            ttnn.CBDescriptor(
                total_size=T32,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fp32, page_size=T32)
                    for idx in (CB_PART, CB_TMP, CB_OACC, CB_OCUR, CB_MACC, CB_LACC, CB_MCUR)
                ],
            )
        )
        # Static L1 arenas & persistent owner buffers (bfp8 CB_ACT/CB_XLOC/CB_FF cuts K-block NoC traffic by 1.88x!)
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        cbs.append(cbd(3 * C.K_BLOCK * self.mt * T8, CB_ACT, bfp8, T8))
        cbs.append(cbd(2 * self.mt * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(self.mt * T8, CB_XLOC, bfp8, T8))
        # Aliased CB_FF (5*MT bfp8) & CB_QK (2*MT fp32): lcm(1088, 4096) = 69,632 B (64 bfp8 tiles, 17 fp32 tiles)!
        ff_bytes = 69_632
        cbs.append(
            ttnn.CBDescriptor(
                total_size=ff_bytes,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_FF, data_format=bfp8, page_size=T8),
                    ttnn.CBFormatDescriptor(buffer_index=CB_QK, data_format=fp32, page_size=T32),
                ],
            )
        )
        cbs.append(cbd(2 * self.mt * T32, CB_STAT_MC, fp32, T32))
        return cbs

    def program(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            f32_bits(C.LN_EPS),
            f32_bits(1.0 / float(C.HIDDEN_DIM)),
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.shared.xt_vid).get_compile_time_args(),
        ]
        common = self._common_args()
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [y * self.ncol + x]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        # Strictly ONLY copy_tile (load) fp32 CBs have UnpackToDestFp32!
        # CB_X32 & CB_STAT remain Default so FPU matmul (mm_f / mm_col_acc) works cleanly!
        for idx in (
            CB_S32,
            CB_PART,
            CB_TMP,
            CB_OACC,
            CB_OCUR,
            CB_MACC,
            CB_LACC,
            CB_MCUR,
            CB_XRES,
            CB_QK,
            CB_STAT_MC,
        ):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("LVA_NCOL", str(self.ncol)),
            ("LVA_MT", str(self.mt)),
            ("LVA_B_CFG", str(self.b_cfg)),
            ("LVA_ACTION_MODE", str(self.action_mode)),
            ("LVA_KV_COMMIT", str(self.kv_commit)),
            ("LVA_MM_FID", str(self.preset.mm_fidelity)),
            ("LVA_ATT_FID", str(self.preset.att_fidelity)),
        ]
        trisc_defines = list(defines)
        if not _has_llk_in1_column_stride():
            trisc_defines.append(
                (
                    "llk_unpack_AB_matmul_set_in1_column_stride(cb,st)",
                    "((void)(TT_SETDMAREG(0,LOWER_HALFWORD(get_local_cb_interface(get_operand_id(cb)).fifo_page_size*(st)),0,LO_16(p_gpr_unpack::TILE_SIZE_A))))",
                )
            )
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LVA_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LVA_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LVA_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_t,
                common_runtime_args=[],
                defines=trisc_defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def run(self) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(), self.program())
