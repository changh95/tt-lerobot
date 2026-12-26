"""Multi-Chip Tensor-Parallel Wan2.2-5B DiT persistent mesh stages (``TP=2`` ``1x2`` & ``TP=4`` ``1x4`` / ``2x2``-hybrid).

Four modular persistent ``ttnn.generic_op`` mesh programs sharing ONE sharded 30-layer bfp8 weight arena
(``2.30 GB/chip`` for ``TP=2``, ``1.15 GB/chip`` for ``TP=4``) and ONE head-sharded streaming bfp8 KV cache
(``0.49 GB/chip`` for ``TP=2``, ``0.25 GB/chip`` for ``TP=4``), captured in sealed Metal traces:
  1. ``LVA_TP_VIDEO_LOOP``    (``MT=8, B_CFG=2, ACTION_MODE=0, KV_COMMIT=0``)
  2. ``LVA_TP_ACTION_LOOP``   (``MT=1, B_CFG=1, ACTION_MODE=1, KV_COMMIT=0``)
  3. ``LVA_TP_VIDEO_COMMIT``  (``MT=8, B_CFG=2, ACTION_MODE=0, KV_COMMIT=1``)
  4. ``LVA_TP_ACTION_COMMIT`` (``MT=2, B_CFG=2, ACTION_MODE=1, KV_COMMIT=1``)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import TILE, f32_bits
from tt_lerobot.megakernel.fabric_tp.mesh import (
    DramHalves,
    MeshPersistentBufferRegistry,
    SenderSpec,
    allocate_tp_epoch_counters,
    build_mesh_program,
    discover_mesh_dram_halves,
    sender_specs_for_tp,
    setup_tp_fabric_connections,
    upload_replicated_mesh_tensor,
    upload_sharded_bank_striped_arena,
    upload_sharded_mesh_tensor,
)
from tt_lerobot.megakernel.lingbot_va import config as C
from tt_lerobot.megakernel.lingbot_va.dit_program import (
    CB_ACT,
    CB_ARENA,
    CB_CONST,
    CB_FF,
    CB_KV,
    CB_LACC,
    CB_M,
    CB_MACC,
    CB_MCUR,
    CB_O8,
    CB_O16,
    CB_O32,
    CB_OACC,
    CB_OCUR,
    CB_OPD,
    CB_PART,
    CB_PEER,
    CB_Q,
    CB_QK,
    CB_S16,
    CB_S32,
    CB_SS,
    CB_STAT,
    CB_STAT_MC,
    CB_SUM,
    CB_SYNC,
    CB_TMP,
    CB_W8,
    CB_W16,
    CB_X32,
    CB_XLOC,
    CB_XRES,
    CST_N,
    CTRL_WORDS,
    OPD_BYTES,
    T8,
    T16,
    T32,
    build_ctrl_tensor,
)
from tt_lerobot.megakernel.lingbot_va.weights import (
    LingBotVAFoldedWeights,
    pack_kblock_regions,
    row_bcast_tiles,
    w_tiles,
)
from .config import LingBotVATPCompiledPreset
from .weights import pack_layer_tp_arenas_all_chips, pack_layer_tp_vec_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LVA_TP_KERNELS = {r: str(KDIR / f"lva_tp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

SYNC_ALLOC = 1536  # must match lva_tp_defs.hpp!


def _make_constants_mesh(mesh: Any) -> Any:
    import ttnn

    ct = torch.zeros(CST_N, TILE, TILE, dtype=torch.float32)
    ct[0] = 1.0
    ct[1] = torch.eye(TILE)
    ct[2] = 0.0
    ct[3][:, 0] = 1.0
    ct[4][:, 1] = 1.0
    ct[5][0, :] = 1.0
    ct[6][8, :] = 1.0
    for k in range(6):
        ct[7 + k][:, k] = 1.0
        ct[13 + k][:, 6 + k] = 1.0
        ct[19 + k][:4, 6 + k] = 1.0
        ct[19 + k][4:, k] = 1.0
    ct[25][:, C.ACT_TOKENS_PER_CHUNK :] = C.MASK_NEG
    for k in range(16):
        ct[26 + k][k, :] = 1.0
    return upload_replicated_mesh_tensor(
        mesh,
        ct.to(torch.bfloat16).reshape(-1, TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class WanDiTTPWeightsOnDevice:
    """All TP-sharded 30-layer bfp8 arenas, head-sharded KV cache, epoch counters, & persistent I/O buffers."""

    def __init__(
        self,
        mesh: Any,
        weights: LingBotVAFoldedWeights,
        registry: MeshPersistentBufferRegistry,
        *,
        tp_size: int = 2,
        ncol: int = 11,
        halves: Optional[List[DramHalves]] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.mesh = mesh
        self.weights = weights
        self.tp_size = int(tp_size)
        self.ncol = int(ncol)
        self.n_heads_tp = C.NUM_HEADS // self.tp_size
        self.halves = halves if halves is not None else discover_mesh_dram_halves(mesh, ncol=self.ncol)
        assert len(self.halves) == self.tp_size
        # Dedicated idle Row-9 senders at x = 5, 6 (TP=2) or x = 5, 6, 7, 8 (TP=4)!
        self.sender_specs: List[SenderSpec] = sender_specs_for_tp(self.tp_size, wf_y=9, x0=5)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # 0. Persistent monotonic L1 epoch counters shared across all 4 DiT stages!
        self.tp_counters = registry.register(
            "lva_tp/counters",
            allocate_tp_epoch_counters(mesh, self.sender_specs),
            require_uniform=True,
        )

        # 1. Upload 30-layer TP-sharded West/East 4-bank-rotated bfp8 arenas (per-chip west_banks/east_banks!)
        self.wl: List[Any] = []
        for l, lay in enumerate(weights.layers):
            per_chip_arenas = pack_layer_tp_arenas_all_chips(
                lay, self.tp_size, halves=self.halves, ncol=self.ncol
            )
            self.wl.append(
                registry.register(
                    f"lva_tp/wl_{l}",
                    upload_sharded_bank_striped_arena(mesh, per_chip_arenas, dtype=ttnn.bfloat8_b),
                    require_uniform=True,
                )
            )
            del per_chip_arenas

        # 2. Per-chip sharded bias & norm vectors [30 * 96 * 15 * 32, 32] bf16
        lvec_shards = [
            pack_layer_tp_vec_tiles(weights.layers, c, self.tp_size).unsqueeze(0)
            for c in range(self.tp_size)
        ]
        self.lvec = registry.register(
            "lva_tp/lvec",
            upload_sharded_mesh_tensor(
                mesh, lvec_shards, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram
            ),
            require_uniform=True,
        )
        del lvec_shards

        # 3. Video & Action input/output projections (replicated across chips)
        def pack_win(w_kn: torch.Tensor) -> torch.Tensor:
            wt = w_tiles(w_kn)
            return pack_kblock_regions([[wt[:, n] for n in range(C.D_T)]], dtype=torch.bfloat16)

        def pack_wout(w_kn: torch.Tensor) -> torch.Tensor:
            wt = w_tiles(w_kn)
            k_in = wt.shape[1]
            items = [wt[q * C.K_BLOCK : (q + 1) * C.K_BLOCK, col] for q in range(C.N_KB_D) for col in range(k_in)]
            return pack_kblock_regions([items], dtype=torch.bfloat16)

        def up_rep_arena(name: str, arena: torch.Tensor):
            return registry.register(
                name,
                upload_sharded_bank_striped_arena(mesh, [arena] * self.tp_size, dtype=ttnn.bfloat16),
                require_uniform=True,
            )

        def up_rep_bf16(name: str, t: torch.Tensor):
            return registry.register(
                name,
                upload_replicated_mesh_tensor(
                    mesh, t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram
                ),
                require_uniform=True,
            )

        self.win_vid = up_rep_arena("lva_tp/win_vid", pack_win(weights.w_patch_emb))
        self.bin_vid = up_rep_bf16("lva_tp/bin_vid", row_bcast_tiles(weights.b_patch_emb).reshape(-1, TILE))
        self.wout_vid = up_rep_arena("lva_tp/wout_vid", pack_wout(weights.w_proj_out))
        self.bout_vid = up_rep_bf16("lva_tp/bout_vid", row_bcast_tiles(weights.b_proj_out).reshape(-1, TILE))

        self.win_act = up_rep_arena("lva_tp/win_act", pack_win(weights.w_action_emb))
        self.bin_act = up_rep_bf16("lva_tp/bin_act", row_bcast_tiles(weights.b_action_emb).reshape(-1, TILE))
        self.wout_act = up_rep_arena("lva_tp/wout_act", pack_wout(weights.w_action_proj_out))
        self.bout_act = up_rep_bf16("lva_tp/bout_act", row_bcast_tiles(weights.b_action_proj_out).reshape(-1, TILE))

        self.consts = registry.register("lva_tp/consts", _make_constants_mesh(mesh), require_uniform=True)

        def alloc(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, mesh, dram),
                require_uniform=True,
            )

        def alloc_ctrl(name: str):
            return registry.register(
                name,
                upload_replicated_mesh_tensor(
                    mesh,
                    torch.zeros(1, CTRL_WORDS, dtype=torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=dram,
                ),
                require_uniform=True,
            )

        # 4. Head-sharded streaming bfp8 KV cache (30 x 2 x N_HEADS_TP x 80 x 32 x 128 bfp8 -> 0.49 GB/chip on TP=2!)
        kv_rows = C.NUM_LAYERS * 2 * self.n_heads_tp * C.MAX_KV_TILES * TILE
        self.k_cache = alloc("lva_tp/k_cache", [kv_rows, C.HEAD_DIM], ttnn.bfloat8_b)
        self.v_cache = alloc("lva_tp/v_cache", [kv_rows, C.HEAD_DIM], ttnn.bfloat8_b)
        self.kv_mask = alloc("lva_tp/kv_mask", [TILE, TILE], ttnn.bfloat16)

        # 5. Head-sharded pad-collapsed Text Cross-Attention KV (30 x 2 x N_HEADS_TP x 64 x 128 bf16)
        txt_rows = C.NUM_LAYERS * 2 * self.n_heads_tp * C.TXT_KV_SLOTS
        self.k_txt = alloc("lva_tp/k_txt", [txt_rows, C.HEAD_DIM], ttnn.bfloat16)
        self.v_txt = alloc("lva_tp/v_txt", [txt_rows, C.HEAD_DIM], ttnn.bfloat16)
        self.txt_mask = alloc("lva_tp/txt_mask", [2 * TILE, C.TXT_KV_SLOTS], ttnn.bfloat16)

        # 6. Head-sharded Q scratch
        self.q_buf = alloc("lva_tp/q_buf", [2 * self.n_heads_tp * C.VID_MT_SINGLE * TILE, C.HEAD_DIM], ttnn.bfloat16)

        # 7. Compact 1-tile modulation tables (replicated across chips)
        self.mod_vid = alloc(
            "lva_tp/mod_vid", [(C.MAX_VIDEO_STEPS + 1) * (C.NUM_LAYERS + 1) * C.D_T * TILE, TILE], ttnn.bfloat16
        )
        self.mod_act = alloc(
            "lva_tp/mod_act", [C.MAX_ACTION_STEPS * (C.NUM_LAYERS + 1) * C.D_T * TILE, TILE], ttnn.bfloat16
        )
        t0_v = weights.precompute_mod_table_packed(torch.zeros(1), action_mode=False).reshape(-1, TILE).contiguous()
        t0_a = weights.precompute_mod_table_packed(torch.zeros(1), action_mode=True).reshape(-1, TILE).contiguous()
        self.mod_t0_vid = up_rep_bf16("lva_tp/mod_t0_vid", t0_v)
        self.mod_t0_act = up_rep_bf16("lva_tp/mod_t0_act", t0_a)

        # 8. Fixed-address per-stage CTRL blocks & I/O buffers
        self.ctrl_vid = alloc_ctrl("lva_tp/ctrl_vid")
        self.ctrl_act = alloc_ctrl("lva_tp/ctrl_act")
        self.ctrl_vcom = alloc_ctrl("lva_tp/ctrl_vcom")
        self.ctrl_acom = alloc_ctrl("lva_tp/ctrl_acom")

        self.noise_vid = alloc("lva_tp/noise_vid", [C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM], ttnn.float32)
        self.xt_vid = alloc("lva_tp/xt_vid", [C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM], ttnn.float32)
        self.out_vid = alloc("lva_tp/out_vid", [C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM], ttnn.float32)

        self.noise_act = alloc("lva_tp/noise_act", [TILE, C.ACTION_DIM_PAD], ttnn.float32)
        self.xt_act = alloc("lva_tp/xt_act", [TILE, C.ACTION_DIM_PAD], ttnn.float32)
        self.out_act = alloc("lva_tp/out_act", [TILE, C.ACTION_DIM_PAD], ttnn.float32)

        self.cos_vid = alloc("lva_tp/cos_vid", [C.VID_TOKENS_PER_CHUNK, C.HEAD_DIM], ttnn.bfloat16)
        self.sin_vid = alloc("lva_tp/sin_vid", [C.VID_TOKENS_PER_CHUNK, C.HEAD_DIM], ttnn.bfloat16)
        self.cos_act = alloc("lva_tp/cos_act", [TILE, C.HEAD_DIM], ttnn.bfloat16)
        self.sin_act = alloc("lva_tp/sin_act", [TILE, C.HEAD_DIM], ttnn.bfloat16)
        self.act_mask = alloc("lva_tp/act_mask", [TILE, C.ACTION_DIM_PAD], ttnn.bfloat16)

        self.upload_time_s = time.perf_counter() - t0
        self._vid_sched_key: Optional[Tuple[int, float]] = None
        self._act_sched_key: Optional[Tuple[int, float]] = None
        self.vid_deltas: torch.Tensor = torch.zeros(1)
        self.act_deltas: torch.Tensor = torch.zeros(1)

    def upload_video_schedule(self, num_video_steps: int, snr_shift: float) -> torch.Tensor:
        import ttnn

        n = int(num_video_steps)
        if not 1 <= n <= C.MAX_VIDEO_STEPS:
            raise ValueError(f"num_video_steps={n} outside 1..{C.MAX_VIDEO_STEPS}")
        key = (n, float(snr_shift))
        if self._vid_sched_key == key:
            return self.vid_deltas
        _, timesteps, deltas = C.compute_flow_match_schedule(n, shift=float(snr_shift))
        ts_plus0 = torch.cat([timesteps, torch.zeros(1, dtype=torch.float32)], dim=0)
        tab = self.weights.precompute_mod_table_packed(ts_plus0, action_mode=False)
        full = torch.zeros(C.MAX_VIDEO_STEPS + 1, C.NUM_LAYERS + 1, C.D_T, TILE, TILE, dtype=torch.bfloat16)
        full[: n + 1] = tab
        ht = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht, self.mod_vid)
        self._vid_sched_key = key
        self.vid_deltas = deltas
        return deltas

    def upload_action_schedule(self, num_action_steps: int, action_snr_shift: float) -> torch.Tensor:
        import ttnn

        n = int(num_action_steps)
        if not 1 <= n <= C.MAX_ACTION_STEPS:
            raise ValueError(f"num_action_steps={n} outside 1..{C.MAX_ACTION_STEPS}")
        key = (n, float(action_snr_shift))
        if self._act_sched_key == key:
            return self.act_deltas
        _, timesteps, deltas = C.compute_flow_match_schedule(n, shift=float(action_snr_shift))
        tab = self.weights.precompute_mod_table_packed(timesteps, action_mode=True)
        full = torch.zeros(C.MAX_ACTION_STEPS, C.NUM_LAYERS + 1, C.D_T, TILE, TILE, dtype=torch.bfloat16)
        full[:n] = tab
        ht = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht, self.mod_act)
        self._act_sched_key = key
        self.act_deltas = deltas
        return deltas


class WanDiTTPStageProgram:
    """One specialized persistent multi-chip ``ttnn.generic_op`` DiT stage for ``lingbot_va_tp``."""

    def __init__(
        self,
        mesh: Any,
        shared: WanDiTTPWeightsOnDevice,
        preset: LingBotVATPCompiledPreset,
        *,
        stage_name: str,
        mt: int,
        b_cfg: int,
        action_mode: int,
        kv_commit: int,
        ar_fp32: bool = False,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.shared = shared
        self.preset = preset
        self.stage_name = stage_name
        self.tp_size = preset.tp_size
        self.ncol = preset.grid_x
        self.mt = int(mt)
        self.b_cfg = int(b_cfg)
        self.action_mode = int(action_mode)
        self.kv_commit = int(kv_commit)
        self.ar_fp32 = 1 if ar_fp32 else 0

        # Exact L1 arena + double-buffered AllReduce sanctuary band sizing:
        #   MT=8 (Video): max op layout = 232 KB; AR_TOTAL = 2 * TP * 8 * (4096 if fp32 else 2048)
        #   MT=1 (Action Loop, 8-way Split-K): max op layout = 427 KB; AR_TOTAL = 2 * TP * 4096
        #   MT=2 (Action Commit, 4-way Split-K): max op layout = 280 KB; AR_TOTAL = 2 * TP * 4096
        ar_tile_b = T32 if self.ar_fp32 else T16
        self.ar_total_bytes = 2 * self.tp_size * self.mt * ar_tile_b
        if self.action_mode == 1 and self.b_cfg == 1:
            base_scratch = 376_832  # 368 KB (> 358 KB 5-way Split-K K_ATTN1)
        elif self.action_mode == 1 and self.b_cfg == 2:
            base_scratch = 360_448  # 352 KB (> 334.1 KB 4-way Split-K K_ATTN1)
        else:
            base_scratch = 262_144  # 256 KB (> 246.3 KB Video K_QKV1 / 235.8 KB K_ATTN1)
        self.ar_sanctuary_off = base_scratch
        self.arena_bytes = base_scratch + self.ar_total_bytes

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int, spec_by_xy: Dict[Tuple[int, int], SenderSpec]) -> List[int]:
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        sp = spec_by_xy.get((x, y))
        if sp is not None:
            peer_sp = self.shared.sender_specs[sp.peer_sender_idx]
            px, py = self._noc[(peer_sp.core_x, peer_sp.core_y)]
        else:
            px, py = 0, 0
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
            int(self.shared.tp_counters.buffer_address()),
            px,
            py,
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
            sh.tp_counters,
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
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        cbs.append(cbd(3 * C.K_BLOCK * self.mt * T8, CB_ACT, bfp8, T8))
        cbs.append(cbd(2 * self.mt * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(self.mt * T8, CB_XLOC, bfp8, T8))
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

    def mesh_program(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        common = self._common_args()
        acc_ct = list(ttnn.TensorAccessorArgs(self.shared.xt_vid).get_compile_time_args())
        spec_by_xy = {(sp.core_x, sp.core_y): sp for sp in self.shared.sender_specs}

        modes = [ttnn.UnpackToDestMode.Default] * 64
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

        defines = [
            *list(ttnn.get_fabric_kernel_defines()),
            ("FT_STATEFUL_NONBLOCK", "1"),
            ("LVA_NCOL", str(self.ncol)),
            ("LVA_TP_SIZE", str(self.tp_size)),
            ("LVA_MT", str(self.mt)),
            ("LVA_B_CFG", str(self.b_cfg)),
            ("LVA_ACTION_MODE", str(self.action_mode)),
            ("LVA_KV_COMMIT", str(self.kv_commit)),
            ("LVA_AR_FP32", str(self.ar_fp32)),
            ("LVA_MM_FID", str(self.preset.mm_fidelity)),
            ("LVA_ATT_FID", str(self.preset.att_fidelity)),
        ]
        import os
        if os.environ.get("LVA_PROF", "0") == "1":
            defines.append(("LVA_PROF", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor

        entries: Dict[int, Any] = {}
        for c in range(self.tp_size):
            h = self.shared.halves[c]
            ct = [
                f32_bits(C.LN_EPS),
                f32_bits(1.0 / float(C.HIDDEN_DIM)),
                self.arena_bytes,
                int(c),
                self.ar_sanctuary_off,
                *[int(b) for b in h.west_banks],
                *[int(b) for b in h.east_banks],
                *acc_ct,
            ]
            rt_n = ttnn.RuntimeArgs()
            rt_b = ttnn.RuntimeArgs()
            rt_t = ttnn.RuntimeArgs()
            for x in range(self.ncol):
                for y in range(10):
                    ca = self._core_args(x, y, spec_by_xy)
                    rt_n[x][y] = list(ca)
                    rt_b[x][y] = list(ca)
                    rt_t[x][y] = [y * self.ncol + x]

            cc = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
                math_approx_mode=False,
            )
            cc.unpack_to_dest_mode = modes
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=LVA_TP_KERNELS["ncrisc"],
                    source_type=fp,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=rt_n,
                    common_runtime_args=common,
                    defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LVA_TP_KERNELS["brisc"],
                    source_type=fp,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=rt_b,
                    common_runtime_args=common,
                    defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LVA_TP_KERNELS["trisc"],
                    source_type=fp,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=rt_t,
                    common_runtime_args=[],
                    defines=defines,
                    config=cc,
                ),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
            pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())
            fab_map = setup_tp_fabric_connections(self.mesh, c, self.tp_size, pd, self.shared.sender_specs)
            for (fx, fy), fargs in fab_map.items():
                pd.kernels[1].runtime_args[fx][fy].extend(fargs)
            entries[c] = pd

        return build_mesh_program(entries, self.tp_size)

    def run(self) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(), self.mesh_program())
