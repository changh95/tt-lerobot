# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (``FASTWAM_ACTION_LOOP``) host driver: 3-Band Disjoint Linked Multi-Hub + 128-tile Weight Ring + L1 KV."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from .. import config as C
from ..mk_vae.program import make_shared_constants
from ..preprocess import build_action_1d_rope_tables, build_action_mixed_mask, build_context_cross_mask
from ..weights import FastWAMFoldedWeights, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
FA_KERNELS = {r: str(KDIR / f"fa_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match fa_defs.hpp
CB_W16, CB_S16, CB_PART, CB_STAT, CB_MR, CB_K, CB_V, CB_Q_PEER = 0, 1, 2, 3, 4, 5, 6, 7
CB_O16, CB_O8, CB_O32, CB_KV_L1, CB_Q, CB_SC, CB_M, CB_MF, CB_PF, CB_BIG = (
    8, 9, 10, 11, 12, 13, 14, 15, 16, 17
)
CB_W8, CB_XRES, CB_XT, CB_XN, CB_ACT, CB_ROPE, CB_MSK, CB_CONST, CB_CTRL, CB_VECL1, CB_SYNC = (
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
)

WID_HUB0, WID_HUB1, WID_HUB2, WID_IDLE = 96, 97, 98, 0xFF

T8, T16, T32 = 1088, 2048, 4096
WP_TILES = 16
WP_BYTES = WP_TILES * T8      # 17,408 B
BIG_BYTES = 11 * 69_632       # 765,952 B
CTRL_BYTES = 128
VECL1_BYTES = 51_200
SYNC_BYTES = 1024
VEC_SLOTS = 608
SM_SLOTS = C.A_LAYERS * 6     # 180


def _pack_core_streams(weights: FastWAMFoldedWeights) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Build ONE unified 8-bank bfp8 weight arena indexed by 3-Band worker ID ``wid`` (0..95).

    3-Band mapping (100% balanced across all 8 DRAM banks!):
      - SA QKV: Q = wid 0..23 (Band 0), K = wid 32..55 (Band 1), V = wid 64..87 (Band 2)
      - SA O / CA O: kg=0 wid 0..31, kg=1 wid 32..63, kg=2 wid 64..95
      - CA Q: wid = d*24 + h (0..95)
      - FF0 / FF2: wid 0..63 (Bands 0 & 1)
    """
    core_tiles: List[List[torch.Tensor]] = [[] for _ in range(96)]

    for lay in weights.action_layers:
        wt_q = w_tiles(lay.sa_q_w)  # [32, 96, 32, 32]
        wt_k = w_tiles(lay.sa_k_w)
        wt_v = w_tiles(lay.sa_v_w)
        for h in range(24):
            core_tiles[h].append(wt_q[:, h * 4 : (h + 1) * 4].reshape(128, TILE, TILE))
            core_tiles[32 + h].append(wt_k[:, h * 4 : (h + 1) * 4].reshape(128, TILE, TILE))
            core_tiles[64 + h].append(wt_v[:, h * 4 : (h + 1) * 4].reshape(128, TILE, TILE))

        wt_so = w_tiles(lay.sa_o_w)  # [96, 32, 32, 32]
        for kg in range(3):
            for n in range(32):
                core_tiles[kg * 32 + n].append(wt_so[kg * 32 : (kg + 1) * 32, n])

        wt_cq = w_tiles(lay.ca_q_w)  # [32, 96, 32, 32]
        for d in range(4):
            for h in range(24):
                core_tiles[d * 24 + h].append(wt_cq[:, h * 4 + d])

        wt_co = w_tiles(lay.ca_o_w)
        for kg in range(3):
            for n in range(32):
                core_tiles[kg * 32 + n].append(wt_co[kg * 32 : (kg + 1) * 32, n])

        wt_f0 = w_tiles(lay.ffn0_w)  # [32, 128, 32, 32]
        for p in range(64):
            core_tiles[p].append(wt_f0[:, p * 2 : (p + 1) * 2].reshape(64, TILE, TILE))

        wt_f2 = w_tiles(lay.ffn2_w)  # [128, 32, 32, 32]
        for kg in range(2):
            for n in range(32):
                core_tiles[kg * 32 + n].append(wt_f2[kg * 64 : (kg + 1) * 64, n])

    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    bank_cur_pages = [0] * N_DRAM_BANKS
    w_offs = [0] * 96
    w_pages = [0] * 96
    for wid in range(96):
        b = wid % N_DRAM_BANKS
        cat = torch.cat(core_tiles[wid], dim=0).to(torch.bfloat16).contiguous()
        assert cat.shape[0] % WP_TILES == 0, (wid, cat.shape[0])
        npages = cat.shape[0] // WP_TILES
        w_offs[wid] = bank_cur_pages[b] * WP_BYTES
        w_pages[wid] = npages
        bank_chunks[b].append(cat)
        bank_cur_pages[b] += npages
        core_tiles[wid] = []

    assert len(set(bank_cur_pages)) == 1, f"Bank imbalance: {bank_cur_pages}"
    arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
    return arena, w_offs, w_pages


def _pack_compact_vec(weights: FastWAMFoldedWeights) -> torch.Tensor:
    """Pack all biases & norm weights into compact 1-row [96, 608 * 32] bf16 indexed by 3-Band ``wid``."""
    out = torch.zeros(96, VEC_SLOTS, TILE, dtype=torch.bfloat16)
    for l, lay in enumerate(weights.action_layers):
        b0 = l * 20
        sq = lay.sa_q_b.reshape(24, 4, TILE)
        sk = lay.sa_k_b.reshape(24, 4, TILE)
        sv = lay.sa_v_b.reshape(24, 4, TILE)
        nq = lay.sa_norm_q_w.reshape(24, 4, TILE)
        nk = lay.sa_norm_k_w.reshape(24, 4, TILE)
        so = lay.sa_o_b.reshape(32, TILE)
        n3w = lay.norm3_w.reshape(32, TILE)
        n3b = lay.norm3_b.reshape(32, TILE)
        cq = lay.ca_q_b.reshape(24, 4, TILE)
        cnq = lay.ca_norm_q_w.reshape(24, 4, TILE)
        co = lay.ca_o_b.reshape(32, TILE)
        f0 = lay.ffn0_b.reshape(64, 2, TILE)
        f2 = lay.ffn2_b.reshape(32, TILE)

        for h in range(24):
            out[h, b0 + 0 : b0 + 4] = sq[h]
            out[h, b0 + 4 : b0 + 8] = nq[h]
            out[h, b0 + 12 : b0 + 16] = cnq[h]
            out[32 + h, b0 + 0 : b0 + 4] = sk[h]
            out[32 + h, b0 + 4 : b0 + 8] = nk[h]
            out[64 + h, b0 + 0 : b0 + 4] = sv[h]
        for n in range(32):
            out[n, b0 + 8] = so[n]
            out[n, b0 + 9] = n3w[n]
            out[n, b0 + 10] = n3b[n]
            out[n, b0 + 16] = co[n]
            out[n, b0 + 19] = f2[n]
        for d in range(4):
            for h in range(24):
                out[d * 24 + h, b0 + 11] = cq[h, d]
        for p in range(64):
            out[p, b0 + 17 : b0 + 19] = f0[p]

    enc_b = weights.a_enc_b.reshape(32, TILE)
    for n in range(32):
        out[n, C.A_LAYERS * 20] = enc_b[n]
    out[0, C.A_LAYERS * 20 + 1] = weights.a_head_b.reshape(TILE)
    return out.reshape(96, VEC_SLOTS * TILE).contiguous()


class FastWAMActionWeightsOnDevice:
    """Packed Stage 3 (``FASTWAM_ACTION_LOOP``) unified 8-bank bfp8 stream arena, compact VEC/step_mod & ctrl."""

    def __init__(
        self,
        device,
        weights: FastWAMFoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.weights = weights
        dram = ttnn.DRAM_MEMORY_CONFIG

        arena, self.w_offs, self.w_pages = _pack_core_streams(weights)
        self.we_all = registry.register("fa/we_all", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
        del arena
        gc.collect()

        vec_t = _pack_compact_vec(weights)
        self.vec = registry.register(
            "fa/vec",
            ttnn.from_torch(vec_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        del vec_t

        self.w_enc = registry.register(
            "fa/w_enc",
            ttnn.from_torch(
                weights.a_enc_w.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self.w_head = registry.register(
            "fa/w_head",
            ttnn.from_torch(
                weights.a_head_w.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )

        cos_a, sin_a = build_action_1d_rope_tables()
        rope_t = torch.cat([cos_a[:, :32], cos_a[:, 32:64], sin_a[:, :32], sin_a[:, 32:64]], dim=0).to(torch.bfloat16).contiguous()
        self.rope = registry.register(
            "fa/rope",
            ttnn.from_torch(rope_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )

        m_mix = build_action_mixed_mask()[:, 96:128]
        m_cross = build_context_cross_mask()[:, 128:160]
        self.msk = registry.register(
            "fa/msk",
            ttnn.from_torch(
                torch.cat([m_mix, m_cross], dim=0).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("fa/consts", make_shared_constants(device))

        self.step_mod = registry.register(
            "fa/step_mod",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.A_DT, SM_SLOTS * TILE]),
                ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, dram,
            ),
        )
        self.ctrl = registry.register(
            "fa/ctrl",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, CTRL_BYTES // 4]),
                ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, dram,
            ),
        )

        self._schedule_cache: Dict[Tuple[int, float], Tuple[Any, Any, List[int]]] = {}
        self._loaded_schedule: Optional[Tuple[int, float]] = None
        self._deltas_bits: List[int] = [0] * C.MAX_NUM_STEPS
        self.upload_s = time.perf_counter() - t0

    def ensure_schedule(self, num_steps: int, sigma_shift: float = C.DEFAULT_SIGMA_SHIFT) -> List[int]:
        import ttnn

        ns = int(num_steps)
        sh = round(float(sigma_shift), 6)
        if not 1 <= ns <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={ns} outside [1, {C.MAX_NUM_STEPS}]")
        key = (ns, sh)
        if self._loaded_schedule == key:
            return self._deltas_bits

        if key not in self._schedule_cache:
            sm, deltas = self.weights.precompute_action_step_mod(ns, sh)
            full = torch.zeros(C.MAX_NUM_STEPS, C.A_DT, C.A_LAYERS, 6, TILE, dtype=torch.bfloat16)
            sm_p = sm.to(torch.bfloat16).reshape(ns, C.A_LAYERS, 6, C.A_DT, TILE).permute(0, 3, 1, 2, 4)
            full[:ns] = sm_p
            ht_sm = ttnn.from_torch(
                full.reshape(C.MAX_NUM_STEPS * C.A_DT, SM_SLOTS * TILE).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            dbits = [f32_bits(float(deltas[s].item())) if s < ns else 0 for s in range(C.MAX_NUM_STEPS)]
            ctrl_arr = [ns] + dbits + [0] * (CTRL_BYTES // 4 - 1 - C.MAX_NUM_STEPS)
            ht_ctrl = ttnn.from_torch(
                torch.tensor([ctrl_arr], dtype=torch.int64).to(torch.uint32).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._schedule_cache[key] = (ht_sm, ht_ctrl, dbits)

        ht_sm, ht_ctrl, dbits = self._schedule_cache[key]
        ttnn.copy_host_to_device_tensor(ht_sm, self.step_mod)
        ttnn.copy_host_to_device_tensor(ht_ctrl, self.ctrl)
        self._deltas_bits = dbits
        self._loaded_schedule = key
        return dbits


class FastWAMActionLoopProgram:
    """Persistent Stage 3 ``ttnn.generic_op`` program (3-Band Disjoint Linked Multi-Hub, 1 trace for all N!)."""

    def __init__(
        self,
        device,
        shared: FastWAMActionWeightsOnDevice,
        preset: C.FastWAMCompiledPreset,
        registry: PersistentBufferRegistry,
        corexy: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

        # Map each logical (x, y) -> 3-Band wid (0..95 workers, 96..98 HUB0..2, 0xFF spares)
        # and build wid_xy lookup table [256 B]: bytes 0..127 = noc_x[wid], 128..255 = noc_y[wid]!
        self._wid: Dict[Tuple[int, int], int] = {}
        wid_xy = torch.zeros(256, dtype=torch.uint8)
        hub0_lin = 9 * self.ncol + (self.ncol - 1)
        for y in range(10):
            for x in range(self.ncol):
                lin = y * self.ncol + x
                if y < 9:
                    band = y // 3
                    blin = (y - band * 3) * self.ncol + x
                    w = (band * 32 + blin) if blin < 32 else WID_IDLE
                elif lin == hub0_lin:
                    w = WID_HUB0
                elif lin == hub0_lin - 1:
                    w = WID_HUB1
                elif lin == hub0_lin - 2:
                    w = WID_HUB2
                else:
                    w = WID_IDLE
                self._wid[(x, y)] = w
                if w < 128:
                    nx, ny = self._noc[(x, y)]
                    wid_xy[w] = nx
                    wid_xy[128 + w] = ny

        self.widxy = registry.register(
            "fa/widxy",
            ttnn.from_torch(
                wid_xy.view(torch.uint32).reshape(1, 64).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        )
        self.corexy = self.widxy
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_descriptor(
        self,
        noise_buf,
        actions_out,
        k_v_all,
        v_v_all,
        k_ac_all,
        v_ac_all,
        *,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
    ):
        import ttnn

        sh = self.shared
        sh.ensure_schedule(num_steps, sigma_shift)

        common = [
            int(sh.ctrl.buffer_address()),
            int(noise_buf.buffer_address()),
            int(actions_out.buffer_address()),
            int(k_v_all.buffer_address()),
            int(v_v_all.buffer_address()),
            int(k_ac_all.buffer_address()),
            int(v_ac_all.buffer_address()),
            int(sh.step_mod.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.w_enc.buffer_address()),
            int(sh.w_head.buffer_address()),
            int(sh.rope.buffer_address()),
            int(sh.msk.buffer_address()),
            int(sh.consts.buffer_address()),
            int(self.widxy.buffer_address()),
            int(sh.we_all.buffer_address()),
        ]
        assert len(common) == 16
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cid in (CB_PART, CB_MR, CB_MF, CB_XRES, CB_XT):
            modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32

        big_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_W16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_PART, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MR, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q_PEER, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_O32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV_L1, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_BIG, data_format=ttnn.bfloat16, page_size=BIG_BYTES),
        ]

        def _cb(cid: int, dt, ps: int, cnt: int):
            return ttnn.CBDescriptor(
                total_size=ps * cnt, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            )

        cbs = [
            ttnn.CBDescriptor(total_size=BIG_BYTES, core_ranges=cores, format_descriptors=big_fds),
            _cb(CB_W8, ttnn.bfloat8_b, T8, 128),      # 139,264 B (8-slot continuous ring -> full SA_QKV prefetch!)
            _cb(CB_XRES, ttnn.float32, T32, 1),
            _cb(CB_XT, ttnn.float32, T32, 1),
            _cb(CB_XN, ttnn.bfloat16, T16, 32),      # 64 KB
            _cb(CB_ACT, ttnn.bfloat16, T16, 64),     # 128 KB (Band-local CTX[32] / H[64]!)
            _cb(CB_ROPE, ttnn.bfloat16, T16, 4),
            _cb(CB_MSK, ttnn.bfloat16, T16, 2),
            _cb(CB_CONST, ttnn.bfloat16, T16, 4),
            _cb(CB_CTRL, ttnn.uint32, CTRL_BYTES, 1),
            _cb(CB_VECL1, ttnn.bfloat16, VECL1_BYTES, 1),
            _cb(CB_SYNC, ttnn.uint32, SYNC_BYTES, 1),
        ]

        ct = [
            f32_bits(C.A_EPS),
            f32_bits(1.0 / float(C.A_HIDDEN)),
            f32_bits(1.0 / float(C.A_ATTN)),
        ] + list(ttnn.TensorAccessorArgs(noise_buf).get_compile_time_args())

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]

        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                lin = y * self.ncol + x
                w = self._wid[(x, y)]
                wo = sh.w_offs[w] if w < 96 else 0
                wp = sh.w_pages[w] if w < 96 else 0
                rt[x][y] = [
                    x, y, lin, w,
                    min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                    wo, wp,
                    *nocy,
                ]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [
            ("FW_NCOL", str(self.ncol)),
            ("FA_MM_FID", "2"),
            ("FA_ATT_FID", "2"),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=FA_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=FA_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=FA_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(
        self,
        noise_buf,
        actions_out,
        k_v_all,
        v_v_all,
        k_ac_all,
        v_ac_all,
        *,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
    ):
        import ttnn

        sh = self.shared
        io = [
            sh.ctrl, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all,
            sh.step_mod, sh.vec, sh.w_enc, sh.w_head, sh.rope, sh.msk, sh.consts, self.widxy,
            sh.we_all,
        ]
        ttnn.generic_op(
            io,
            self.build_descriptor(
                noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all,
                num_steps=num_steps, sigma_shift=sigma_shift,
            ),
        )
        return actions_out
