# SPDX-License-Identifier: Apache-2.0
"""Stage 4 (``LW_ACTION_LOOP``) host driver: 30L ActionExpert (80 tokens, M_T=3) x runtime N Euler steps."""

from __future__ import annotations

import gc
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
from .. import config as C
from ..mk_vae.program import make_shared_constants
from ..preprocess import build_action_1d_rope_tables, build_action_mask_tiles
from ..weights import LongWAMFoldedWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LA_KERNELS = {r: str(KDIR / f"la_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match la_defs.hpp
CB_ACT, CB_W8, CB_W16, CB_S16, CB_PART, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5, 6
CB_STAT, CB_TOT, CB_MR, CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_ARENA = (
    7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
)
CB_XRES, CB_XT, CB_ROPE, CB_MSK, CB_CONST, CB_OPD, CB_SYNC = 18, 19, 20, 21, 22, 23, 24

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 1_114_112  # 1088 KB = 1024*1088 = 544*2048 = 272*4096
OPD_BYTES = 64
SYNC_BYTES = 1024
CTRL_WORDS = 32  # 128 B exact 64B alignment


def _pack_ct_items(w_kn: torch.Tensor, ct_dim: int) -> List[torch.Tensor]:
    wt = w_tiles(w_kn)
    kt, nt = wt.shape[0], wt.shape[1]
    assert nt % ct_dim == 0
    n_items = nt // ct_dim
    return [wt[:, i * ct_dim : (i + 1) * ct_dim].reshape(kt * ct_dim, TILE, TILE).contiguous() for i in range(n_items)]


def _pack_splitk_items(w_kn: torch.Tensor, n_kg: int) -> List[torch.Tensor]:
    wt = w_tiles(w_kn)
    kt, nt = wt.shape[0], wt.shape[1]
    assert kt % n_kg == 0
    k_per = kt // n_kg
    return [
        wt[kg * k_per : (kg + 1) * k_per, n].contiguous()
        for kg in range(n_kg)
        for n in range(nt)
    ]


class LongWAMActionWeightsOnDevice:
    """Packed Stage 4 (``LW_ACTION_LOOP``) 8-bank bfp8 arenas, biases, & runtime step_mod/CTRL buffers."""

    def __init__(
        self,
        device,
        weights: LongWAMFoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.weights = weights
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.we = []
        vec_chunks: List[torch.Tensor] = []
        for l, lay in enumerate(weights.action_layers):
            sa_qkv_items = (
                _pack_ct_items(lay.sa_q_w, 4)
                + _pack_ct_items(lay.sa_k_w, 4)
                + _pack_ct_items(lay.sa_v_w, 4)
            )
            sa_o_items = _pack_splitk_items(lay.sa_o_w, 3)
            ca_q_items = _pack_ct_items(lay.ca_q_w, 4)
            ca_o_items = _pack_splitk_items(lay.ca_o_w, 3)
            ff0_items = _pack_ct_items(lay.ffn0_w, 2)
            ff2_items = _pack_splitk_items(lay.ffn2_w, 2)

            arena = pack_direct_regions(
                [sa_qkv_items, sa_o_items, ca_q_items, ca_o_items, ff0_items, ff2_items],
                dtype=torch.bfloat16,
            )
            self.we.append(registry.register(f"la/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))
            del arena

            vec_chunks.extend([
                row_bcast_tiles(lay.sa_q_b),
                row_bcast_tiles(lay.sa_k_b),
                row_bcast_tiles(lay.sa_v_b),
                row_bcast_tiles(lay.sa_norm_q_w),
                row_bcast_tiles(lay.sa_norm_k_w),
                row_bcast_tiles(lay.sa_o_b),
                row_bcast_tiles(lay.norm2_w),
                row_bcast_tiles(lay.norm2_b),
                row_bcast_tiles(lay.ca_q_b),
                row_bcast_tiles(lay.ca_norm_q_w),
                row_bcast_tiles(lay.ca_o_b),
                row_bcast_tiles(lay.ffn0_b),
                row_bcast_tiles(lay.ffn2_b),
            ])

        vec_chunks.append(row_bcast_tiles(weights.a_enc_b))
        vec_chunks.append(row_bcast_tiles(weights.a_head_b))

        gc.collect()
        self.vec = registry.register(
            "la/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self.w_enc = registry.register(
            "la/w_enc",
            ttnn.from_torch(
                weights.a_enc_w.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self.w_head = registry.register(
            "la/w_head",
            ttnn.from_torch(
                weights.a_head_w.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )

        # 1D Action RoPE for 3 row tiles: for each row r in 0..2: [cos0, cos1, sin0, sin1] -> 12 tiles [384, 32]
        cos_a, sin_a = build_action_1d_rope_tables()  # each [96, 64]
        rope_tiles = []
        for r in range(C.ACTION_MT):
            rc = cos_a[r * TILE : (r + 1) * TILE]
            rs = sin_a[r * TILE : (r + 1) * TILE]
            rope_tiles.extend([rc[:, :32], rc[:, 32:64], rs[:, :32], rs[:, 32:64]])
        rope_t = torch.cat(rope_tiles, dim=0).to(torch.bfloat16).contiguous()
        self.rope = registry.register(
            "la/rope",
            ttnn.from_torch(rope_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )

        self.msk = registry.register(
            "la/msk",
            ttnn.from_torch(
                build_action_mask_tiles().reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("la/consts", make_shared_constants(device))

        self.step_mod = registry.register(
            "la/step_mod",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.A_LAYERS * 6 * C.A_DT * TILE, TILE]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.ctrl = registry.register(
            "la/ctrl",
            ttnn.from_torch(
                torch.zeros(1, CTRL_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self._schedule_cache: Dict[Tuple[int, float], Tuple[Any, Any]] = {}
        self._loaded_schedule: Optional[Tuple[int, float]] = None
        self.upload_s = time.perf_counter() - t0

    def ensure_schedule(self, num_steps: int = C.DEFAULT_NUM_STEPS, flow_shift: float = C.DEFAULT_FLOW_SHIFT) -> None:
        """Upload precomputed AdaLN step_mod & CTRL block with ZERO recompile & ZERO trace recapture!"""
        import ttnn

        ns = int(num_steps)
        sh = round(float(flow_shift), 6)
        if not 1 <= ns <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={ns} outside [1, {C.MAX_NUM_STEPS}]")
        key = (ns, sh)
        if self._loaded_schedule == key:
            return
        if key not in self._schedule_cache:
            sm, deltas = self.weights.precompute_action_step_mod(ns, sh)
            full = torch.zeros(C.MAX_NUM_STEPS, C.A_LAYERS, 6, C.A_DT, TILE, TILE, dtype=torch.bfloat16)
            sm_bf16 = sm.to(torch.bfloat16).reshape(ns, C.A_LAYERS, 6, C.A_DT, 1, TILE).expand(-1, -1, -1, -1, TILE, -1)
            full[:ns] = sm_bf16
            ht_mod = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ctrl = torch.zeros(CTRL_WORDS, dtype=torch.int64)
            ctrl[0] = ns
            for s in range(ns):
                ctrl[1 + s] = f32_bits(float(deltas[s].item()))
            ht_ctrl = ttnn.from_torch(
                ctrl.to(torch.uint32).view(torch.int32).reshape(1, CTRL_WORDS).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._schedule_cache[key] = (ht_mod, ht_ctrl)

        ht_mod, ht_ctrl = self._schedule_cache[key]
        ttnn.copy_host_to_device_tensor(ht_mod, self.step_mod)
        ttnn.copy_host_to_device_tensor(ht_ctrl, self.ctrl)
        self._loaded_schedule = key


class LongWAMActionLoopProgram:
    """Persistent Stage 4 ``ttnn.generic_op`` program (30L ActionExpert M_T=3 x runtime N Euler steps)."""

    def __init__(
        self,
        device,
        shared: LongWAMActionWeightsOnDevice,
        preset: C.LongWAMCompiledPreset,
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

        if corexy is not None:
            self.corexy = corexy
        else:
            xy_bytes = torch.zeros(256, dtype=torch.uint8)
            for y in range(10):
                for x in range(self.ncol):
                    lin = y * self.ncol + x
                    nx, ny = self._noc[(x, y)]
                    xy_bytes[lin] = nx
                    xy_bytes[128 + lin] = ny
            self.corexy = registry.register(
                "la/corexy",
                ttnn.from_torch(
                    xy_bytes.view(torch.uint32).reshape(1, 64).contiguous(),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            )
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_descriptor(self, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all):
        import ttnn

        sh = self.shared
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
            int(self.corexy.buffer_address()),
            *[int(a.buffer_address()) for a in sh.we],
        ]
        assert len(common) == 45, len(common)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cid in (CB_PART, CB_MR, CB_MF, CB_XRES, CB_XT):
            modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_ACT, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_PART, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_TOT, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MR, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=ttnn.bfloat16, page_size=ARENA_BYTES),
        ]

        def _cb(cid: int, dt, ps: int, cnt: int):
            return ttnn.CBDescriptor(
                total_size=ps * cnt, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            )

        cbs = [
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
            _cb(CB_XRES, ttnn.float32, T32, C.ACTION_MT),
            _cb(CB_XT, ttnn.float32, T32, C.ACTION_MT),
            _cb(CB_ROPE, ttnn.bfloat16, T16, C.ACTION_MT * 4),
            _cb(CB_MSK, ttnn.bfloat16, T16, 4),
            _cb(CB_CONST, ttnn.bfloat16, T16, 4),
            _cb(CB_OPD, ttnn.uint32, OPD_BYTES, 4),
            _cb(CB_SYNC, ttnn.uint32, SYNC_BYTES, 1),
        ]

        ct = [
            f32_bits(C.A_EPS),
            f32_bits(1.0 / float(C.A_HIDDEN)),
            f32_bits(1.0 / float(C.A_ATTN)),
        ] + list(ttnn.TensorAccessorArgs(noise_buf).get_compile_time_args())

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        hub2x, hub2y = self._noc[(self.ncol - 2, 9)]
        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = [
                    x, y, y * self.ncol + x, hubx, huby, hub2x, hub2y,
                    min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                ]

        fid_map = {2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid_map[self.preset.mm_fidelity],
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [
            ("LW_NCOL", str(self.ncol)),
            ("LW_MM_FID", str(self.preset.mm_fidelity)),
            ("LW_ATT_FID", str(self.preset.att_fidelity)),
            *list(getattr(self, "debug_defines", ())),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LA_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LA_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LA_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all):
        import ttnn

        sh = self.shared
        io = [
            sh.ctrl, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all,
            sh.step_mod, sh.vec, sh.w_enc, sh.w_head, sh.rope, sh.msk, sh.consts, self.corexy,
            *sh.we,
        ]
        ttnn.generic_op(io, self.build_descriptor(noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all))
        return actions_out
