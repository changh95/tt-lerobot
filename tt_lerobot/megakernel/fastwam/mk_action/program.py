# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (``FASTWAM_ACTION_LOOP``) host driver: 30L ActionDiT x runtime N Euler steps (M=1 tile, L1-resident!)."""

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
from ..weights import FastWAMFoldedWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
FA_KERNELS = {r: str(KDIR / f"fa_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match fa_defs.hpp
CB_W8, CB_W16, CB_S16, CB_PART, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5
CB_STAT, CB_TOT, CB_MR, CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_ARENA = 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
CB_XRES, CB_XT, CB_XN, CB_CTX, CB_H, CB_ROPE, CB_MSK, CB_CONST, CB_OPD, CB_SYNC = 17, 18, 19, 20, 21, 22, 23, 24, 25, 26

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 348_160  # 340 KB = 320*1088 = 170*2048 = 85*4096
OPD_BYTES = 256
SYNC_BYTES = 1024


def _pack_ct_items(w_kn: torch.Tensor, ct_dim: int) -> List[torch.Tensor]:
    """Pack ``[K, N]`` into ``N_t // ct_dim`` items, each ``[K_t * ct_dim, 32, 32]`` K-major."""
    wt = w_tiles(w_kn)  # [kt, nt, 32, 32]
    kt, nt = wt.shape[0], wt.shape[1]
    assert nt % ct_dim == 0
    n_items = nt // ct_dim
    return [wt[:, i * ct_dim : (i + 1) * ct_dim].reshape(kt * ct_dim, TILE, TILE).contiguous() for i in range(n_items)]


def _pack_splitk_items(w_kn: torch.Tensor, n_kg: int) -> List[torch.Tensor]:
    """Pack ``[K, N]`` into ``n_kg * N_t`` items (kg outer, n inner), each ``[K_t // n_kg, 32, 32]``."""
    wt = w_tiles(w_kn)  # [kt, nt, 32, 32]
    kt, nt = wt.shape[0], wt.shape[1]
    assert kt % n_kg == 0
    k_per = kt // n_kg
    return [
        wt[kg * k_per : (kg + 1) * k_per, n].contiguous()
        for kg in range(n_kg)
        for n in range(nt)
    ]


class FastWAMActionWeightsOnDevice:
    """Packed Stage 3 (``FASTWAM_ACTION_LOOP``) 8-bank bfp8 arenas, biases, & runtime step_mod buffer."""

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

        # 1) Pack 30 ActionDiT layer bfp8 arenas (29 MB/layer = 869 MB total)
        self.we = []
        vec_chunks: List[torch.Tensor] = []
        for l, lay in enumerate(weights.action_layers):
            # Reg 0: SA QKV (72 items = 24 Q + 24 K + 24 V, each 32*4 = 128 tiles)
            sa_qkv_items = (
                _pack_ct_items(lay.sa_q_w, 4)
                + _pack_ct_items(lay.sa_k_w, 4)
                + _pack_ct_items(lay.sa_v_w, 4)
            )
            # Reg 1: SA O (96 items = 3x32 split-K, each 32 tiles)
            sa_o_items = _pack_splitk_items(lay.sa_o_w, 3)
            # Reg 2: CA Q (24 items, each 32*4 = 128 tiles)
            ca_q_items = _pack_ct_items(lay.ca_q_w, 4)
            # Reg 3: CA O (96 items = 3x32 split-K, each 32 tiles)
            ca_o_items = _pack_splitk_items(lay.ca_o_w, 3)
            # Reg 4: FF0 (64 items, 2 cols/item -> 32*2 = 64 tiles)
            ff0_items = _pack_ct_items(lay.ffn0_w, 2)
            # Reg 5: FF2 (64 items = 2x32 split-K, each 64 tiles)
            ff2_items = _pack_splitk_items(lay.ffn2_w, 2)

            arena = pack_direct_regions(
                [sa_qkv_items, sa_o_items, ca_q_items, ca_o_items, ff0_items, ff2_items],
                dtype=torch.bfloat16,
            )
            self.we.append(registry.register(f"fa/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))
            del arena

            # Per-layer VEC tiles (exactly 960 tiles = VL_STRIDE!)
            vec_chunks.extend([
                row_bcast_tiles(lay.sa_q_b),
                row_bcast_tiles(lay.sa_k_b),
                row_bcast_tiles(lay.sa_v_b),
                row_bcast_tiles(lay.sa_norm_q_w),
                row_bcast_tiles(lay.sa_norm_k_w),
                row_bcast_tiles(lay.sa_o_b),
                row_bcast_tiles(lay.norm3_w),
                row_bcast_tiles(lay.norm3_b),
                row_bcast_tiles(lay.ca_q_b),
                row_bcast_tiles(lay.ca_norm_q_w),
                row_bcast_tiles(lay.ca_o_b),
                row_bcast_tiles(lay.ffn0_b),
                row_bcast_tiles(lay.ffn2_b),
            ])

        # Tail of VEC: enc_b (32 tiles) + head_b (1 tile)
        vec_chunks.append(row_bcast_tiles(weights.a_enc_b))
        vec_chunks.append(row_bcast_tiles(weights.a_head_b))

        gc.collect()
        self.vec = registry.register(
            "fa/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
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

        # 1D Action RoPE: [cos0, cos1, sin0, sin1] = 4 tiles [128, 32]
        cos_a, sin_a = build_action_1d_rope_tables()  # each [32, 64]
        rope_t = torch.cat([cos_a[:, :32], cos_a[:, 32:64], sin_a[:, :32], sin_a[:, 32:64]], dim=0).to(torch.bfloat16).contiguous()
        self.rope = registry.register(
            "fa/rope",
            ttnn.from_torch(rope_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )

        # 2 mask tiles: [0]=mixed(cols 96..127 -> 0..1 valid, 2..31 masked), [1]=cross(cols 128..159 -> 0 valid, 1..31 masked)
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

        # Sealed persistent step_mod buffer sized for MAX_NUM_STEPS (updated via copy_host_to_device_tensor!)
        # Layout: [MAX_NUM_STEPS * 30 * 6 * 32 * 32, 32] bf16 TILE_LAYOUT (188 MB)
        self.step_mod = registry.register(
            "fa/step_mod",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.A_LAYERS * 6 * C.A_DT * TILE, TILE]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self._schedule_cache: Dict[Tuple[int, float], Tuple[Any, List[int]]] = {}
        self._loaded_schedule: Optional[Tuple[int, float]] = None
        self._deltas_bits: List[int] = [0] * C.MAX_NUM_STEPS
        self.upload_s = time.perf_counter() - t0

    def ensure_schedule(self, num_steps: int, sigma_shift: float = C.DEFAULT_SIGMA_SHIFT) -> List[int]:
        """Upload precomputed AdaLN step_mod for runtime ``(num_steps, sigma_shift)`` into sealed ``self.step_mod``."""
        import ttnn

        ns = int(num_steps)
        sh = round(float(sigma_shift), 6)
        if not 1 <= ns <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={ns} outside [1, {C.MAX_NUM_STEPS}]")
        key = (ns, sh)
        if self._loaded_schedule == key:
            return self._deltas_bits

        if key not in self._schedule_cache:
            sm, deltas = self.weights.precompute_action_step_mod(ns, sh)  # [ns, 30, 6, 1024], [ns]
            full = torch.zeros(C.MAX_NUM_STEPS, C.A_LAYERS, 6, C.A_DT, TILE, TILE, dtype=torch.bfloat16)
            # Broadcast each 1024 vector into [32, 32, 32] row-broadcast tiles
            sm_bf16 = sm.to(torch.bfloat16).reshape(ns, C.A_LAYERS, 6, C.A_DT, 1, TILE).expand(-1, -1, -1, -1, TILE, -1)
            full[:ns] = sm_bf16
            ht = ttnn.from_torch(
                full.reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            )
            dbits = [f32_bits(float(deltas[s].item())) if s < ns else 0 for s in range(C.MAX_NUM_STEPS)]
            self._schedule_cache[key] = (ht, dbits)

        ht, dbits = self._schedule_cache[key]
        ttnn.copy_host_to_device_tensor(ht, self.step_mod)
        self._deltas_bits = dbits
        self._loaded_schedule = key
        return dbits


class FastWAMActionLoopProgram:
    """Persistent Stage 3 ``ttnn.generic_op`` program (30L ActionDiT x runtime N Euler steps)."""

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
                "fa/corexy",
                ttnn.from_torch(
                    xy_bytes.view(torch.uint32).reshape(1, 64).contiguous(),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            )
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
        dbits = sh.ensure_schedule(num_steps, sigma_shift)

        common = [
            int(num_steps),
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
            *dbits,
            *[int(a.buffer_address()) for a in sh.we],
        ]
        assert len(common) == 61
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cid in (CB_PART, CB_MR, CB_MF, CB_XRES, CB_XT):
            modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32

        def _cb(cid: int, dt, ps: int, cnt: int):
            return ttnn.CBDescriptor(
                total_size=ps * cnt, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            )

        # Match smolvla/dm05: each dynamic CB gets its own 1-page descriptor & is re-pointed into CB_ARENA!
        cbs = [
            _cb(CB_W8, ttnn.bfloat8_b, T8, 1),
            _cb(CB_W16, ttnn.bfloat16, T16, 1),
            _cb(CB_S16, ttnn.bfloat16, T16, 1),
            _cb(CB_PART, ttnn.float32, T32, 1),
            _cb(CB_O16, ttnn.bfloat16, T16, 1),
            _cb(CB_O32, ttnn.float32, T32, 1),
            _cb(CB_STAT, ttnn.float32, T32, 1),
            _cb(CB_TOT, ttnn.float32, T32, 1),
            _cb(CB_MR, ttnn.float32, T32, 1),
            _cb(CB_Q, ttnn.bfloat16, T16, 1),
            _cb(CB_K, ttnn.bfloat16, T16, 1),
            _cb(CB_V, ttnn.bfloat16, T16, 1),
            _cb(CB_SC, ttnn.bfloat16, T16, 1),
            _cb(CB_M, ttnn.bfloat16, T16, 1),
            _cb(CB_MF, ttnn.float32, T32, 1),
            _cb(CB_PF, ttnn.float32, T32, 1),
            _cb(CB_ARENA, ttnn.bfloat16, ARENA_BYTES, 1),
            _cb(CB_XRES, ttnn.float32, T32, 1),
            _cb(CB_XT, ttnn.float32, T32, 1),
            _cb(CB_XN, ttnn.bfloat16, T16, 32),
            _cb(CB_CTX, ttnn.bfloat16, T16, 96),
            _cb(CB_H, ttnn.bfloat16, T16, 128),
            _cb(CB_ROPE, ttnn.bfloat16, T16, 4),
            _cb(CB_MSK, ttnn.bfloat16, T16, 2),
            _cb(CB_CONST, ttnn.bfloat16, T16, 4),
            _cb(CB_OPD, ttnn.bfloat16, OPD_BYTES, 4),
            _cb(CB_SYNC, ttnn.bfloat16, SYNC_BYTES, 1),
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
            ("FW_NCOL", str(self.ncol)),
            ("FW_MM_FID", str(self.preset.mm_fidelity)),
            ("FW_ATT_FID", str(self.preset.att_fidelity)),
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
            noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all,
            sh.step_mod, sh.vec, sh.w_enc, sh.w_head, sh.rope, sh.msk, sh.consts, self.corexy,
            *sh.we,
        ]
        ttnn.generic_op(
            io,
            self.build_descriptor(
                noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all,
                num_steps=num_steps, sigma_shift=sigma_shift,
            ),
        )
        return actions_out
