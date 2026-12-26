# SPDX-License-Identifier: Apache-2.0
"""Stage 4 (``LW_ACTION_LOOP_TP``) mesh host driver (``TP in {2, 4}``, Direct HUB0/HUB1 Fabric Senders + 192 KB bf16 AR)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import TILE, f32_bits
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    SenderSpec,
    allocate_tp_epoch_counters,
    build_mesh_program,
    setup_tp_fabric_connections,
    upload_replicated_mesh_tensor,
    upload_sharded_bank_striped_arena,
    upload_sharded_mesh_tensor,
)
from tt_lerobot.megakernel.longwam import config as C
from tt_lerobot.megakernel.longwam.preprocess import build_action_1d_rope_tables, build_action_mask_tiles
from tt_lerobot.megakernel.longwam.weights import LongWAMFoldedWeights
from .config import LongWAMTPCompiledPreset
from .weights import pack_action_compact_vec_tp, pack_action_core_streams_tp

KDIR = Path(__file__).resolve().parent / "kernels"
LA_TP_KERNELS = {r: str(KDIR / f"la_tp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

CB_W16, CB_S16, CB_PART, CB_STAT, CB_MR, CB_K, CB_V, CB_Q_PEER = 0, 1, 2, 3, 4, 5, 6, 7
CB_O16, CB_O8, CB_O32, CB_Q, CB_SC, CB_M, CB_MF, CB_PF, CB_BIG = 8, 9, 10, 11, 12, 13, 14, 15, 16
CB_W8, CB_XRES, CB_XT, CB_ACT, CB_ROPE, CB_MSK, CB_CONST, CB_CTRL, CB_VECL1, CB_SYNC, CB_ACT8, CB_AR = (
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
)

WID_HUB0, WID_HUB1, WID_HUB2 = 96, 97, 98
WID_SENDER2, WID_SENDER3 = 102, 103
WID_IDLE = 0xFF

T8, T16, T32 = 1088, 2048, 4096
BIG_BYTES = 7 * 69_632        # 487,424 B
CTRL_BYTES = 128
VECL1_BYTES = 51_200
SYNC_BYTES = 1024
VEC_SLOTS = 608
SM_SLOTS = C.A_LAYERS * 6     # 180
LA_CST_N = 6                  # [ONES, IDENT, ZERO, E0, E1, E2]


def _make_action_constants_mesh(mesh: Any) -> Any:
    """6 constant bf16 tiles: [ONES, IDENT, ZERO, E0 (col 0=1), E1 (col 1=1), E2 (col 2=1)]."""
    import ttnn

    tiles = [torch.zeros(TILE, TILE, dtype=torch.float32) for _ in range(LA_CST_N)]
    tiles[0].fill_(1.0)
    tiles[1] = torch.eye(TILE, dtype=torch.float32)
    tiles[3][:, 0] = 1.0
    tiles[4][:, 1] = 1.0
    tiles[5][:, 2] = 1.0
    t = torch.stack(tiles, dim=0).reshape(LA_CST_N * TILE, TILE).to(torch.bfloat16).contiguous()
    return upload_replicated_mesh_tensor(
        mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _action_sender_specs(tp_size: int, ncol: int) -> List[SenderSpec]:
    """Direct HUB0/HUB1 Fabric senders (ZERO HUB<->Sender hops on TP=2; +2 spare Row-9 senders on TP=4!)."""
    h0x, h1x = ncol - 1, ncol - 2
    if tp_size == 2:
        return [
            SenderSpec(sender_idx=0, core_x=h0x, core_y=9, direction=1, link=0, half_idx=0, peer_sender_idx=0),
            SenderSpec(sender_idx=1, core_x=h1x, core_y=9, direction=1, link=1, half_idx=1, peer_sender_idx=1),
        ]
    return [
        SenderSpec(sender_idx=0, core_x=h0x, core_y=9, direction=+1, link=0, half_idx=0, peer_sender_idx=2),
        SenderSpec(sender_idx=1, core_x=h1x, core_y=9, direction=+1, link=1, half_idx=1, peer_sender_idx=3),
        SenderSpec(sender_idx=2, core_x=5, core_y=9, direction=-1, link=0, half_idx=0, peer_sender_idx=0),
        SenderSpec(sender_idx=3, core_x=6, core_y=9, direction=-1, link=1, half_idx=1, peer_sender_idx=1),
    ]


class LongWAMTPActionWeightsOnDevice:
    """TP-sharded Stage 4 (``LW_ACTION_LOOP_TP``) unified 8-bank bfp8 arenas, compact VEC, step_mod, & counters."""

    def __init__(
        self,
        mesh: Any,
        weights: LongWAMFoldedWeights,
        registry: MeshPersistentBufferRegistry,
        *,
        tp_size: int = 2,
        ncol: int = 11,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.mesh = mesh
        self.weights = weights
        self.tp_size = int(tp_size)
        self.ncol = int(ncol)
        self.wp_tiles = 8 if self.tp_size == 4 else 16
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.sender_specs: List[SenderSpec] = _action_sender_specs(self.tp_size, self.ncol)
        self.tp_counters = registry.register(
            "la_tp/counters",
            allocate_tp_epoch_counters(mesh, self.sender_specs),
            require_uniform=True,
        )

        arenas: List[torch.Tensor] = []
        self.w_offs: List[int] = []
        self.w_pages: List[int] = []
        for c in range(self.tp_size):
            ar_c, offs_c, pages_c = pack_action_core_streams_tp(weights, c, self.tp_size, wp_tiles=self.wp_tiles)
            arenas.append(ar_c)
            if c == 0:
                self.w_offs = offs_c
                self.w_pages = pages_c
            else:
                assert offs_c == self.w_offs and pages_c == self.w_pages
        self.we_all = registry.register(
            "la_tp/we_all",
            upload_sharded_bank_striped_arena(mesh, arenas, dtype=ttnn.bfloat8_b),
            require_uniform=True,
        )
        del arenas
        gc.collect()

        vec_shards = [
            pack_action_compact_vec_tp(weights, c, self.tp_size, vec_slots=VEC_SLOTS).unsqueeze(0)
            for c in range(self.tp_size)
        ]
        self.vec = registry.register(
            "la_tp/vec",
            upload_sharded_mesh_tensor(
                mesh, vec_shards, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram
            ),
            require_uniform=True,
        )
        del vec_shards

        def up_rep(name: str, ten: torch.Tensor, dt, lay):
            return registry.register(
                name,
                upload_replicated_mesh_tensor(mesh, ten, dtype=dt, layout=lay, memory_config=dram),
                require_uniform=True,
            )

        self.w_enc = up_rep("la_tp/w_enc", weights.a_enc_w.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.w_head = up_rep("la_tp/w_head", weights.a_head_w.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)

        cos_a, sin_a = build_action_1d_rope_tables()
        rope_tiles = []
        for r in range(C.ACTION_MT):
            rc = cos_a[r * TILE : (r + 1) * TILE]
            rs = sin_a[r * TILE : (r + 1) * TILE]
            rope_tiles.extend([rc[:, :32], rc[:, 32:64], rs[:, :32], rs[:, 32:64]])
        self.rope = up_rep("la_tp/rope", torch.cat(rope_tiles, dim=0).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.msk = up_rep("la_tp/msk", build_action_mask_tiles().reshape(-1, TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        # 6-tile action constants (adds CST_E1, CST_E2 for 1-sync Hub rstd row expansion!)
        self.consts = registry.register("la_tp/consts", _make_action_constants_mesh(mesh), require_uniform=True)

        self.step_mod = registry.register(
            "la_tp/step_mod",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.A_DT, SM_SLOTS * TILE]),
                ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram,
            ),
            require_uniform=True,
        )
        self.ctrl = registry.register(
            "la_tp/ctrl",
            upload_replicated_mesh_tensor(
                mesh, torch.zeros(1, CTRL_BYTES // 4, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram,
            ),
            require_uniform=True,
        )
        self._schedule_cache: Dict[Tuple[int, float], Tuple[Any, Any]] = {}
        self._loaded_schedule: Optional[Tuple[int, float]] = None
        self.upload_s = time.perf_counter() - t0

    def ensure_schedule(self, num_steps: int = C.DEFAULT_NUM_STEPS, flow_shift: float = C.DEFAULT_FLOW_SHIFT) -> None:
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
            full = torch.zeros(C.MAX_NUM_STEPS, C.A_DT, C.A_LAYERS, 6, TILE, dtype=torch.bfloat16)
            sm_p = sm.to(torch.bfloat16).reshape(ns, C.A_LAYERS, 6, C.A_DT, TILE).permute(0, 3, 1, 2, 4)
            full[:ns] = sm_p
            ht_mod = ttnn.from_torch(
                full.reshape(C.MAX_NUM_STEPS * C.A_DT, SM_SLOTS * TILE).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            dbits = [f32_bits(float(deltas[s].item())) if s < ns else 0 for s in range(C.MAX_NUM_STEPS)]
            ctrl_arr = [ns] + dbits + [0] * (CTRL_BYTES // 4 - 1 - C.MAX_NUM_STEPS)
            ht_ctrl = ttnn.from_torch(
                torch.tensor([ctrl_arr], dtype=torch.int64).to(torch.uint32).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._schedule_cache[key] = (ht_mod, ht_ctrl)

        ht_mod, ht_ctrl = self._schedule_cache[key]
        ttnn.copy_host_to_device_tensor(ht_mod, self.step_mod)
        ttnn.copy_host_to_device_tensor(ht_ctrl, self.ctrl)
        self._loaded_schedule = key


class LongWAMTPActionLoopProgram:
    """Persistent Stage 4 multi-chip TP ``ttnn.generic_op`` mesh program."""

    def __init__(
        self,
        mesh: Any,
        shared: LongWAMTPActionWeightsOnDevice,
        preset: LongWAMTPCompiledPreset,
        registry: MeshPersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.shared = shared
        self.preset = preset
        self.tp_size = preset.tp_size
        self.ncol = preset.grid_x
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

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
                elif self.tp_size == 4 and x == 5:
                    w = WID_SENDER2
                elif self.tp_size == 4 and x == 6:
                    w = WID_SENDER3
                else:
                    w = WID_IDLE
                self._wid[(x, y)] = w
                if w < 128:
                    nx, ny = self._noc[(x, y)]
                    wid_xy[w] = nx
                    wid_xy[128 + w] = ny

        self.widxy = registry.register(
            "la_tp/widxy",
            upload_replicated_mesh_tensor(
                mesh,
                wid_xy.view(torch.uint32).reshape(1, 64).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            require_uniform=True,
        )
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_mesh_descriptor(self, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all):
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
            int(self.widxy.buffer_address()),
            int(sh.we_all.buffer_address()),
        ]
        assert len(common) == 16, len(common)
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

        # bf16 AllReduce sanctuary: local[3] + 2 * (TP - 1) * peer[3] bf16 tiles (18 KB TP=2, 42 KB TP=4!)
        ar_tiles = (1 + 2 * (self.tp_size - 1)) * C.ACTION_MT
        cbs = [
            ttnn.CBDescriptor(total_size=BIG_BYTES, core_ranges=cores, format_descriptors=big_fds),
            _cb(CB_W8, ttnn.bfloat8_b, T8, 128),
            _cb(CB_XRES, ttnn.float32, T32, C.ACTION_MT),
            _cb(CB_XT, ttnn.float32, T32, C.ACTION_MT),
            ttnn.CBDescriptor(
                total_size=192 * T8, core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_ACT, data_format=ttnn.bfloat16, page_size=T16),
                    ttnn.CBFormatDescriptor(buffer_index=CB_ACT8, data_format=ttnn.bfloat8_b, page_size=T8),
                ],
            ),
            _cb(CB_ROPE, ttnn.bfloat16, T16, C.ACTION_MT * 4),
            _cb(CB_MSK, ttnn.bfloat16, T16, 4),
            _cb(CB_CONST, ttnn.bfloat16, T16, LA_CST_N),
            _cb(CB_CTRL, ttnn.uint32, CTRL_BYTES, 1),
            _cb(CB_VECL1, ttnn.bfloat16, VECL1_BYTES, 1),
            _cb(CB_SYNC, ttnn.uint32, SYNC_BYTES, 1),
            _cb(CB_AR, ttnn.bfloat16, T16, ar_tiles),
        ]

        acc_ct = list(ttnn.TensorAccessorArgs(noise_buf).get_compile_time_args())
        spec_by_xy = {(sp.core_x, sp.core_y): sp for sp in sh.sender_specs}
        cnt_addr = int(sh.tp_counters.buffer_address())

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]

        fid_map = {2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}
        defines = [
            *list(ttnn.get_fabric_kernel_defines()),
            ("FT_STATEFUL_NONBLOCK", "1"),
            ("LW_NCOL", str(self.ncol)),
            ("LW_TP_SIZE", str(self.tp_size)),
            ("LW_MM_FID", str(self.preset.mm_fidelity)),
            ("LW_ATT_FID", str(self.preset.att_fidelity)),
        ]
        import os
        if os.environ.get("LW_PROF", "0") == "1":
            defines.append(("LW_PROF", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor

        entries: Dict[int, Any] = {}
        for c in range(self.tp_size):
            ct = [
                f32_bits(C.A_EPS),
                f32_bits(1.0 / float(C.A_HIDDEN)),
                f32_bits(1.0 / float(C.A_ATTN)),
                int(c),
                *acc_ct,
            ]
            rt_n = ttnn.RuntimeArgs()
            rt_b = ttnn.RuntimeArgs()
            rt_t = ttnn.RuntimeArgs()
            for x in range(self.ncol):
                for y in range(10):
                    lin = y * self.ncol + x
                    w = self._wid[(x, y)]
                    wo = sh.w_offs[w] if w < 96 else 0
                    wp = sh.w_pages[w] if w < 96 else 0
                    sp = spec_by_xy.get((x, y))
                    if sp is not None:
                        psp = sh.sender_specs[sp.peer_sender_idx]
                        px, py = self._noc[(psp.core_x, psp.core_y)]
                    else:
                        px, py = 0, 0
                    ca = [
                        x, y, lin, w,
                        min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                        wo, wp,
                        *nocy,
                        cnt_addr, px, py,
                    ]
                    rt_n[x][y] = list(ca)
                    rt_b[x][y] = list(ca)
                    rt_t[x][y] = [x, y, lin, w]

            cc = ttnn.ComputeConfigDescriptor(
                math_fidelity=fid_map[self.preset.mm_fidelity],
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
                math_approx_mode=False,
            )
            cc.unpack_to_dest_mode = modes
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=LA_TP_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_n, common_runtime_args=common, defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LA_TP_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_b, common_runtime_args=common, defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LA_TP_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_t, common_runtime_args=[], defines=defines,
                    config=cc,
                ),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
            pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            fab_map = setup_tp_fabric_connections(self.mesh, c, self.tp_size, pd, sh.sender_specs)
            for (fx, fy), fargs in fab_map.items():
                pd.kernels[1].runtime_args[fx][fy].extend(fargs)
            entries[c] = pd

        mpd = build_mesh_program(entries, self.tp_size)
        self._desc[key] = mpd
        return mpd

    def run(self, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all):
        import ttnn

        sh = self.shared
        io = [
            sh.ctrl, noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all,
            sh.step_mod, sh.vec, sh.w_enc, sh.w_head, sh.rope, sh.msk, sh.consts, self.widxy,
            sh.we_all, sh.tp_counters,
        ]
        ttnn.generic_op(io, self.build_mesh_descriptor(noise_buf, actions_out, k_v_all, v_v_all, k_ac_all, v_ac_all))
        return actions_out
