"""Stage 1 (``C3N_PREFIX_TP``) host driver: Multi-chip Tensor-Parallel (``TP in (2, 4)``) Qwen3-VL Understanding."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import TILE, f32_bits
from tt_lerobot.megakernel.cosmos3_nano import config as C
from tt_lerobot.megakernel.cosmos3_nano.weights import (
    Cosmos3NanoWeightsHandle,
    make_base_constants_tensor,
    row_bcast_tiles,
)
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
)
from .config import Cosmos3NanoTPPreset
from .weights import build_qkv_tp_we_order, pack_prefix_layer_tp_arenas

KDIR = Path(__file__).resolve().parent / "kernels"
CP_TP_KERNELS = {r: str(KDIR / f"cp_tp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

CB_IN0, CB_IN08, CB_W8, CB_S16, CB_S32, CB_O8, CB_O16 = 0, 1, 2, 3, 4, 5, 6
CB_SCR, CB_R, CB_D, CB_STAT, CB_Q, CB_KV, CB_SS, CB_P, CB_M, CB_OP, CB_ARENA = (
    7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
)
CB_CONST, CB_SYNC, CB_OPD, CB_ROPE, CB_MASK_P, CB_XRES_A, CB_XRES_B = 18, 19, 20, 21, 22, 23, 24

ARENA_BYTES = 16 * 69_632  # 1,114,112 B
OPD_BYTES = 256
SYNC_BYTES = 128 * 16
T8, T16, T32 = 1088, 2048, 4096


class C3NPrefixTPWeightsOnDevice:
    """Sharded multi-chip weight arenas (per-chip ``east_x`` bank-local) & sharded K_ALL/V_ALL caches."""

    def __init__(
        self,
        mesh: Any,
        weights: Cosmos3NanoWeightsHandle,
        max_pt: int,
        registry: MeshPersistentBufferRegistry,
        *,
        tp_size: int = 2,
        consts: Optional[Any] = None,
        ncol: int = 11,
        halves: Optional[List[DramHalves]] = None,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.tp_size = int(tp_size)
        self.max_pt = int(max_pt)
        self.ncol = int(ncol)
        self.halves = halves if halves is not None else discover_mesh_dram_halves(mesh, ncol=self.ncol)
        assert len(self.halves) == self.tp_size
        self.sender_specs: List[SenderSpec] = sender_specs_for_tp(self.tp_size, wf_y=9)
        self.qkv_packed_per_coord: List[List[int]] = [
            build_qkv_tp_we_order(self.tp_size, ncol=self.ncol, east_x=h.east_x)[1]
            for h in self.halves
        ]
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Persistent monotonic L1 epoch counters for C3N_PREFIX_TP Fabric AllReduces
        self.tp_counters = registry.register(
            "cp_tp/counters",
            allocate_tp_epoch_counters(mesh, self.sender_specs),
            require_uniform=True,
        )

        # Token embedding replicated on each chip (1.16 GiB)
        emb_bf16 = weights.load_embed_tokens_bf16()
        self.embed = registry.register(
            "cp_tp/embed",
            upload_replicated_mesh_tensor(
                mesh, emb_bf16, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram
            ),
            require_uniform=True,
        )
        del emb_bf16

        # Stream 36 sharded bfp8 8-bank West/East bank-local arenas (each chip packed for its own east_x!)
        self.wu: List[Any] = []
        pvec_tiles: List[torch.Tensor] = []
        for l, lay in weights.iter_prefix_layers():
            per_chip_arenas = pack_prefix_layer_tp_arenas(lay, l, self.halves, ncol=self.ncol)
            self.wu.append(
                registry.register(
                    f"cp_tp/wu_{l}",
                    upload_sharded_bank_striped_arena(mesh, per_chip_arenas, dtype=ttnn.bfloat8_b),
                    require_uniform=True,
                )
            )
            pvec_tiles.append(
                torch.cat([row_bcast_tiles(lay.q_norm_w_scaled), row_bcast_tiles(lay.k_norm_w)], dim=0)
            )
            del per_chip_arenas, lay

        self.pvec = registry.register(
            "cp_tp/pvec",
            upload_replicated_mesh_tensor(
                mesh,
                torch.cat(pvec_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=dram,
            ),
            require_uniform=True,
        )
        self.consts = (
            consts
            if consts is not None
            else registry.register("cp_tp/consts", make_base_constants_tensor(mesh), require_uniform=True)
        )

        # Sharded 36-layer local K / V caches (H_KV / TP heads per chip -> TPx smaller!)
        nkv_tp = C.NKV_T // self.tp_size
        rows = self.max_pt * TILE
        self.k_all = registry.register(
            "cp_tp/k_all",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.NUM_LAYERS * rows, nkv_tp * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
            ),
            require_uniform=True,
        )
        self.v_all = registry.register(
            "cp_tp/v_all",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.NUM_LAYERS * rows, nkv_tp * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
            ),
            require_uniform=True,
        )


class C3NPrefixTPProgram:
    """Persistent multi-chip ``C3N_PREFIX_TP`` stage for one compiled prompt bucket."""

    def __init__(
        self,
        mesh: Any,
        shared: C3NPrefixTPWeightsOnDevice,
        preset: Cosmos3NanoTPPreset,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.shared = shared
        self.preset = preset
        self.tp_size = preset.tp_size
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.p_tok = preset.prompt_bucket
        self.arena_bytes = ARENA_BYTES

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, coord: int, x: int, y: int, spec_by_xy: Dict[Tuple[int, int], SenderSpec]) -> List[int]:
        wf = self._noc[(x, 9)]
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
            wf[0],
            wf[1],
            hub[0],
            hub[1],
            self._noc[(x, 0)][0],
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
            self.shared.qkv_packed_per_coord[coord][x],
            int(self.shared.tp_counters.buffer_address()),
            px,
            py,
        ]

    def _common_args(self, tokens, mask_2d, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.k_all),
            addr(sh.v_all),
            addr(tokens),
            addr(sh.embed),
            addr(mask_2d),
            addr(cos_p),
            addr(sin_p),
            addr(sh.pvec),
            addr(sh.consts),
            *[addr(t) for t in sh.wu],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
            *[h.east_x for h in sh.halves],
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_IN08, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S32, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SCR, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_R, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_D, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SS, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_P, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OP, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=self.arena_bytes),
        ]

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        return [
            ttnn.CBDescriptor(total_size=self.arena_bytes, core_ranges=cores, format_descriptors=arena_fds),
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(2 * C.HD_T * T16, CB_ROPE, bf16, T16),
            cbd(self.pt * T16, CB_MASK_P, bf16, T16),
            cbd(16 * T32, CB_XRES_A, fp32, T32),
            cbd(16 * T32, CB_XRES_B, fp32, T32),
        ]

    def mesh_program(self, tokens, mask_2d, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        common = self._common_args(tokens, mask_2d, cos_p, sin_p)
        acc_ct = list(ttnn.TensorAccessorArgs(self.shared.k_all).get_compile_time_args())
        spec_by_xy = {(sp.core_x, sp.core_y): sp for sp in self.shared.sender_specs}

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_XRES_A, CB_XRES_B):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32

        defines = [
            *list(ttnn.get_fabric_kernel_defines()),
            ("FT_STATEFUL_NONBLOCK", "1"),
            ("C3N_NCOL", str(self.ncol)),
            ("C3N_TP_SIZE", str(self.tp_size)),
            ("C3N_MM_FID", str(self.preset.mm_fidelity)),
            ("C3N_ATT_FID", str(self.preset.att_fidelity)),
            ("C3N_PRE_LOFI", os.environ.get("C3N_PRE_LOFI", "1")),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor

        entries: Dict[int, Any] = {}
        for c in range(self.tp_size):
            h = self.shared.halves[c]
            ct = [
                self.pt,
                self.shared.max_pt,
                self.p_tok,
                f32_bits(C.RMS_EPS),
                f32_bits(1.0 / float(C.HIDDEN_SIZE)),
                f32_bits(1.0 / float(C.HEAD_DIM)),
                self.arena_bytes,
                int(h.east_x),
                *[int(b) for b in h.west_banks],
                *[int(b) for b in h.east_banks],
                int(c),
                *acc_ct,
            ]
            rt_n = ttnn.RuntimeArgs()
            rt_b = ttnn.RuntimeArgs()
            rt_t = ttnn.RuntimeArgs()
            for x in range(self.ncol):
                for y in range(10):
                    ca = self._core_args(c, x, y, spec_by_xy)
                    rt_n[x][y] = list(ca)
                    rt_b[x][y] = list(ca)
                    rt_t[x][y] = [x, y, self.shared.qkv_packed_per_coord[c][x]]

            cc = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
                math_approx_mode=False,
            )
            cc.unpack_to_dest_mode = modes
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=CP_TP_KERNELS["ncrisc"],
                    source_type=fp,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=rt_n,
                    common_runtime_args=common,
                    defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=CP_TP_KERNELS["brisc"],
                    source_type=fp,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=rt_b,
                    common_runtime_args=common,
                    defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=CP_TP_KERNELS["trisc"],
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

    def io_tensors(self, tokens, mask_2d, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            tokens,
            mask_2d,
            cos_p,
            sin_p,
            sh.k_all,
            sh.v_all,
            sh.embed,
            sh.pvec,
            sh.consts,
            sh.tp_counters,
            *sh.wu,
        ]

    def run(self, tokens, mask_2d, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(tokens, mask_2d, cos_p, sin_p),
            self.mesh_program(tokens, mask_2d, cos_p, sin_p),
        )
