# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stage 3A (FINEART_EXPERT) persistent 18L Gemma-300M AdaRMS denoising megakernel builder (ZERO UMD at import)."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import PersistentBufferRegistry, f32_bits

from . import exp_geometry as G
from .exp_arena import ArenaBuilder, upload
from .exp_host import ExpertParams

KERNELS_EXP = {r: os.path.join(G.KDIR, f"mk_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
EXPERT_DEFINES = [("MK_FID", "3"), ("MK_ATT_FID", "2"), ("MK_FAST_EXP", "1")]


def merge_defines(production, extra=()) -> List[Tuple[str, str]]:
    out = dict(production)
    out.update(dict(extra))
    return list(out.items())


def kv_mcast(shape: G.Shape, kv_dram: bool = False) -> bool:
    return shape.rt == 2 or kv_dram


def exp_core_range_set(grid=G.GRID):
    import ttnn

    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])


def exp_compute_config(unpack_modes):
    import ttnn

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        dst_full_sync_en=True,
        math_approx_mode=False,
    )
    cc.unpack_to_dest_mode = unpack_modes
    return cc


def exp_semaphores(grid=G.GRID):
    import ttnn

    return [ttnn.SemaphoreDescriptor(id=i, core_ranges=exp_core_range_set(grid), initial_value=0) for i in (0, 1, 2, 3)]


def constants_tensor(device):
    import ttnn

    ones = torch.ones(32, 32)
    t = torch.cat([ones, ones / 1024.0, torch.eye(32), torch.zeros(32, 32)], dim=1)
    return ttnn.from_torch(
        t.reshape(1, 1, 32, 128),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class FineARTExpertMegakernel:
    """Persistent 18L Gemma-300M AdaRMS expert with dynamic DRAM ``exp_ctrl`` ([ngen, dt_bits])."""

    def __init__(
        self,
        device,
        params: ExpertParams,
        shape: G.Shape,
        registry: PersistentBufferRegistry,
        *,
        arenas: Optional[Tuple[List, List, object, object]] = None,
        extra_defines: Sequence[Tuple[str, str]] = (),
        kv_dram: bool = False,
        tag: str = "",
    ):
        import ttnn

        G.check_roles(shape)
        self.kv_dram = bool(kv_dram)
        self.extra_defines = list(extra_defines)
        self.n_steps = len(params.dts)
        self.ngen = G.N_LAYERS * self.n_steps
        self.dt_bits = f32_bits(-1.0 / float(self.n_steps))
        self.eps_bits = f32_bits(params.eps)
        self.device = device
        self.shape = shape
        self.roles = G.build_roles(shape)
        self.plan = G.plan_banks(shape)

        if arenas is not None:
            self.w8, self.w16, self.consts, self.exp_ctrl = arenas
        else:
            builder = ArenaBuilder(params, shape)
            self.w8, self.w16 = upload(builder, device)
            for s, t in enumerate(self.w8):
                registry.register(f"exp.w8.{s}", t)
            for s, t in enumerate(self.w16):
                registry.register(f"exp.w16.{s}", t)
            self.consts = registry.register("exp.consts", constants_tensor(device))
            ctrl_h = torch.zeros(1, 16, dtype=torch.int32)
            ctrl_h[0, 0] = self.ngen
            dt_u32 = self.dt_bits
            ctrl_h[0, 1] = dt_u32 if dt_u32 < (1 << 31) else dt_u32 - (1 << 32)
            self.exp_ctrl = registry.register(
                "exp.ctrl",
                ttnn.from_torch(
                    ctrl_h,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            )

        self.dbg = registry.register(
            f"exp.dbg.{tag or shape.name}",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, shape.suffix_rows, 1024]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                ttnn.DRAM_MEMORY_CONFIG,
            ),
        )
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g = device.compute_with_storage_grid_size()
        for x in range(max(G.GRID[0], int(g.x))):
            for y in range(max(G.GRID[1], int(g.y))):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

    def noc(self, xy: Tuple[int, int]) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self.noc(lo), self.noc(hi)
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def core_args(self, xy: Tuple[int, int]) -> List[int]:
        r = self.roles[xy]
        sh = self.shape
        a = [0] * G.N_RT_ARGS
        a[G.A_ROLE] = r.bits
        a[G.A_PAIR_KIND], a[G.A_PAIR_J], a[G.A_HEAD] = r.pair_kind, r.pair_j, r.head
        if r.has(G.R_PAIR):
            dst = (r.head, 0) if r.pair_kind == G.PK_Q else G.KL
            a[G.A_PAIR_DX], a[G.A_PAIR_DY] = self.noc(dst)
            a[G.A_PAIR_DT] = r.pair_j + (G.DH_T * sh.rt if r.pair_kind == G.PK_V else 0)
        if r.has(G.R_UNIT):
            a[G.A_UNIT_R], a[G.A_UNIT_KC] = r.unit_r, r.unit_kc
            kt0, npre = G.unit_chunk(sh, r.unit_kc)
            a[G.A_UNIT_KT0], a[G.A_UNIT_NPRE] = kt0, npre
            a[G.A_MERGER_X], a[G.A_MERGER_Y] = self.noc((r.head, r.unit_r))
            a[G.A_QLEAD_X], a[G.A_QLEAD_Y] = self.noc((r.head, 0))
        if r.has(G.R_QLEAD):
            a[G.A_COL_X0 : G.A_COL_Y1 + 1] = self.rect((r.head, 0), (r.head, sh.nu - 1))
        if r.has(G.R_OWNER):
            a[G.A_OWNER_N] = r.owner_n
        if r.has(G.R_MLP):
            a[G.A_MLP_KG], a[G.A_MLP_NG] = r.mlp_kg, r.mlp_ng
            a[G.A_ROWL_X], a[G.A_ROWL_Y] = self.noc((0, r.mlp_kg))
            for i in range(4):
                a[G.A_OWNX0 + i], a[G.A_OWNY0 + i] = self.noc(G.owner_xy(4 * r.mlp_ng + i))
        if r.has(G.R_ROWLEAD):
            a[G.A_ROW_X0 : G.A_ROW_Y1 + 1] = self.rect((0, r.mlp_kg), (7, r.mlp_kg))
        if xy in self.plan.bank:
            p = self.plan.pages[xy]
            a[G.A_BANK] = self.plan.bank[xy]
            a[G.A_W8_OFF], a[G.A_W8_PAGES] = self.plan.off8[xy], p["w8"]
            a[G.A_W16_OFF], a[G.A_W16_PAGES] = self.plan.off16[xy], p["w16"]
            a[G.A_WC_OFF], a[G.A_WC_PAGES] = self.plan.offc[xy], p["wc"]
        return a

    def kvm_args(self, xy: Tuple[int, int]) -> List[int]:
        r = self.roles[xy]
        if not r.has(G.R_UNIT):
            return [0] * 6
        y = xy[1]
        return list(self.noc((0, y))) + list(self.rect((0, y), (7, y)))

    def common_args(self, kv: Sequence[Tuple], mask, tables, noise, out, ngen: int) -> List[int]:
        sh = self.shape
        c = [0] * G.N_COMMON_ARGS
        c[G.C_H0_X], c[G.C_H0_Y] = self.noc(G.H0)
        c[G.C_H1_X], c[G.C_H1_Y] = self.noc(G.H1)
        c[G.C_KL_X], c[G.C_KL_Y] = self.noc(G.KL)
        c[G.C_RX_X0 : G.C_RX_Y1 + 1] = self.rect((0, 0), (9, 7))
        c[G.C_RM_X0 : G.C_RM_Y1 + 1] = self.rect((0, 0), (7, 7))
        c[G.C_RO_X0 : G.C_RO_Y1 + 1] = self.rect((0, 4), (7, 7))
        last = sh.nu - sh.nu // sh.nch
        c[G.C_RK_X0 : G.C_RK_Y1 + 1] = self.rect((0, last), (7, sh.nu - 1))
        c[G.C_RA_X0 : G.C_RA_Y1 + 1] = self.rect((0, 0), (G.GRID[0] - 1, G.GRID[1] - 1))
        c[G.C_N_RX], c[G.C_N_XRDY] = G.x_round_receivers(sh)
        c[G.C_N_CORES] = G.GRID[0] * G.GRID[1]
        c[G.C_MASK] = int(mask.buffer_address())
        c[G.C_COSQ], c[G.C_SINQ], c[G.C_COSK], c[G.C_SINK] = [int(t.buffer_address()) for t in tables]
        c[G.C_NOISE] = int(noise.buffer_address())
        c[G.C_OUT] = int(out.buffer_address())
        c[G.C_CONSTS] = int(self.consts.buffer_address())
        c[G.C_DEBUG] = int(ngen)
        c[G.C_DBGOUT] = int(self.dbg.buffer_address())
        c[G.C_DT_BITS] = self.dt_bits
        c[G.C_CTRL] = int(self.exp_ctrl.buffer_address())
        for s in range(self.n_steps):
            c[G.C_W8_ADDR + s] = int(self.w8[s].buffer_address())
            c[G.C_W16_ADDR + s] = int(self.w16[s].buffer_address())
        for l in range(G.N_LAYERS):
            c[G.C_K_ADDR + l] = int(kv[l][0].buffer_address())
            c[G.C_V_ADDR + l] = int(kv[l][1].buffer_address())
        return c

    def compile_time_args(self, kv, mask, tables, noise, out) -> List[int]:
        import ttnn

        sh = self.shape
        ct = [sh.rt, sh.pt, sh.chunk_tiles, sh.nch, self.eps_bits]
        for t in (kv[0][0], mask, tables[0], noise, out, self.consts, self.dbg, self.exp_ctrl):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        return ct

    def defines(self) -> List[Tuple[str, str]]:
        mcast = [("MK_KV_MCAST", "1")] if kv_mcast(self.shape, self.kv_dram) else []
        return merge_defines(EXPERT_DEFINES + mcast, self.extra_defines)

    def program(self, kv, mask, tables, noise, out, ngen: Optional[int] = None):
        import ttnn

        sh = self.shape
        cores = exp_core_range_set()
        fmt = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = [
            ttnn.CBDescriptor(
                total_size=c.total_bytes,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=c.cb_id, data_format=fmt[c.fmt], page_size=c.page_bytes)
                ],
            )
            for c in sorted(G.cb_table(sh), key=lambda c: c.cb_id != G.CB_SYNC)
        ]
        ct = self.compile_time_args(kv, mask, tables, noise, out)
        common = self.common_args(kv, mask, tables, noise, out, self.ngen if ngen is None else ngen)
        defines = self.defines()
        kvm = dict(defines).get("MK_KV_MCAST", "0") != "0"
        rt = ttnn.RuntimeArgs()
        for x in range(G.GRID[0]):
            for y in range(G.GRID[1]):
                rt[x][y] = self.core_args((x, y)) + (self.kvm_args((x, y)) if kvm else [])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for c in G.cb_table(sh):
            if c.fp32_unpack:
                modes[c.cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_EXP["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_EXP["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_EXP["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=exp_compute_config(modes),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=exp_semaphores(), cbs=cbs)

    def io_tensors(self, kv, mask, tables, noise, out) -> List:
        ts = list(self.w8) + list(self.w16) + [t for pair in kv for t in pair]
        return ts + [mask] + list(tables) + [noise, self.consts, self.dbg, self.exp_ctrl, out]

    def run(self, kv, mask, tables, noise, out) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(kv, mask, tables, noise, out), self.program(kv, mask, tables, noise, out))
