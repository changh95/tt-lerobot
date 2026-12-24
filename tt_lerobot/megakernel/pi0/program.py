# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (``PI0_EXPERT``): persistent ``ttnn.generic_op`` megakernel for the pi0 18L Gemma-300M denoising loop."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import torch

from . import geometry as G
from .arena import PI0ArenaBuilder, upload_shared_arenas
from .host_model import PI0ExpertParams

KERNELS = {r: os.path.join(G.KDIR, f"mk_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
EXPERT_DEFINES = [("MK_FID", "0"), ("MK_FAST_EXP", "1"), ("MK_SFPLUT_GELU", "1")]


def merge_defines(production, extra=()) -> List[Tuple[str, str]]:
    out = dict(production)
    out.update(dict(extra))
    return list(out.items())


def kv_mcast(shape: G.Shape, kv_dram: bool = False) -> bool:
    return shape.rt == 2 or kv_dram


def core_range_set(grid=G.GRID):
    import ttnn

    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])


def compute_config(unpack_modes):
    import ttnn

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    cc.unpack_to_dest_mode = unpack_modes
    return cc


def semaphores(grid=G.GRID):
    import ttnn

    return [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_range_set(grid), initial_value=0) for i in (0, 1, 2, 3)]


def constants_tensor(device):
    """6 constant tiles: [ONES, ONES/1024, IDENT, ZERO, M_ROW0 (row0=1), M_ROWS1 (rows1..31=1)]."""
    import ttnn

    ones = torch.ones(32, 32)
    m_row0 = torch.zeros(32, 32)
    m_row0[0, :] = 1.0
    m_rows1 = torch.ones(32, 32)
    m_rows1[0, :] = 0.0
    t = torch.cat([ones, ones / 1024.0, torch.eye(32), torch.zeros(32, 32), m_row0, m_rows1], dim=1)
    return ttnn.from_torch(
        t.reshape(1, 1, 32, 6 * 32).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def ctrl_tensor(device, ngen: int, dt_bits: int):
    """Fixed 64B DRAM control buffer: [ngen, dt_bits, ...] updated in-place on runtime num_steps changes."""
    import ttnn

    buf = torch.zeros(1, 16, dtype=torch.int32)
    buf[0, 0] = int(ngen)
    buf[0, 1] = int(dt_bits) if int(dt_bits) < (1 << 31) else int(dt_bits) - (1 << 32)
    return ttnn.from_torch(
        buf.contiguous(),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class PI0ExpertMegakernel:
    """Persistent ``ttnn.generic_op`` Stage 3 program for pi0 denoising (1..16 runtime Euler steps)."""

    def __init__(
        self,
        device,
        params: PI0ExpertParams,
        shape: G.Shape,
        *,
        num_steps: int = 10,
        arenas: Optional[Tuple] = None,
        extra_defines: Sequence[Tuple[str, str]] = (),
        kv_dram: bool = False,
    ):
        import ttnn

        G.check_roles(shape)
        if not 1 <= int(num_steps) <= G.N_STEPS:
            raise RuntimeError(f"pi0 megakernel: num_steps={num_steps} outside 1..{G.N_STEPS}")

        self.device = device
        self.params = params
        self.shape = shape
        self.kv_dram = kv_dram
        self.extra_defines = list(extra_defines)
        self.n_steps = int(num_steps)
        self.ngen = G.N_LAYERS * self.n_steps
        self.dt_bits = G.f32_bits(-1.0 / float(self.n_steps))
        self.eps_bits = G.f32_bits(params.eps)
        self.roles = G.build_roles(shape)
        self.plan = G.plan_banks(shape)

        if arenas is not None:
            self.w8, self.w16, self.h0_wc, self.consts, self.owner_side, self.ctrl = arenas
        else:
            builder = PI0ArenaBuilder(params, shape)
            self.w8, self.w16, self.h0_wc, self.owner_side = upload_shared_arenas(builder, device, num_steps=self.n_steps)
            self.consts = constants_tensor(device)
            self.ctrl = ctrl_tensor(device, self.ngen, self.dt_bits)

        self.dbg = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, shape.suffix_rows, 1024]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self._noc = {}
        g = device.compute_with_storage_grid_size()
        for x in range(max(G.GRID[0], int(g.x))):
            for y in range(max(G.GRID[1], int(g.y))):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))
        self.cb_union = G.cb_union_bytes(shape)

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def rect(self, lo, hi) -> List[int]:
        a, b = self.noc(lo), self.noc(hi)
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def core_args(self, xy) -> List[int]:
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

    def kvm_args(self, xy) -> List[int]:
        r = self.roles[xy]
        if not r.has(G.R_UNIT):
            return [0] * 6
        y = xy[1]
        return list(self.noc((0, y))) + list(self.rect((0, y), (7, y)))

    def common_args(
        self,
        kv: Sequence[Tuple],
        mask,
        tables,
        noise,
        state_in,
        out,
        *,
        ngen: Optional[int] = None,
        dt_bits: Optional[int] = None,
    ) -> List[int]:
        sh = self.shape
        c = [0] * G.N_COMMON_ARGS
        c[G.C_H0_X], c[G.C_H0_Y] = self.noc(G.H0)
        c[G.C_H1_X], c[G.C_H1_Y] = self.noc(G.H1)
        c[G.C_KL_X], c[G.C_KL_Y] = self.noc(G.KL)
        c[G.C_RX_X0 : G.C_RX_Y1 + 1] = self.rect((0, 0), (9, 3))
        c[G.C_RM_X0 : G.C_RM_Y1 + 1] = self.rect((0, 0), (7, 7))
        c[G.C_RO_X0 : G.C_RO_Y1 + 1] = self.rect((0, 4), (7, 7))
        last = sh.nu - sh.nu // sh.nch
        c[G.C_RK_X0 : G.C_RK_Y1 + 1] = self.rect((0, last), (7, sh.nu - 1))
        c[G.C_RA_X0 : G.C_RA_Y1 + 1] = self.rect((0, 0), (G.GRID[0] - 1, G.GRID[1] - 1))
        c[G.C_N_RX], c[G.C_N_XRDY] = G.x_round_receivers(sh)
        c[G.C_N_CORES] = G.GRID[0] * G.GRID[1]
        c[G.C_MASK] = mask.buffer_address()
        c[G.C_COSQ], c[G.C_SINQ], c[G.C_COSK], c[G.C_SINK] = [t.buffer_address() for t in tables]
        c[G.C_NOISE] = noise.buffer_address()
        c[G.C_OUT] = out.buffer_address()
        c[G.C_CONSTS] = self.consts.buffer_address()
        c[G.C_DEBUG] = int(self.ngen if ngen is None else ngen)
        c[G.C_W8_ADDR] = self.w8.buffer_address()
        c[G.C_W16_ADDR] = self.w16.buffer_address()
        c[G.C_H0_WC_ADDR] = self.h0_wc.buffer_address()
        c[G.C_STATE] = state_in.buffer_address()
        c[G.C_MASK_STRIDE] = int(mask.shape[-1]) // G.TILE
        c[G.C_OWNER_SIDE] = self.owner_side.buffer_address()
        c[G.C_CTRL] = self.ctrl.buffer_address()
        c[G.C_DBGOUT] = self.dbg.buffer_address()
        c[G.C_DT_BITS] = int(self.dt_bits if dt_bits is None else dt_bits)
        for l in range(G.N_LAYERS):
            c[G.C_K_ADDR + l] = kv[l][0].buffer_address()
            c[G.C_V_ADDR + l] = kv[l][1].buffer_address()
        return c

    @staticmethod
    def check_kv(kv: Sequence[Tuple]) -> None:
        import ttnn

        bad = [
            (l, i, str(t.dtype)) for l, pair in enumerate(kv) for i, t in enumerate(pair) if t.dtype != ttnn.bfloat8_b
        ]
        if len(kv) != G.N_LAYERS or bad:
            raise RuntimeError(f"pi0 megakernel requires {G.N_LAYERS} bfp8 (K, V) caches; bad={bad[:4]}")

    def compile_time_args(self, kv, mask, tables, noise, state_in, out) -> List[int]:
        import ttnn

        sh = self.shape
        ct = [sh.rt, sh.pt, sh.chunk_tiles, sh.nch, self.eps_bits]
        for t in (kv[0][0], mask, tables[0], noise, out, self.consts, self.dbg, state_in, self.owner_side, self.ctrl):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        return ct

    def io_tensors(self, kv, mask, tables, noise, state_in, out) -> List:
        return (
            [self.w8, self.w16, self.h0_wc, self.owner_side, self.ctrl]
            + [t for pair in kv for t in pair]
            + [mask]
            + list(tables)
            + [noise, state_in, self.consts, self.dbg, out]
        )

    def defines(self) -> List[Tuple[str, str]]:
        mcast = [("MK_KV_MCAST", "1")] if kv_mcast(self.shape, self.kv_dram) else []
        return merge_defines(EXPERT_DEFINES + mcast, self.extra_defines)

    def program(self, kv, mask, tables, noise, state_in, out, *, ngen: Optional[int] = None, dt_bits: Optional[int] = None):
        import ttnn

        sh = self.shape
        self.check_kv(kv)
        cores = core_range_set()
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
        ct = self.compile_time_args(kv, mask, tables, noise, state_in, out)
        common = self.common_args(kv, mask, tables, noise, state_in, out, ngen=ngen, dt_bits=dt_bits)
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
                kernel_source=KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=compute_config(modes),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores(), cbs=cbs)

    def run(self, kv, mask, tables, noise, state_in, out, *, ngen: Optional[int] = None, dt_bits: Optional[int] = None) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(kv, mask, tables, noise, state_in, out),
            self.program(kv, mask, tables, noise, state_in, out, ngen=ngen, dt_bits=dt_bits),
        )
