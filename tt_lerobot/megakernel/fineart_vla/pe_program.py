# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (VISION) and Stage 2 (PREFIX: System 1 [192..314] + System 2 [192..320]) builders (ZERO UMD at import)."""

from __future__ import annotations

import dataclasses
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    f32_bits,
    upload_bank_striped_arena,
)

from . import pe_geometry as P
from . import pe_host as H
from .weights import FineARTPrefixWeights

KERNELS_PE = {r: os.path.join(P.KDIR_PE, f"pe_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
VISION_OPS = (0, P.OP_EMBED)
PREFIX_SYS1_OPS = (P.OP_EMBED, P.OP_SYS1_STOP)  # [192, 314): populates all 18 KV caches for System 1
PREFIX_SYS2_OPS = (P.OP_EMBED, P.N_OPS)          # [192, 320): full 18L + W_VFINAL out_hidden for System 2

FIDELITY_DEFINES = {
    "vision": [("PE_MM_FID", "2"), ("PE_ATT_FID", "3"), ("PE_EXP_APPROX", "1"), ("PE_GELU_SFPLUT", "1")],
    "prefix_sys1": [
        ("PE_VGU_LOFI", "1"),
        ("PE_VDOWN_LOFI", "1"),
        ("PE_VO_LOFI", "1"),
        ("PE_ATT_FID", "3"),
        ("PE_EXP_APPROX", "1"),
        ("PE_GELU_SFPLUT", "1"),
    ],
    "prefix_sys2": [("PE_MM_FID", "2"), ("PE_ATT_FID", "3")],
}
CODEGEN_DEFINES = [("PE_ATT_FLAT", "2"), ("PE_RUN_LAST_MLP", "1")]


def pe_core_range_set(grid: Tuple[int, int]):
    import ttnn

    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])


def pe_compute_config(unpack_modes):
    import ttnn

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        dst_full_sync_en=True,
        math_approx_mode=False,
    )
    cc.unpack_to_dest_mode = unpack_modes
    return cc


def pe_semaphores(grid: Tuple[int, int]):
    import ttnn

    return [ttnn.SemaphoreDescriptor(id=i, core_ranges=pe_core_range_set(grid), initial_value=0) for i in (0, 1, 2, 3)]


class PrefixTensors:
    """Shared fixed-address DRAM tensors for Stage 1 (VISION) and Stage 2 (PREFIX Sys1 + Sys2)."""

    def __init__(
        self,
        device,
        pp: FineARTPrefixWeights,
        ps: P.PShape,
        registry: PersistentBufferRegistry,
    ):
        import ttnn

        self.device = device
        self.ps = ps
        dram = ttnn.DRAM_MEMORY_CONFIG

        def reg(name, tensor):
            return registry.register(f"pe.{name}", tensor)

        def up(name, t, dtype, layout=ttnn.TILE_LAYOUT):
            return reg(
                name,
                ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=device, memory_config=dram),
            )

        def arena(name, a, dtype):
            return reg(name, upload_bank_striped_arena(device, a, dtype=dtype))

        self.ws = [arena(f"ws.{i}", H.sig_layer_arena(pp.sig[i], i, ps), ttnn.bfloat8_b) for i in range(P.S_L)]
        self.wv = [arena(f"wv.{i}", H.vlm_layer_arena(pp.vlm[i], i, ps), ttnn.bfloat8_b) for i in range(P.V_L)]
        self.wv16 = [arena(f"wv16.{i}", H.vlm_qkv_arena(pp.vlm[i], i, ps), ttnn.bfloat16) for i in range(P.V_L)]
        self.wpatch = arena("wpatch", H.patch_arena(pp, ps), ttnn.bfloat16)
        self.wproj = arena("wproj", H.proj_arena(pp, ps), ttnn.bfloat8_b)
        self.svec = up("svec", H.svec(pp), ttnn.bfloat16)
        self.gvec = up("gvec", H.gvec(pp), ttnn.bfloat16)
        self.vvec = up("vvec", H.vvec(pp), ttnn.bfloat16)
        self.consts = up("consts", H.consts(), ttnn.bfloat16)
        self.pos = up("pos", pp.pos_b, ttnn.bfloat16)
        tab = H.rope_tables(ps, bf16_inv_freq=True)
        self.rope = [up(f"rope.{k}", tab[k], ttnn.bfloat16) for k in ("cosq", "sinq", "cosk", "sink")]
        self.embed = up("embed", pp.embed_tokens, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        rows = ps.mt * 32
        srows = max(n for _, n in P.vision_groups(ps.img)) * P.S_IMG * 32

        def scratch(name, shape, dtype):
            return reg(name, ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram))

        f32, b16, b8 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b
        self.x_s = scratch("x_s", [srows, 1152], b16)
        self.xn_s = scratch("xn_s", [srows, 1152], b8)
        self.qkv_s = scratch("qkv_s", [srows, 4608], b8)
        self.ctx_s = scratch("ctx_s", [srows, 1536], b8)
        self.h_s = scratch("h_s", [srows, 4352], b8)
        self.x_v = scratch("x_v", [rows, 2048], f32)
        self.xn_v = scratch("xn_v", [rows, 2048], b16)
        self.q_v = scratch("q_v", [8 * rows, 256], b16)
        self.ctx_v = scratch("ctx_v", [rows, 2048], b16)
        self.h_v = scratch("h_v", [rows, 16384], b8)
        self.diag = up("diag", torch.zeros(ps.ncores, 16, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        self.im2col = reg(
            "im2col",
            ttnn.zeros([ps.s_m * 32, P.S_KP * 32], dtype=b16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.tokens = up("tokens", torch.zeros(1, ps.ntok, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.vmask = up("vmask", torch.zeros(32, ps.ptv * 32), b16)

    def all(self) -> List:
        return (
            list(self.ws)
            + list(self.wv)
            + list(self.wv16)
            + [self.wpatch, self.wproj, self.svec, self.gvec, self.vvec, self.consts, self.pos, self.embed]
            + list(self.rope)
            + [
                self.x_s,
                self.xn_s,
                self.qkv_s,
                self.ctx_s,
                self.h_s,
                self.x_v,
                self.xn_v,
                self.q_v,
                self.ctx_v,
                self.h_v,
                self.diag,
                self.im2col,
                self.tokens,
                self.vmask,
            ]
        )


class PrefixEngineProgram:
    """Standalone persistent ``ttnn.generic_op`` for VISION, PREFIX_SYS1, or PREFIX_SYS2."""

    def __init__(
        self,
        device,
        tensors: PrefixTensors,
        ps: P.PShape,
        ops: Tuple[int, int],
        registry: PersistentBufferRegistry,
        *,
        group: Optional[Tuple[int, int]] = None,
        extra_defines: Sequence[Tuple[str, str]] = (),
        tag: str = "",
    ):
        import ttnn

        self.device = device
        self.t = tensors
        self.first, self.stop = int(ops[0]), int(ops[1])
        self.extra_defines = list(extra_defines)
        self.ncol = ps.ncol
        self.grid = (self.ncol, P.GRID_Y)
        P.check_ops(ps)

        self.group = (0, ps.img) if group is None else tuple(group)
        if self.group != (0, ps.img):
            ps = dataclasses.replace(ps, img=self.group[1])
            P.check_ops(ps, group=True)
        self.ps = ps

        if ps.mt > tensors.ps.mt or ps.ptv > tensors.ps.ptv or ps.ntok > tensors.ps.ntok:
            raise ValueError(f"prefix shape {ps} exceeds allocated buffers {tensors.ps}")

        self.arena_bytes = max(64, P.arena_need(ps, (self.first, self.stop)))
        self.times = registry.register(
            f"pe.times.{tag or ps.name}.{self.first}_{self.stop}_{self.group[0]}",
            ttnn.from_torch(
                torch.zeros(4096, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        )
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(P.GRID_Y):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

    def noc(self, xy: Tuple[int, int]) -> Tuple[int, int]:
        return self._noc[xy]

    def rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self.noc(lo), self.noc(hi)
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def core_args(self, xy: Tuple[int, int]) -> List[int]:
        x, y = xy
        p = [0] * P.PR_N
        p[P.PR_X] = x
        p[P.PR_Y] = y
        p[P.PR_LIN] = y * self.ncol + x
        wf = self.noc((x, P.WF_Y))
        p[P.PR_WFX], p[P.PR_WFY] = wf
        if y < 8:
            f = self.noc((y, P.IF_Y))
            p[P.PR_IFX], p[P.PR_IFY] = f
        hub_x = 10 if self.ncol == 11 else 11
        hub = self.noc((hub_x, P.HUB_Y))
        p[P.PR_HUBX], p[P.PR_HUBY] = hub
        p[P.PR_COLX] = self.noc((x, 0))[0]
        p[P.PR_COLY0] = self.noc((x, 0))[1]
        if y == P.IF_Y and x < 8:
            p[P.PR_ROWY] = self.noc((0, x))[1]
        p[P.PR_ROWX0] = self.noc((0, 0))[0]
        p[P.PR_ROWX1] = self.noc((self.ncol - 1, 0))[0]
        g = self.rect((0, 0), (self.ncol - 1, P.GRID_Y - 1))
        p[P.PR_GX0], p[P.PR_GY0], p[P.PR_GX1], p[P.PR_GY1] = g
        for yy in range(P.GRID_Y):
            p[P.PR_NOCY0 + yy] = self.noc((x, yy))[1]
        return p

    def common_args(self, kv_caches, ctrl_buf, out_hidden, reps: int = 1) -> List[int]:
        t = self.t
        pd = P.parse_pe_defs(ncol=self.ncol)
        c = [0] * pd["PA_N"]
        addr = lambda x: int(x.buffer_address())
        c[pd["PA_OPFIRST"]] = self.first
        c[pd["PA_DBGSTOP"]] = self.stop
        c[pd["PA_REPS"]] = int(reps)
        for name, ten in (
            ("PA_X_S", t.x_s),
            ("PA_XN_S", t.xn_s),
            ("PA_QKV_S", t.qkv_s),
            ("PA_CTX_S", t.ctx_s),
            ("PA_H_S", t.h_s),
            ("PA_X_V", t.x_v),
            ("PA_XN_V", t.xn_v),
            ("PA_Q_V", t.q_v),
            ("PA_CTX_V", t.ctx_v),
            ("PA_H_V", t.h_v),
            ("PA_IM2COL", t.im2col),
            ("PA_TOK", t.tokens),
            ("PA_EMB", t.embed),
            ("PA_VMASK", t.vmask),
            ("PA_POS", t.pos),
            ("PA_SVEC", t.svec),
            ("PA_VVEC", t.vvec),
            ("PA_GVEC", t.gvec),
            ("PA_CONST", t.consts),
            ("PA_WPATCH", t.wpatch),
            ("PA_WPROJ", t.wproj),
            ("PA_DIAG", t.diag),
            ("PA_TIMES", self.times),
            ("PA_CTRL", ctrl_buf),
            ("PA_OUT_HIDDEN", out_hidden),
        ):
            c[pd[name]] = addr(ten)

        r0 = self.group[0] * P.S_IMG
        for name, width, page in (("PA_IM2COL", P.S_KP, 2048), ("PA_X_V", P.V_D, 4096)):
            assert (r0 * width) % P.N_BANKS == 0
            c[pd[name]] += (r0 * width // P.N_BANKS) * page

        for i, ten in enumerate(t.rope):
            c[pd["PA_COSQ"] + i] = addr(ten)
        for l in range(P.V_L):
            c[pd["PA_K_ADDR"] + l] = addr(kv_caches[l][0])
            c[pd["PA_V_ADDR"] + l] = addr(kv_caches[l][1])
        for x in range(self.ncol):
            c[pd["PA_NOCX0"] + x] = int(self.noc((x, 0))[0])
        for i, ten in enumerate(t.ws):
            c[pd["PA_WS"] + i] = addr(ten)
        for i, ten in enumerate(t.wv):
            c[pd["PA_WV"] + i] = addr(ten)
        for i, ten in enumerate(t.wv16):
            c[pd["PA_WV16"] + i] = addr(ten)
        return c

    def cb_descriptors(self) -> List:
        import ttnn

        cores = pe_core_range_set(self.grid)
        pd = P.parse_pe_defs(ncol=self.ncol)
        psync_bytes = pd["PS_WORDS"] * pd["PSTRIDE"]
        fmt = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        pbytes = {"bf16": P.T16, "bfp8": P.T8, "fp32": P.T32, "raw": 64}

        def cbd(total, ids_fmts):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt[f], page_size=pb) for i, f, pb in ids_fmts
                ],
            )

        cbs = [
            cbd(psync_bytes, [(P.P_SYNC, "raw", psync_bytes)]),
            cbd(2 * P.OPD_BYTES, [(P.P_OPD, "raw", P.OPD_BYTES)]),
        ]
        is_vision = (self.first, self.stop) == VISION_OPS
        pfmt = dict(P.PFMT)
        if is_vision:
            pfmt[P.P_S32] = "bf16"
            pfmt[P.P_X32] = "bf16"
        for f in ("bf16", "bfp8", "fp32", "raw"):
            ids = [i for i, ff in pfmt.items() if ff == f]
            if ids:
                cbs.append(cbd(pbytes[f], [(i, f, pbytes[f]) for i in ids]))
        cbs.append(cbd(self.arena_bytes, [(P.P_ARENA, "raw", self.arena_bytes)]))
        return cbs

    def defines(self) -> List[Tuple[str, str]]:
        if (self.first, self.stop) == VISION_OPS:
            fid = FIDELITY_DEFINES["vision"]
        elif (self.first, self.stop) == PREFIX_SYS1_OPS:
            fid = FIDELITY_DEFINES["prefix_sys1"]
        else:
            fid = FIDELITY_DEFINES["prefix_sys2"]
        spill = [("PE_MERGE_SPILL", "1")] if self.ps.force_spill else []
        grid = [("PE_NCOL", str(self.ncol))] if self.ncol != 11 else []
        out = dict(CODEGEN_DEFINES + fid + spill + grid)
        out.update(dict(self.extra_defines))
        return list(out.items())

    def program(self, kv_caches, ctrl_buf, out_hidden):
        import ttnn

        ps = self.ps
        pd = P.parse_pe_defs(ncol=self.ncol)
        cores = pe_core_range_set(self.grid)
        ct = [
            ps.mt,
            ps.ptv,
            ps.rv,
            ps.lt,
            ps.ntok,
            f32_bits(1e-6),
            f32_bits(1e-6),
            f32_bits(2048**0.5),
            self.arena_bytes,
            ps.img,
            ps.ncg,
            ps.norm_cores,
        ]
        assert len(ct) == P.PT_ACC
        ct.extend(ttnn.TensorAccessorArgs(self.t.x_s).get_compile_time_args())
        ct.extend(ttnn.TensorAccessorArgs(kv_caches[0][0]).get_compile_time_args())

        common = self.common_args(kv_caches, ctrl_buf, out_hidden)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(P.GRID_Y):
                rt[x][y] = self.core_args((x, y))
                rt_empty[x][y] = []

        is_vision = (self.first, self.stop) == VISION_OPS
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in P.P_FP32_UNPACK:
            if is_vision and i == P.P_S32:
                continue
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32

        defs = self.defines()
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_PE["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defs,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_PE["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common[: pd["PA_BRISC_N"]],
                defines=defs,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_PE["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_empty,
                common_runtime_args=common[: pd["PA_TRISC_N"]],
                defines=defs,
                config=pe_compute_config(modes),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=pe_semaphores(self.grid), cbs=self.cb_descriptors())

    def io_tensors(self, kv_caches, ctrl_buf, out_hidden) -> List:
        return self.t.all() + [self.times, ctrl_buf, out_hidden] + [t for pair in kv_caches for t in pair]

    def run(self, kv_caches, ctrl_buf, out_hidden) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(kv_caches, ctrl_buf, out_hidden),
            self.program(kv_caches, ctrl_buf, out_hidden),
        )
