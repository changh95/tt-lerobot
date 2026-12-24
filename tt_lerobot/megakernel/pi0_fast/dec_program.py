# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (FAST_DECODE) v3 persistent 1-column-per-bank multi-token 18L Gemma-2B + on-device lm_head builder."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    f32_bits,
    upload_bank_striped_arena,
)

from . import dec_geometry as D
from . import dec_host as DH
from .pe_host import PI0FastWeights
from .pe_program import pe_compute_config, pe_core_range_set, pe_semaphores
from .presets import MAX_DECODE_STEPS

KERNELS_DEC = {r: os.path.join(D.KDIR_DEC, f"dec_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}


class DecodeTensors:
    """Fixed-address DRAM tensors for Stage 3 (FAST_DECODE) v3, registered in ``PersistentBufferRegistry``."""

    def __init__(
        self,
        device,
        pp: PI0FastWeights,
        lm_head: DH.FastVocabLMHead,
        registry: PersistentBufferRegistry,
        *,
        ncol: int = D.NCOL,
        bcols: Optional[D.BankColumns] = None,
        max_pos: int = 1280,
    ):
        import ttnn

        self.device = device
        self.bcols = bcols if bcols is not None else D.discover_bank_columns(device)
        dram = ttnn.DRAM_MEMORY_CONFIG

        def reg(name, tensor):
            return registry.register(f"dec.{name}", tensor)

        self.w8: List = []
        for l in range(D.N_LAYERS):
            a8 = DH.build_decode_layer_arena(pp, l, ncol=ncol, bcols=self.bcols)
            self.w8.append(reg(f"w8.{l}", upload_bank_striped_arena(device, a8, dtype=ttnn.bfloat8_b)))
            del a8

        a_lm = DH.build_lm_head_arena(lm_head, ncol=ncol, bcols=self.bcols)
        self.w_lm = reg("w_lm", upload_bank_striped_arena(device, a_lm, dtype=ttnn.bfloat16))
        del a_lm

        self.vocab = reg(
            "vocab",
            ttnn.from_torch(
                DH.fast_vocab_id_table(lm_head),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.out_tokens = reg(
            "out_tokens",
            ttnn.from_torch(
                torch.zeros(1, D.OUT_TOK_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.rope = reg(
            "rope",
            ttnn.from_torch(
                DH.decode_rope_table(max_pos=max_pos),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.cmask = reg(
            "cmask",
            ttnn.from_torch(
                DH.causal_row_masks(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = reg(
            "consts",
            ttnn.from_torch(
                DH.decode_consts(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.dec_kv: List[Tuple] = [
            (
                reg(
                    f"kv.k.{l}",
                    ttnn.zeros(
                        [1, 1, MAX_DECODE_STEPS, 256],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                reg(
                    f"kv.v.{l}",
                    ttnn.zeros(
                        [1, 1, MAX_DECODE_STEPS, 256],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
            )
            for l in range(D.N_LAYERS)
        ]

    def all(self) -> List:
        return (
            list(self.w8)
            + [self.w_lm, self.vocab, self.out_tokens, self.rope, self.cmask, self.consts]
            + [t for pair in self.dec_kv for t in pair]
        )


class FastDecodeProgram:
    """Persistent 1-column-per-bank multi-token 18L Gemma-2B + on-device lm_head ``ttnn.generic_op``."""

    def __init__(
        self,
        device,
        dec_tensors: DecodeTensors,
        *,
        ncol: int = 11,
        mm_fidelity: int = 2,
        att_fidelity: int = 2,
        extra_defines: Sequence[Tuple[str, str]] = (),
    ):
        import ttnn

        self.device = device
        self.dt = dec_tensors
        self.bcols = dec_tensors.bcols
        self.ncol = int(ncol)
        self.grid = (self.ncol, D.GRID_Y)
        self.mm_fidelity = int(mm_fidelity)
        self.att_fidelity = int(att_fidelity)
        self.extra_defines = list(extra_defines)
        self.roles = D.build_dec_roles(self.ncol, self.bcols)
        self.plan = D.plan_decode_banks(self.ncol, self.bcols)
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(D.GRID_Y):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

    def noc(self, xy: Tuple[int, int]) -> Tuple[int, int]:
        return self._noc[xy]

    def rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self.noc(lo), self.noc(hi)
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def core_args(self, xy: Tuple[int, int]) -> List[int]:
        x, y = xy
        r = self.roles[xy]
        a = [0] * D.DA_N_RT
        a[D.DA_CI] = r.ci
        a[D.DA_Y] = y
        a[D.DA_ROLE] = r.role
        a[D.DA_PKIND] = r.pkind
        a[D.DA_PJ] = r.pj
        a[D.DA_OWNER_M] = r.owner_m
        a[D.DA_LM_TILES] = r.lm_tiles
        if xy in self.plan.bank:
            a[D.DA_BANK] = self.plan.bank[xy]
            a[D.DA_OFF8] = self.plan.off8[xy]
            a[D.DA_PAGES8] = self.plan.pages8[xy]
            a[D.DA_OFF16] = self.plan.off16[xy]
            a[D.DA_PAGES16] = self.plan.pages16[xy]
        a[D.DA_COL0X], a[D.DA_COL0Y] = self.noc((x, 0))
        a[D.DA_ROW0X], a[D.DA_ROW0Y] = self.noc((0, y))
        a[D.DA_NOCX], a[D.DA_NOCY] = self.noc((x, y))
        cy = [self.noc((x, 0))[1], self.noc((x, D.N_ATTN_CH - 1))[1]]
        a[D.DA_COL_Y0], a[D.DA_COL_Y1] = min(cy), max(cy)
        for yy in range(8):
            a[D.DA_NOCY0 + yy] = self.noc((x, yy))[1]
        return a

    def common_args(self, pre_kv, embed, vmask, ctrl_buf, out_hidden) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        h0_x = 10 if self.ncol == 11 else 11
        ex = self.bcols.east_x
        c = [0] * D.DC_N_COMMON
        c[D.DC_ALL_X0 : D.DC_ALL_Y1 + 1] = self.rect((0, 0), (self.ncol - 1, D.GRID_Y - 1))
        c[D.DC_PW_X0 : D.DC_PW_Y1 + 1] = self.rect((0, 0), (3, 4))
        c[D.DC_PE_X0 : D.DC_PE_Y1 + 1] = self.rect((ex, 0), (ex + 3, 4))
        c[D.DC_MW_X0 : D.DC_MW_Y1 + 1] = self.rect((0, 0), (3, 7))
        c[D.DC_ME_X0 : D.DC_ME_Y1 + 1] = self.rect((ex, 0), (ex + 3, 7))
        rw = self.rect((0, 0), (3, 0))
        re_ = self.rect((ex, 0), (ex + 3, 0))
        c[D.DC_RW_X0], c[D.DC_RW_X1] = rw[0], rw[2]
        c[D.DC_RE_X0], c[D.DC_RE_X1] = re_[0], re_[2]
        c[D.DC_DROW_Y] = self.noc((0, D.DEC_CH))[1]
        c[D.DC_H0_X], c[D.DC_H0_Y] = self.noc((h0_x, D.H0_Y))
        c[D.DC_H1_X], c[D.DC_H1_Y] = self.noc((h0_x, D.H1_Y))
        c[D.DC_KL_X], c[D.DC_KL_Y] = self.noc((h0_x, D.KL_Y))
        c[D.DC_DKVL_X], c[D.DC_DKVL_Y] = self.noc((0, D.DEC_CH))
        c[D.DC_CTRL] = addr(ctrl_buf)
        c[D.DC_EMB] = addr(embed)
        c[D.DC_ROPE] = addr(self.dt.rope)
        c[D.DC_VMASK] = addr(vmask)
        c[D.DC_CMASK] = addr(self.dt.cmask)
        c[D.DC_CONST] = addr(self.dt.consts)
        c[D.DC_OUT_HIDDEN] = addr(out_hidden)
        c[D.DC_WLM] = addr(self.dt.w_lm)
        c[D.DC_VOCAB] = addr(self.dt.vocab)
        c[D.DC_OUT_TOKENS] = addr(self.dt.out_tokens)
        for l in range(D.N_LAYERS):
            c[D.DC_W8 + l] = addr(self.dt.w8[l])
            c[D.DC_PRE_K + l] = addr(pre_kv[l][0])
            c[D.DC_PRE_V + l] = addr(pre_kv[l][1])
            c[D.DC_DEC_K + l] = addr(self.dt.dec_kv[l][0])
            c[D.DC_DEC_V + l] = addr(self.dt.dec_kv[l][1])
        return c

    def cb_descriptors(self) -> List:
        import ttnn

        cores = pe_core_range_set(self.grid)
        fmt = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        return [
            ttnn.CBDescriptor(
                total_size=cb.total_bytes,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb.cb_id, data_format=fmt[cb.fmt], page_size=cb.page_bytes)
                ],
            )
            for cb in D.dec_cb_table()
        ]

    def defines(self) -> List[Tuple[str, str]]:
        defs = [
            ("DEC_MM_FID", str(self.mm_fidelity)),
            ("DEC_ATT_FID", str(self.att_fidelity)),
            ("DEC_EXP_APPROX", "1"),
        ]
        if self.ncol != 11:
            defs.append(("DEC_NCOL", str(self.ncol)))
        d = dict(defs)
        d.update(dict(self.extra_defines))
        return list(d.items())

    def program(self, pre_kv, embed, vmask, ctrl_buf, out_hidden):
        import ttnn

        cores = pe_core_range_set(self.grid)
        ct = [f32_bits(1e-6), f32_bits(2048**0.5)]
        ct.extend(ttnn.TensorAccessorArgs(self.dt.consts).get_compile_time_args())
        ct.extend(ttnn.TensorAccessorArgs(pre_kv[0][0]).get_compile_time_args())

        common = self.common_args(pre_kv, embed, vmask, ctrl_buf, out_hidden)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(D.GRID_Y):
                a = self.core_args((x, y))
                rt[x][y] = a
                rt_t[x][y] = a[:7]  # TRISC only reads DA_CI..DA_LM_TILES

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in D.dec_cb_table():
            if cb.fp32_unpack:
                modes[cb.cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32

        defs = self.defines()
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_DEC["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defs,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_DEC["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defs,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS_DEC["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_t,
                common_runtime_args=[],
                defines=defs,
                config=pe_compute_config(modes),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=pe_semaphores(self.grid), cbs=self.cb_descriptors())

    def io_tensors(self, pre_kv, embed, vmask, ctrl_buf, out_hidden) -> List:
        return self.dt.all() + [embed, vmask, ctrl_buf, out_hidden] + [t for pair in pre_kv for t in pair]

    def run(self, pre_kv, embed, vmask, ctrl_buf, out_hidden) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(pre_kv, embed, vmask, ctrl_buf, out_hidden),
            self.program(pre_kv, embed, vmask, ctrl_buf, out_hidden),
        )
