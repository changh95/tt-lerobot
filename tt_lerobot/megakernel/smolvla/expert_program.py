"""Stage 3 (``SMOL_EXPERT``) host driver: pi0.5-caliber zero-barrier continuous dataflow engine (v2, 2x parallel QKV)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_constants_tensor
from .weights import SmolVLAFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
SE_KERNELS = {r: str(KDIR / f"se_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match se_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_RSTD, CB_QKVO, CB_TAB = 0, 1, 2, 3, 4, 5
CB_Q, CB_KSV, CB_KV, CB_MSK, CB_SS, CB_M = 6, 7, 8, 9, 10, 11
CB_OP, CB_CTX8, CB_PL, CB_D, CB_CTXO, CB_XRES = 12, 13, 14, 15, 16, 17
CB_XS, CB_H, CB_HG, CB_DP, CB_RED, CB_SCR = 18, 19, 20, 21, 22, 23
CB_ROUT, CB_XT16, CB_BIAS, CB_CONST, CB_SYNC, CB_CTRL, CB_KVSTORE = 24, 25, 26, 27, 28, 29, 30

PAGE_TILES = 8
W8_PAGES = 12
W16_PAGES = 4
SYNC_BYTES = 36 * 16
CTRL_BYTES = 64
T8, T16, T32 = 1088, 2048, 4096

# Role bits (must match se_defs.hpp)
R_Q = 1 << 0
R_K0 = 1 << 1
R_K1 = 1 << 2
R_V0 = 1 << 3
R_OWNER = 1 << 4
R_MLP = 1 << 5
R_ROWLEAD = 1 << 6
R_H0 = 1 << 7
R_H1 = 1 << 8
R_V1 = 1 << 9


def _core_role(x: int, y: int, ncol: int, rt: int) -> int:
    role = 0
    if x < 3 * rt and y < 5:
        role |= R_Q
    if x == 6 and y < 5:
        role |= R_K0
    if x == 7 and y < 5 and rt == 2:
        role |= R_K1
    if x < 5 and y == 5:
        role |= R_V0
    if x < 5 and y == 6 and rt == 2:
        role |= R_V1
    if 8 <= x <= 10 and y < 8:
        n = y * 3 + (x - 8)
        if n < C.E_D:
            role |= R_OWNER
    if x < 8 and y < 8:
        role |= R_MLP
        if x == 0:
            role |= R_ROWLEAD
    if x == ncol - 1 and y == 9:
        role |= R_H0
    if x == ncol - 2 and y == 9:
        role |= R_H1
    return role


def _pad_pages(tiles_t_32_32: torch.Tensor) -> torch.Tensor:
    t = tiles_t_32_32.shape[0]
    rem = t % PAGE_TILES
    if rem == 0:
        return tiles_t_32_32
    pad = torch.zeros(PAGE_TILES - rem, TILE, TILE, dtype=tiles_t_32_32.dtype)
    return torch.cat([tiles_t_32_32, pad], dim=0)


class SmolExpertWeightsOnDevice:
    """Shared bank-balanced continuous weight streams & control buffer for Stage 3 across ALL prompt buckets & step counts."""

    def __init__(
        self,
        device,
        weights: SmolVLAFoldedWeights,
        max_rt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_rt = int(max_rt)
        self.ncol = int(ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        wt_in1 = w_tiles(weights.w_fused_in)
        wt_in2 = w_tiles(weights.w_mlp_out)
        wt_out = w_tiles(weights.w_action_out_folded)
        wt_layers = [
            (lay.is_cross, w_tiles(lay.w_qkv), w_tiles(lay.w_o), w_tiles(lay.w_gu), w_tiles(lay.w_down))
            for lay in weights.expert_layers
        ]

        # Build per-core contiguous w8 & w16 page streams in EXACT TRISC consumption order for max_rt!
        core_w8: Dict[Tuple[int, int], torch.Tensor] = {}
        core_w16: Dict[Tuple[int, int], torch.Tensor] = {}
        for y in range(10):
            for x in range(self.ncol):
                role = _core_role(x, y, self.ncol, rt=self.max_rt)
                w8_chunks: List[torch.Tensor] = []
                w16_chunks: List[torch.Tensor] = []

                if role & R_OWNER:
                    n = y * 3 + (x - 8)
                    w16_chunks.append(_pad_pages(wt_in1[0:1, n]))
                    w16_chunks.append(_pad_pages(wt_in2[:, n]))
                    for _, _, wt_o, _, _ in wt_layers:
                        w8_chunks.append(_pad_pages(wt_o[:, n]))
                elif role & R_H0:
                    w16_chunks.append(_pad_pages(wt_out[:, 0]))
                elif role & R_MLP:
                    kg = y
                    ng = x
                    p = kg * 8 + ng
                    nc = 3 if ng < 7 else 2
                    for is_cross, wt_qkv, _, wt_gu, wt_dn in wt_layers:
                        if (role & R_Q) or ((not is_cross) and (role & (R_K0 | R_K1 | R_V0 | R_V1))):
                            if role & R_Q:
                                h = 3 * y + (x % 3)
                            elif role & (R_K0 | R_K1):
                                h = C.E_HQ + y
                            else:  # R_V0 at (g, 5) or R_V1 at (g, 6)
                                h = C.E_HQ + C.E_HKV + x
                            item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                            item[0::2] = wt_qkv[:, 2 * h]
                            item[1::2] = wt_qkv[:, 2 * h + 1]
                            w8_chunks.append(_pad_pages(item))  # 46 -> 48 tiles = 6 pages
                        gu_item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                        gu_item[0::2] = wt_gu[:, p]
                        gu_item[1::2] = wt_gu[:, C.E_I + p]
                        w8_chunks.append(_pad_pages(gu_item))
                        k0 = kg * 8
                        for i in range(nc):
                            col = 3 * ng + i
                            w8_chunks.append(wt_dn[k0 : k0 + 8, col].contiguous())

                if w8_chunks:
                    core_w8[(x, y)] = torch.cat(w8_chunks, dim=0)
                if w16_chunks:
                    core_w16[(x, y)] = torch.cat(w16_chunks, dim=0)

        # Greedy bank assignment (heaviest-first -> near-exact 8-bank balance!)
        bank_bytes = [0] * N_DRAM_BANKS
        bank_w8_tiles: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_w16_tiles: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_w8_pages = [0] * N_DRAM_BANKS
        bank_w16_pages = [0] * N_DRAM_BANKS

        self.core_plan: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}
        all_cores = [(x, y) for y in range(10) for x in range(self.ncol)]
        all_cores.sort(
            key=lambda xy: (
                (core_w8[xy].shape[0] * T8 if xy in core_w8 else 0)
                + (core_w16[xy].shape[0] * T16 if xy in core_w16 else 0)
            ),
            reverse=True,
        )
        for xy in all_cores:
            t8 = core_w8.get(xy)
            t16 = core_w16.get(xy)
            n8_p = (t8.shape[0] // PAGE_TILES) if t8 is not None else 0
            n16_p = (t16.shape[0] // PAGE_TILES) if t16 is not None else 0
            if n8_p == 0 and n16_p == 0:
                self.core_plan[xy] = (0, 0, 0, 0, 0)
                continue
            b = min(range(N_DRAM_BANKS), key=lambda i: bank_bytes[i])
            off8 = bank_w8_pages[b] * PAGE_TILES * T8
            off16 = bank_w16_pages[b] * PAGE_TILES * T16
            if t8 is not None:
                bank_w8_tiles[b].append(t8)
                bank_w8_pages[b] += n8_p
                bank_bytes[b] += n8_p * PAGE_TILES * T8
            if t16 is not None:
                bank_w16_tiles[b].append(t16)
                bank_w16_pages[b] += n16_p
                bank_bytes[b] += n16_p * PAGE_TILES * T16
            self.core_plan[xy] = (b, off8, n8_p, off16, n16_p)

        def stack_banks(lists: List[List[torch.Tensor]], dtype: torch.dtype) -> torch.Tensor:
            max_t = max(max(sum(t.shape[0] for t in lst) for lst in lists), PAGE_TILES)
            out = torch.zeros(N_DRAM_BANKS, max_t, TILE, TILE, dtype=dtype)
            for b, lst in enumerate(lists):
                if lst:
                    cat = torch.cat(lst, dim=0).to(dtype)
                    out[b, : cat.shape[0]] = cat
            return out

        self.w8_arena = registry.register(
            "se/w8_arena",
            upload_bank_striped_arena(device, stack_banks(bank_w8_tiles, torch.float32), dtype=ttnn.bfloat8_b),
        )
        self.w16_arena = registry.register(
            "se/w16_arena",
            upload_bank_striped_arena(device, stack_banks(bank_w16_tiles, torch.bfloat16), dtype=ttnn.bfloat16),
        )

        def up_bf16(name: str, t: torch.Tensor):
            return registry.register(
                name,
                ttnn.from_torch(
                    t.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=dram,
                ),
            )

        self.b_mlp_out = up_bf16("se/b_mlp_out", row_bcast_tiles(weights.b_mlp_out).reshape(-1, TILE))
        self.b_out = up_bf16("se/b_out", row_bcast_tiles(weights.b_action_out).reshape(TILE, TILE))
        self.step_bias = up_bf16(
            "se/step_bias",
            torch.zeros(C.MAX_NUM_STEPS * C.E_D * TILE, TILE, dtype=torch.bfloat16),
        )
        self.ctrl_buf = registry.register(
            "se/ctrl",
            ttnn.from_torch(
                torch.zeros((1, 16), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("se/consts", make_constants_tensor(device))

    def upload_step_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        bf = self.weights.step_fused_biases(num_steps, step_dt)
        full = torch.zeros(C.MAX_NUM_STEPS, C.E_D, TILE, TILE, dtype=torch.bfloat16)
        for s in range(num_steps):
            full[s] = row_bcast_tiles(bf[s]).to(torch.bfloat16)
        host_b = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_b, self.step_bias)

        ctrl = torch.zeros((1, 16), dtype=torch.int32)
        ctrl[0, 0] = int(num_steps)
        dt_u32 = f32_bits(step_dt)
        ctrl[0, 1] = dt_u32 if dt_u32 < (1 << 31) else (dt_u32 - (1 << 32))
        host_c = ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_c, self.ctrl_buf)


class SmolExpertProgram:
    """Persistent ``SMOL_EXPERT`` stage for one compiled ``(PT, RT)`` pair."""

    def __init__(
        self,
        device,
        shared: SmolExpertWeightsOnDevice,
        preset: C.SmolVLACompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.rt = preset.rt

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _owner_coord(self, n: int) -> Tuple[int, int]:
        return self._noc[(8 + (n % 3), n // 3)]

    def _core_args(self, x: int, y: int) -> Tuple[List[int], List[int]]:
        role = _core_role(x, y, self.ncol, self.rt)
        myx, myy = self._noc[(x, y)]
        if role & R_Q:
            head = 3 * y + (x % 3)
            att_r = x // 3
            att_g = y
            kvrow = self._rect((0, y), (3 * self.rt - 1, y))
        elif role & R_K0:
            head = y
            att_r = 0
            att_g = y
            kvrow = self._rect((0, y), (3 * self.rt - 1, y))
        elif role & R_K1:
            head = y
            att_r = 1
            att_g = y
            kvrow = self._rect((0, y), (3 * self.rt - 1, y))
        elif role & R_V0:
            head = x
            att_r = 0
            att_g = x
            kvrow = self._rect((0, x), (3 * self.rt - 1, x))
        elif role & R_V1:
            head = x
            att_r = 1
            att_g = x
            kvrow = self._rect((0, x), (3 * self.rt - 1, x))
        else:
            head = att_r = att_g = 0
            kvrow = [0, 0, 0, 0]

        owner_n = (y * 3 + (x - 8)) if (role & R_OWNER) else 0
        kg = y if (role & R_MLP) else 0
        ng = x if (role & R_MLP) else 0
        nc = (3 if x < 7 else 2) if (role & R_MLP) else 0
        rlx, rly = self._noc[(0, y)] if (role & R_MLP) else (0, 0)
        row = self._rect((0, y), (7, y)) if (role & R_ROWLEAD) else [0, 0, 0, 0]
        ox = [0, 0, 0]
        oy = [0, 0, 0]
        if role & R_MLP:
            for i in range(nc):
                ox[i], oy[i] = self._owner_coord(3 * ng + i)
        bank, off8, n8_p, off16, n16_p = self.shared.core_plan[(x, y)]
        dm_args = [
            role,
            x,
            y,
            myx,
            myy,
            head,
            att_r,
            att_g,
            *kvrow,
            owner_n,
            kg,
            ng,
            nc,
            rlx,
            rly,
            *row,
            *ox,
            *oy,
            bank,
            off8,
            n8_p,
            off16,
            n16_p,
        ]
        trisc_args = [role, nc, att_r]
        return dm_args, trisc_args

    def _common_args(
        self,
        *,
        noise,
        out,
        pmask,
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        h0 = self._noc[(self.ncol - 1, 9)]
        h1 = self._noc[(self.ncol - 2, 9)]
        return [
            h0[0],
            h0[1],
            h1[0],
            h1[1],
            *self._rect((0, 0), (7, 6 if self.rt == 2 else 5)),
            *self._rect((0, 0), (3 * self.rt - 1, 4)),
            *self._rect((0, 0), (7, 7)),
            *self._rect((8, 0), (10, 7)),
            *self._rect((0, 0), (self.ncol - 1, 9)),
            addr(sh.ctrl_buf),
            addr(noise),
            addr(out),
            addr(pmask),
            addr(smask),
            addr(cos_ev),
            addr(sin_ev),
            addr(cos_od),
            addr(sin_od),
            addr(sh.step_bias),
            addr(sh.b_mlp_out),
            addr(sh.b_out),
            addr(sh.consts),
            addr(sh.w8_arena),
            addr(sh.w16_arena),
            *[addr(t) for t in k_caches],
            *[addr(t) for t in v_caches],
            *[self._noc[(x, 0)][0] for x in range(6)],
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])

        def cbd(pages, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        rt, pt = self.rt, self.pt
        return [
            cbd(rt * C.E_D, CB_IN0, bfp8, T8),
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(W16_PAGES * PAGE_TILES, CB_W16, bf16, T16),
            cbd(rt, CB_RSTD, fp32, T32),
            cbd(2 * rt, CB_QKVO, bf16, T16),
            cbd(8, CB_TAB, bf16, T16),
            cbd(C.E_HD, CB_Q, bf16, T16),
            cbd(4 * rt, CB_KSV, bf16, T16),
            cbd(1, CB_KV, bfp8, T8),
            cbd(pt + rt, CB_MSK, bf16, T16),
            cbd(8, CB_SS, bf16, T16),
            cbd(2, CB_M, bf16, T16),
            cbd(2 * C.E_HD, CB_OP, bf16, T16),
            cbd(rt * C.E_NQ, CB_CTX8, bfp8, T8),
            cbd(2, CB_PL, fp32, T32),
            cbd(2, CB_D, bf16, T16),
            cbd(C.E_HD, CB_CTXO, bfp8, T8),
            cbd(rt, CB_XRES, fp32, T32),
            cbd(rt, CB_XS, bfp8, T8),
            cbd(rt, CB_H, bfp8, T8),
            cbd(8 * rt, CB_HG, bfp8, T8),
            cbd(6 * rt, CB_DP, bfp8, T8),
            cbd(8 * rt, CB_RED, bfp8, T8),
            cbd(rt, CB_SCR, fp32, T32),
            cbd(rt, CB_ROUT, fp32, T32),
            cbd(rt, CB_XT16, bf16, T16),
            cbd(17, CB_BIAS, bf16, T16),
            cbd(3, CB_CONST, bf16, T16),
            cbd(1, CB_SYNC, bf16, SYNC_BYTES),
            cbd(1, CB_CTRL, bf16, CTRL_BYTES),
            cbd(C.E_L * 2 * pt * C.E_HD, CB_KVSTORE, bfp8, T8),
        ]

    def program(
        self,
        *,
        num_steps: int = 10,
        dt: float = -0.1,
        noise,
        out,
        pmask,
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ):
        import ttnn

        del num_steps, dt
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.rt,
            f32_bits(C.E_RMS_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN_RAW)),
            *ttnn.TensorAccessorArgs(noise).get_compile_time_args(),
        ]
        common = self._common_args(
            noise=noise,
            out=out,
            pmask=pmask,
            smask=smask,
            cos_ev=cos_ev,
            sin_ev=sin_ev,
            cos_od=cos_od,
            sin_od=sin_od,
            k_caches=k_caches,
            v_caches=v_caches,
        )
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                dm_a, tr_a = self._core_args(x, y)
                rt[x][y] = dm_a
                rt_t[x][y] = tr_a

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_RSTD, CB_PL, CB_XRES):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("SMOL_NCOL", str(self.ncol)),
            ("SMOL_MM_FID", str(self.preset.mm_fidelity)),
            ("SMOL_ATT_FID", str(self.preset.att_fidelity)),
        ]
        if os.environ.get("SMOLVLA_PROFILE") == "1":
            defines.append(("SMOL_PROFILE", "1"))
        if os.environ.get("SMOLVLA_NO_DRAM") == "1":
            defines.append(("SMOL_NO_DRAM", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=SE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SE_KERNELS["trisc"],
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
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(
        self,
        *,
        noise,
        out,
        pmask,
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> List:
        sh = self.shared
        return [
            noise,
            out,
            pmask,
            smask,
            cos_ev,
            sin_ev,
            cos_od,
            sin_od,
            sh.ctrl_buf,
            sh.step_bias,
            sh.b_mlp_out,
            sh.b_out,
            sh.consts,
            sh.w8_arena,
            sh.w16_arena,
            *k_caches,
            *v_caches,
        ]

    def run(
        self,
        *,
        num_steps: int = 10,
        dt: float = -0.1,
        noise,
        out,
        pmask,
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                noise=noise,
                out=out,
                pmask=pmask,
                smask=smask,
                cos_ev=cos_ev,
                sin_ev=sin_ev,
                cos_od=cos_od,
                sin_od=sin_od,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
            self.program(
                num_steps=num_steps,
                dt=dt,
                noise=noise,
                out=out,
                pmask=pmask,
                smask=smask,
                cos_ev=cos_ev,
                sin_ev=sin_ev,
                cos_od=cos_od,
                sin_od=sin_od,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
        )
