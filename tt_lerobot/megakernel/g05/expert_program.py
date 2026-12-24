"""Stage 3 (``G05_EXPERT``) host driver: zero-barrier continuous depth-4 trid dataflow engine."""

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
    kernel_source_digest,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_g05_constants_tensor
from .weights import G05FoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
GE_KERNELS = {r: str(KDIR / f"ge_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ge_defs.hpp (0..31)
CB_IN0, CB_W8, CB_RSTD, CB_QKVO, CB_TAB, CB_Q = 0, 1, 2, 3, 4, 5
CB_KSV, CB_KV, CB_MSK, CB_SS, CB_M, CB_PL = 6, 7, 8, 9, 10, 11
CB_D, CB_CTXO, CB_XRES, CB_H, CB_HG, CB_DP = 12, 13, 14, 15, 16, 17
CB_SCR, CB_ROUT, CB_XT32, CB_CONST, CB_SYNC, CB_CTRL = 18, 19, 20, 21, 22, 23
CB_CTX, CB_STAT, CB_W16, CB_RED, CB_ADA_RAW, CB_OP, CB_QN, CB_KVSTORE = 24, 25, 26, 27, 28, 29, 30, 31

PAGE_TILES = 8
W8_PAGES = 24
SYNC_BYTES = 32 * 16
CTRL_BYTES = 64
E_ADA_TILES = 73
T8, T16, T32 = 1088, 2048, 4096

# Role bits (must match ge_defs.hpp)
R_QKV_QG = 1 << 0
R_QKV_KV = 1 << 1
R_ATTN = 1 << 2
R_KNORM = 1 << 3
R_MLP = 1 << 4
R_ROWLEAD = 1 << 5
R_OWNER = 1 << 6
R_H0 = 1 << 7
R_H1 = 1 << 8


def _core_role(x: int, y: int, ncol: int) -> int:
    role = 0
    if x < 8 and y < 8:
        role |= R_QKV_QG | R_MLP
        if x == 0:
            role |= R_ATTN | R_ROWLEAD
    if x < 8 and 8 <= y <= 9:
        role |= R_QKV_KV
        if x == 0:
            role |= R_KNORM
    if 7 <= x <= 10 and y < 8:
        role |= R_OWNER
    if x == ncol - 1 and y == 9:
        role |= R_H0
    if x == ncol - 2 and y == 9:
        role |= R_H1
    return role


class G05ExpertWeightsOnDevice:
    """Shared 100%-bank-balanced continuous weight streams, compact AdaRMS, & ctrl_buf for Stage 3."""

    def __init__(
        self,
        device,
        weights: G05FoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.ncol = int(ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        wt_layers = [
            (w_tiles(lay.w_qkv), w_tiles(lay.w_o), w_tiles(lay.w_gu), w_tiles(lay.w_down))
            for lay in weights.expert_layers
        ]

        # Build per-core contiguous bfp8 page stream in EXACT TRISC consumption order!
        # Every op's per-core tile count is an exact multiple of PAGE_TILES=8 (ZERO padding!):
        #   QKV : 64t (8p), O: 64t (8p), GU: 128t (16p), DOWN: 64t (8p)
        core_w8: Dict[Tuple[int, int], torch.Tensor] = {}
        for y in range(10):
            for x in range(self.ncol):
                role = _core_role(x, y, self.ncol)
                chunks: List[torch.Tensor] = []
                owner_n = (y * 4 + (x - 7)) if (role & R_OWNER) else 0
                for wt_qkv, wt_o, wt_gu, wt_dn in wt_layers:
                    if role & R_QKV_QG:
                        # Q[h=y, d=x] and Gate[h=y, d=x]
                        col_q = y * C.E_HD + x
                        col_g = C.E_NQ + col_q
                        item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                        item[0::2] = wt_qkv[:, col_q]
                        item[1::2] = wt_qkv[:, col_g]
                        chunks.append(item)
                    elif role & R_QKV_KV:
                        # K[g=y-8, d=x] and V[g=y-8, d=x]
                        g = y - 8
                        col_k = 2 * C.E_NQ + g * C.E_HD + x
                        col_v = 2 * C.E_NQ + C.E_NKV + g * C.E_HD + x
                        item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                        item[0::2] = wt_qkv[:, col_k]
                        item[1::2] = wt_qkv[:, col_v]
                        chunks.append(item)
                    if role & R_OWNER:
                        chunks.append(wt_o[:, owner_n].contiguous())
                    if role & R_MLP:
                        kg, ng = y, x
                        p0 = 2 * (kg * 8 + ng)
                        for pi in (p0, p0 + 1):
                            item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                            item[0::2] = wt_gu[:, pi]
                            item[1::2] = wt_gu[:, C.E_I + pi]
                            chunks.append(item)
                        k0 = kg * 16
                        for pair_i in range(2):
                            c0 = 4 * ng + 2 * pair_i
                            c1 = c0 + 1
                            item = torch.empty(2 * 16, TILE, TILE, dtype=torch.float32)
                            item[0::2] = wt_dn[k0 : k0 + 16, c0]
                            item[1::2] = wt_dn[k0 : k0 + 16, c1]
                            chunks.append(item)
                if chunks:
                    t = torch.cat(chunks, dim=0)
                    assert t.shape[0] % PAGE_TILES == 0, (x, y, t.shape)
                    core_w8[(x, y)] = t

        # Exact phase-balanced 8-bank assignment:
        #   - x=7, y=0..7 (8 cores, 40p/L): 1 per bank (bank = y)
        #   - x=0..6, y=0..7 (56 cores, 32p/L): 7 per bank (bank = (x + y) % 8)
        #   - x=8..10, y=0..7 (24 cores, 8p/L): 3 per bank (bank = (x + y) % 8)
        #   - x=0..7, y=8..9 (16 cores, 8p/L): 2 per bank (bank = (x + y) % 8)
        # Every single phase (QKV=80p, O=32p, GU=128p, DOWN=64p) has 100.000% exact 8-bank balance!
        bank_tiles: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_pages = [0] * N_DRAM_BANKS
        self.core_plan: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        for y in range(10):
            for x in range(self.ncol):
                t = core_w8.get((x, y))
                if t is None:
                    self.core_plan[(x, y)] = (0, 0, 0)
                    continue
                b = (x + y) % N_DRAM_BANKS
                np_core = t.shape[0] // PAGE_TILES
                off = bank_pages[b] * PAGE_TILES * T8
                bank_tiles[b].append(t)
                bank_pages[b] += np_core
                self.core_plan[(x, y)] = (b, off, np_core)

        assert len(set(bank_pages)) == 1, f"Expected exact 8-bank balance, got {bank_pages}"
        max_t = bank_pages[0] * PAGE_TILES
        arena_t = torch.stack([torch.cat(bank_tiles[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        assert arena_t.shape[1] == max_t
        self.w8_arena = registry.register(
            "ge/w8_arena",
            upload_bank_striped_arena(device, arena_t, dtype=ttnn.bfloat8_b),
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

        # Resident boot-loaded W_in [32*32, 32], W_out [32*32, 32], biases, dim_mask
        wt_in = w_tiles(weights.w_exp_in)[0]  # [32, 32, 32] -> page n = W_in[:, n]
        self.win = up_bf16("ge/win", wt_in.reshape(-1, TILE))
        wt_out = w_tiles(weights.w_exp_out)[:, 0]  # [32, 32, 32] -> page k = W_out[k, 0]
        self.wout = up_bf16("ge/wout", wt_out.reshape(-1, TILE))
        self.b_in = up_bf16("ge/b_in", row_bcast_tiles(weights.b_exp_in).reshape(-1, TILE))
        self.b_out = up_bf16("ge/b_out", row_bcast_tiles(weights.b_exp_out).reshape(TILE, TILE))
        self.dim_mask = registry.register(
            "ge/dim_mask",
            ttnn.from_torch(
                C.make_libero_dim_valid_mask().contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # Compact packed QK-Norm weights: 24 layers x 8 tiles = 192 rows = 6 bf16 tiles each for Q & K (12 tiles total!)
        q_rows = torch.cat([lay.q_norm_scaled.reshape(C.E_HD, TILE) for lay in weights.expert_layers], dim=0)  # [192, 32]
        k_rows = torch.cat([lay.k_norm_1p.reshape(C.E_HD, TILE) for lay in weights.expert_layers], dim=0)      # [192, 32]
        self.qknorm = up_bf16("ge/qknorm", torch.cat([q_rows, k_rows], dim=0))  # [384, 32] = 12 tiles!

        # Compact per-Owner AdaRMS table: [32 * 73 * 32, 32] bf16 (4.78 MB total vs 95.7 MB!)
        self.ada = registry.register(
            "ge/ada",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.E_D * E_ADA_TILES * TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        # 64B DRAM control buffer [num_steps, dt_bits, ...] -> zero trace recapture on step change!
        self.ctrl_buf = registry.register(
            "ge/ctrl",
            ttnn.from_torch(
                torch.zeros((1, 16), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("ge/consts", make_g05_constants_tensor(device))

    def upload_step_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Update compact AdaRMS table & 64B ctrl_buf in fixed-address DRAM (ZERO recompile, ZERO trace recapture!)."""
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        ada_t = self.weights.build_adarms_compact(num_steps, step_dt)
        host_a = ttnn.from_torch(ada_t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_a, self.ada)

        ctrl = torch.zeros((1, 16), dtype=torch.int32)
        ctrl[0, 0] = int(num_steps)
        dt_u32 = f32_bits(step_dt)
        ctrl[0, 1] = dt_u32 if dt_u32 < (1 << 31) else (dt_u32 - (1 << 32))
        host_c = ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_c, self.ctrl_buf)


class G05ExpertProgram:
    """Persistent ``G05_EXPERT`` stage for one compiled ``PT`` (runtime ``num_steps`` via 64B ``ctrl_buf``)."""

    def __init__(
        self,
        device,
        shared: G05ExpertWeightsOnDevice,
        preset: C.G05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _owner_coord(self, n: int) -> Tuple[int, int]:
        return self._noc[(7 + (n % 4), n // 4)]

    def _core_args(self, x: int, y: int) -> Tuple[List[int], List[int]]:
        role = _core_role(x, y, self.ncol)
        myx, myy = self._noc[(x, y)]
        if role & R_QKV_QG:
            head = y
            dtile = x
            att_g = y >> 2
        elif role & R_QKV_KV:
            head = y - 8
            dtile = x
            att_g = y - 8
        else:
            head = dtile = att_g = 0

        if role & (R_ATTN | R_KNORM):
            kvcol = self._rect((0, 4 * att_g), (0, 4 * att_g + 3))
        else:
            kvcol = [0, 0, 0, 0]

        owner_n = (y * 4 + (x - 7)) if (role & R_OWNER) else 0
        kg = y if (role & R_MLP) else 0
        ng = x if (role & R_MLP) else 0
        rlx, rly = self._noc[(0, y)] if (role & (R_QKV_QG | R_QKV_KV)) else (0, 0)
        row = self._rect((0, y), (7, y)) if (role & R_ROWLEAD) else [0, 0, 0, 0]
        ox = [0, 0, 0, 0]
        oy = [0, 0, 0, 0]
        if role & R_MLP:
            for i in range(4):
                ox[i], oy[i] = self._owner_coord(4 * ng + i)
        bank, off8, n8_p = self.shared.core_plan[(x, y)]
        dm_args = [
            role,
            x,
            y,
            myx,
            myy,
            head,
            dtile,
            att_g,
            *kvcol,
            owner_n,
            kg,
            ng,
            rlx,
            rly,
            *row,
            *ox,
            *oy,
            bank,
            off8,
            n8_p,
        ]
        trisc_args = [role]
        return dm_args, trisc_args

    def _common_args(
        self,
        *,
        noise,
        out,
        pmask,
        cos_e,
        sin_e,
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
            *self._rect((0, 0), (7, 9)),
            *self._rect((0, 0), (7, 7)),
            *self._rect((7, 0), (10, 7)),
            *self._rect((0, 0), (self.ncol - 1, 9)),
            addr(sh.ctrl_buf),
            addr(noise),
            addr(out),
            addr(pmask),
            addr(cos_e),
            addr(sin_e),
            addr(sh.dim_mask),
            addr(sh.b_in),
            addr(sh.b_out),
            addr(sh.win),
            addr(sh.wout),
            addr(sh.qknorm),
            addr(sh.ada),
            addr(sh.consts),
            addr(sh.w8_arena),
            *[addr(t) for t in k_caches],
            *[addr(t) for t in v_caches],
            *[self._noc[(0, yy)][1] for yy in range(8)],
        ]

    def _cb_descriptors(self):
        import ttnn

        cc = ttnn.CoreCoord
        cr = ttnn.CoreRange
        crs = ttnn.CoreRangeSet

        all_cores = crs([cr(cc(0, 0), cc(self.ncol - 1, 9))])
        h0_cores = crs([cr(cc(self.ncol - 1, 9), cc(self.ncol - 1, 9))])
        owner_cores = crs([cr(cc(7, 0), cc(10, 7))])
        h1_owner_cores = crs([cr(cc(7, 0), cc(10, 7)), cr(cc(self.ncol - 2, 9), cc(self.ncol - 2, 9))])
        attn_cores = crs([cr(cc(0, 0), cc(0, 7))])

        def cbd(pages, idx, fmt, page, ranges=all_cores):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=ranges,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        op_pages = 16 if self.pt >= 8 else 1
        return [
            # Uniform CBs 0..23 (identical L1 base on all 110 cores!)
            cbd(C.E_D, CB_IN0, bfp8, T8),
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(1, CB_RSTD, fp32, T32),
            cbd(2, CB_QKVO, bf16, T16),
            cbd(10, CB_TAB, bf16, T16),
            cbd(16, CB_Q, bf16, T16),
            cbd(16, CB_KSV, bf16, T16),
            cbd(1, CB_KV, bfp8, T8),
            cbd(9, CB_MSK, bf16, T16),
            cbd(10, CB_SS, bf16, T16),
            cbd(2, CB_M, bf16, T16),
            cbd(2, CB_PL, fp32, T32),
            cbd(2, CB_D, bf16, T16),
            cbd(C.E_HD, CB_CTXO, bfp8, T8),
            cbd(1, CB_XRES, fp32, T32),
            cbd(2, CB_H, bfp8, T8),
            cbd(16, CB_HG, bfp8, T8),
            cbd(4, CB_DP, bfp8, T8),
            cbd(2, CB_SCR, fp32, T32),
            cbd(1, CB_ROUT, fp32, T32),
            cbd(1, CB_XT32, fp32, T32),
            cbd(3, CB_CONST, bf16, T16),
            cbd(1, CB_SYNC, bf16, SYNC_BYTES),
            cbd(1, CB_CTRL, bf16, CTRL_BYTES),
            # Role-specific CBs 24..31
            cbd(C.E_NQ, CB_CTX, bfp8, T8, h1_owner_cores),
            cbd(C.E_D, CB_STAT, bfp8, T8, h0_cores),
            cbd(C.E_D, CB_W16, bf16, T16, h0_cores),
            cbd(8, CB_RED, bfp8, T8, owner_cores),
            cbd(E_ADA_TILES, CB_ADA_RAW, bf16, T16, owner_cores),
            cbd(op_pages, CB_OP, bf16, T16, attn_cores),
            cbd(C.E_HD, CB_QN, bf16, T16, attn_cores),
            cbd(C.P_N_FULL * 2 * self.pt * C.E_HD, CB_KVSTORE, bfp8, T8, attn_cores),
        ]

    def program(
        self,
        *,
        num_steps: int = 10,
        dt: float = -0.1,
        noise,
        out,
        pmask,
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ):
        import ttnn

        del num_steps, dt
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            f32_bits(C.E_RMS_EPS),
            *ttnn.TensorAccessorArgs(noise).get_compile_time_args(),
        ]
        common = self._common_args(
            noise=noise,
            out=out,
            pmask=pmask,
            cos_e=cos_e,
            sin_e=sin_e,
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

        kver = kernel_source_digest([KDIR / "g05_common.hpp", KDIR / "ge_defs.hpp", *GE_KERNELS.values()])
        defines = [
            ("G05_NCOL", str(self.ncol)),
            ("G05_MM_FID", str(self.preset.mm_fidelity)),
            ("G05_ATT_FID", str(self.preset.att_fidelity)),
            ("G05_KVER", f"0x{kver[:8]}"),
        ]
        if os.environ.get("G05_NO_DRAM") == "1":
            defines.append(("G05_NO_DRAM", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=GE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GE_KERNELS["trisc"],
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
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> List:
        sh = self.shared
        return [
            noise,
            out,
            pmask,
            cos_e,
            sin_e,
            sh.ctrl_buf,
            sh.dim_mask,
            sh.b_in,
            sh.b_out,
            sh.win,
            sh.wout,
            sh.qknorm,
            sh.ada,
            sh.consts,
            sh.w8_arena,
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
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                noise=noise,
                out=out,
                pmask=pmask,
                cos_e=cos_e,
                sin_e=sin_e,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
            self.program(
                num_steps=num_steps,
                dt=dt,
                noise=noise,
                out=out,
                pmask=pmask,
                cos_e=cos_e,
                sin_e=sin_e,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
        )
