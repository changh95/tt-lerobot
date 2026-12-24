"""Stage 3 (``DM05_EXPERT``) host driver v2: zero-barrier 64-core continuous depth-4 trid dataflow engine."""

from __future__ import annotations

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
from . import config as C
from .vision_program import make_base_constants_tensor
from .weights import DM05FoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
DE_KERNELS = {r: str(KDIR / f"de_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match de_defs.hpp
CB_IN0, CB_W8, CB_RSTD, CB_MOD, CB_TAB, CB_HEAD, CB_QKVO = 0, 1, 2, 3, 4, 5, 6
CB_Q, CB_KSV, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP, CB_PL = 7, 8, 9, 10, 11, 12, 13, 14
CB_PART, CB_PM, CB_PL_IN, CB_D, CB_CTXO, CB_XRES, CB_TMP = 15, 16, 17, 18, 19, 20, 21
CB_XS, CB_H, CB_HG, CB_DP, CB_RED, CB_STO, CB_BIAS = 22, 23, 24, 25, 26, 27, 28
CB_CONST, CB_CTRL, CB_SYNC = 29, 30, 31

PAGE_TILES = 8
W8_PAGES = 40
MOD_VECS_PER_STEP = C.E_L * 6 + 2  # 206
MOD_STEP_BYTES = MOD_VECS_PER_STEP * 64
MOD_MAX_BYTES = C.MAX_NUM_STEPS * MOD_STEP_BYTES
EVEC_BYTES = C.E_L * 2 * 64
SYNC_BYTES = 2048
CTRL_BYTES = 64
SYNC_TOTAL_BYTES = SYNC_BYTES + MOD_MAX_BYTES + EVEC_BYTES
T8, T16, T32 = 1088, 2048, 4096

# Role bits (must match de_defs.hpp)
R_COMPUTE = 1 << 0
R_Q = 1 << 1
R_K = 1 << 2
R_V = 1 << 3
R_QLEAD = 1 << 4
R_KLEAD = 1 << 5
R_KVREAD = 1 << 6
R_LASTCH = 1 << 7
R_OWNER = 1 << 8
R_PHUB = 1 << 9
R_H0 = 1 << 10
R_H1 = 1 << 11
R_H2 = 1 << 12


def _core_role(x: int, y: int, ncol: int) -> int:
    role = 0
    if x < 8 and y < 8:
        role |= R_COMPUTE
        if x < 4:
            role |= R_Q
            if x == 0:
                role |= R_QLEAD
            if (y & 1) == 0:
                role |= R_KVREAD
            if x == 3:
                role |= R_LASTCH
        else:
            role |= R_OWNER
            if y < 4:
                role |= R_K
                if x == 4:
                    role |= R_KLEAD
            else:
                role |= R_V
    elif x == 8 and y < 4:
        role |= R_PHUB
    elif y == 9:
        if x == ncol - 1:
            role |= R_H0
        elif x == ncol - 2:
            role |= R_H1
        elif x == ncol - 3:
            role |= R_H2
    return role


class DM05ExpertWeightsOnDevice:
    """Shared bank-balanced continuous bfp8 weight arena, compact MOD_TAB/EVEC, & 64B ctrl_buf."""

    def __init__(
        self,
        device,
        weights: DM05FoldedWeights,
        max_pt: int,
        max_rt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        self.max_rt = int(max_rt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Pre-tile all 34 expert layers once in host RAM
        wt_layers = [
            (w_tiles(lay.w_qkv), w_tiles(lay.w_o), w_tiles(lay.w_gu), w_tiles(lay.w_down))
            for lay in weights.expert_layers
        ]

        # Build exact 8-bank balanced per-core continuous bfp8 streams for the 64 R_COMPUTE cores (x=0..7, y=0..7):
        #   bank = (x + y) % 8 -> EXACTLY 8 cores per bank, EXACTLY 34 * 36 = 1,224 pages/core (zero padding waste!)
        bank_streams: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        self.core_plan: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        pages_per_core = C.E_L * 36  # 1,224 pages = 9,792 tiles

        for y in range(8):
            for x in range(8):
                chunks: List[torch.Tensor] = []
                # Determine QKV head/pair & O_proj col/half & MLP (kg, ng)
                if x < 4:
                    qkv_h = y
                    qkv_d = x
                    o_n = y * 4 + x
                    o_k0 = 0
                else:
                    qkv_h = (8 + y) if y < 4 else (12 + (y - 4))
                    qkv_d = x - 4
                    o_n = y * 4 + (x - 4)
                    o_k0 = 32
                col0 = qkv_h * C.E_HD + qkv_d
                col1 = col0 + 4
                kg = y
                ng = x
                gu_p0 = 16 * kg + 2 * ng
                dn_k0 = 16 * kg

                for wt_qkv, wt_o, wt_gu, wt_dn in wt_layers:
                    # 1. K_QKV: 64 tiles (8 pages), interleaved split-half pair (col0, col1)
                    qkv_it = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                    qkv_it[0::2] = wt_qkv[:, col0]
                    qkv_it[1::2] = wt_qkv[:, col1]
                    chunks.append(qkv_it)

                    # 2. K_O: 32 tiles (4 pages), half of K=64
                    chunks.append(wt_o[o_k0 : o_k0 + 32, o_n].contiguous())

                    # 3. K_GU: 2 pairs x 64 tiles = 128 tiles (16 pages), interleaved [up, gate]
                    for j in range(2):
                        p = gu_p0 + j
                        gu_it = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                        gu_it[0::2] = wt_gu[:, p]
                        gu_it[1::2] = wt_gu[:, C.E_I + p]
                        chunks.append(gu_it)

                    # 4. K_DOWN: 2 pairs x 32 tiles = 64 tiles (8 pages), K=16, ct=2
                    for j in range(2):
                        c0 = 4 * ng + 2 * j
                        dn_it = torch.empty(2 * 16, TILE, TILE, dtype=torch.float32)
                        dn_it[0::2] = wt_dn[dn_k0 : dn_k0 + 16, c0]
                        dn_it[1::2] = wt_dn[dn_k0 : dn_k0 + 16, c0 + 1]
                        chunks.append(dn_it)

                stream = torch.cat(chunks, dim=0)
                assert stream.shape[0] == pages_per_core * PAGE_TILES
                bank = (x + y) % N_DRAM_BANKS
                slot_idx = len(bank_streams[bank])
                off8 = slot_idx * pages_per_core * PAGE_TILES * T8
                bank_streams[bank].append(stream)
                self.core_plan[(x, y)] = (bank, off8, pages_per_core)

        arena_8 = torch.stack([torch.cat(bank_streams[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w8_arena = registry.register(
            "de/w8_arena",
            upload_bank_striped_arena(device, arena_8, dtype=ttnn.bfloat8_b),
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

        # W_in (32 tiles), b_in (32 tiles), W_out (32 tiles), b_out (1 tile) — loaded once at boot!
        wt_in = w_tiles(weights.w_action_in_masked)[0]  # [32, 32, 32]
        wt_out = w_tiles(weights.w_action_out)[:, 0]    # [32, 32, 32]
        self.win = up_bf16("de/win", wt_in.reshape(-1, TILE))
        self.b_in = up_bf16("de/b_in", row_bcast_tiles(weights.b_action_in).reshape(-1, TILE))
        self.wout = up_bf16("de/wout", wt_out.reshape(-1, TILE))
        self.b_out = up_bf16("de/b_out", row_bcast_tiles(weights.b_action_out).reshape(TILE, TILE))

        # Compact EVEC: ROW_MAJOR bf16 [8, 34 * 2 * 32] (rows 0..3 = Q pairs d=0..3, rows 4..7 = K pairs d=0..3)
        evec_rm = torch.empty(8, C.E_L, 2, TILE, dtype=torch.bfloat16)
        for l, lay in enumerate(weights.expert_layers):
            qw = lay.q_norm_w_scaled.to(torch.bfloat16).reshape(C.E_HD, TILE)
            kw = lay.k_norm_w.to(torch.bfloat16).reshape(C.E_HD, TILE)
            for d in range(4):
                evec_rm[d, l, 0] = qw[d]
                evec_rm[d, l, 1] = qw[d + 4]
                evec_rm[4 + d, l, 0] = kw[d]
                evec_rm[4 + d, l, 1] = kw[d + 4]
        self.evec_compact = registry.register(
            "de/evec_compact",
            ttnn.from_torch(
                evec_rm.reshape(8, -1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # Compact MOD_TAB: ROW_MAJOR bf16 [32 * MAX_NUM_STEPS, 206 * 32] (6.75 MB vs 216 MB!)
        self.mod_compact = registry.register(
            "de/mod_compact",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.E_D * C.MAX_NUM_STEPS, MOD_VECS_PER_STEP * TILE]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                device,
                dram,
            ),
        )

        # 64B DRAM runtime control buffer [num_steps, dt_bits] -> zero trace recapture!
        self.ctrl_buf = registry.register(
            "de/ctrl",
            ttnn.from_torch(
                torch.zeros((1, 16), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("de/consts", make_base_constants_tensor(device))
        )

    def upload_step_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Recompute & upload compact MOD_TAB + 64B ctrl_buf for runtime ``(num_steps, dt)`` without trace recapture."""
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        tab = self.weights.precompute_step_mod_table(int(num_steps), step_dt)  # [num_steps, 206, 1024]
        # Pack as [32, MAX_NUM_STEPS, 206, 32] -> row (n * MAX_NUM_STEPS + s) has 206*32 bf16 = 13,184 B
        full = torch.zeros(C.E_D, C.MAX_NUM_STEPS, MOD_VECS_PER_STEP, TILE, dtype=torch.bfloat16)
        tab_n = tab.to(torch.bfloat16).reshape(int(num_steps), MOD_VECS_PER_STEP, C.E_D, TILE).permute(2, 0, 1, 3)
        full[:, : int(num_steps)] = tab_n
        host_m = ttnn.from_torch(
            full.reshape(C.E_D * C.MAX_NUM_STEPS, MOD_VECS_PER_STEP * TILE).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.copy_host_to_device_tensor(host_m, self.mod_compact)

        ctrl = torch.zeros((1, 16), dtype=torch.int32)
        ctrl[0, 0] = int(num_steps)
        dt_u32 = f32_bits(step_dt)
        ctrl[0, 1] = dt_u32 if dt_u32 < (1 << 31) else (dt_u32 - (1 << 32))
        host_c = ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_c, self.ctrl_buf)


class DM05ExpertProgram:
    """Persistent ``DM05_EXPERT`` stage v2 for one compiled ``(PT, RT)`` pair."""

    def __init__(
        self,
        device,
        shared: DM05ExpertWeightsOnDevice,
        preset: C.DM05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.rt = preset.rt
        self.nkt = self.pt + self.rt
        self.max_cht = (self.nkt + 3) // 4  # <= 7 for all presets

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _chunk_geom(self, c: int) -> Tuple[int, int, int]:
        q, rem = divmod(self.nkt, 4)
        chn = q + (1 if c < rem else 0)
        kt0 = c * q + min(c, rem)
        npre = 0 if kt0 >= self.pt else min(chn, self.pt - kt0)
        return kt0, chn, npre

    def _core_args(self, x: int, y: int) -> Tuple[List[int], List[int]]:
        role = _core_role(x, y, self.ncol)
        qkv_d = (x if x < 4 else x - 4) if (role & R_COMPUTE) else 0
        if role & R_Q:
            qkv_h = y
            att_g = y >> 1
            att_c = x
            kt0, chn, npre = self._chunk_geom(att_c)
            qklx, qkly = self._noc[(0, y)]
            qkrow = self._rect((0, y), (3, y))
            kvpx, kvpy = self._noc[(x, y + 1 if (y & 1) == 0 else y - 1)]
            op1x, op1y = self._noc[(x + 4, y)]
        elif role & R_K:
            qkv_h = y
            att_g = y
            att_c = kt0 = chn = npre = 0
            qklx, qkly = self._noc[(4, y)]
            qkrow = self._rect((4, y), (7, y))
            kvpx = kvpy = op1x = op1y = 0
        elif role & R_V:
            qkv_h = y - 4
            att_g = y - 4
            att_c = kt0 = chn = npre = 0
            qklx = qkly = 0
            qkrow = [0, 0, 0, 0]
            kvpx = kvpy = op1x = op1y = 0
        else:
            qkv_h = att_g = att_c = kt0 = chn = npre = 0
            qklx = qkly = 0
            qkrow = [0, 0, 0, 0]
            kvpx = kvpy = op1x = op1y = 0

        if role & (R_K | R_V):
            ksv0x, ksv0y = self._noc[(3, 2 * att_g)]
            ksv1x, ksv1y = self._noc[(3, 2 * att_g + 1)]
        else:
            ksv0x = ksv0y = ksv1x = ksv1y = 0

        if role & R_OWNER:
            owner_n = y * 4 + (x - 4)
            phub_idx = y >> 1
            phubx, phuby = self._noc[(8, phub_idx)]
            phub_slot = (y & 1) * 4 + (x - 4)
        elif role & R_PHUB:
            owner_n = 0
            phubx = phuby = 0
            phub_slot = y
        else:
            owner_n = phubx = phuby = phub_slot = 0

        if role & R_COMPUTE:
            rlx, rly = self._noc[(0, y)]
            mrow = self._rect((1, y), (7, y))
            ox = [self._noc[(4 + i, x)][0] for i in range(4)]
            oy = [self._noc[(4 + i, x)][1] for i in range(4)]
            bank, off8, n8_p = self.shared.core_plan[(x, y)]
        else:
            rlx = rly = 0
            mrow = [0, 0, 0, 0]
            ox = [0, 0, 0, 0]
            oy = [0, 0, 0, 0]
            bank = off8 = n8_p = 0

        dm_args = [
            role,
            x,
            y,
            qkv_d,
            qkv_h,
            att_g,
            att_c,
            kt0,
            chn,
            npre,
            qklx,
            qkly,
            *qkrow,
            kvpx,
            kvpy,
            ksv0x,
            ksv0y,
            ksv1x,
            ksv1y,
            op1x,
            op1y,
            owner_n,
            phubx,
            phuby,
            phub_slot,
            rlx,
            rly,
            *mrow,
            *ox,
            *oy,
            bank,
            off8,
            n8_p,
        ]
        trisc_args = [role, chn, npre]
        return dm_args, trisc_args

    def _common_args(
        self,
        *,
        noise,
        out,
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        h0 = self._noc[(self.ncol - 1, 9)]
        h1 = self._noc[(self.ncol - 2, 9)]
        h2 = self._noc[(self.ncol - 3, 9)]
        return [
            h0[0],
            h0[1],
            h1[0],
            h1[1],
            h2[0],
            h2[1],
            *self._rect((0, 0), (7, 7)),
            *self._rect((0, 0), (3, 7)),
            *self._rect((4, 0), (7, 7)),
            *self._rect((0, 0), (self.ncol - 1, 9)),
            addr(sh.ctrl_buf),
            addr(noise),
            addr(out),
            addr(k_all),
            addr(v_all),
            addr(pmask),
            addr(smask),
            addr(cos_sl),
            addr(sin_sl),
            addr(cos_fu),
            addr(sin_fu),
            addr(sh.mod_compact),
            addr(sh.evec_compact),
            addr(sh.win),
            addr(sh.b_in),
            addr(sh.wout),
            addr(sh.b_out),
            addr(sh.consts),
            addr(sh.w8_arena),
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
        rt = self.rt
        mcht = self.max_cht
        return [
            cbd(rt * C.E_D, CB_IN0, bfp8, T8),
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(rt, CB_RSTD, fp32, T32),
            cbd(4, CB_MOD, bf16, T16),
            cbd(8 * rt, CB_TAB, bf16, T16),
            cbd(2 * rt, CB_HEAD, bf16, T16),
            cbd(2 * rt, CB_QKVO, bf16, T16),
            cbd(C.E_HD * rt, CB_Q, bf16, T16),
            cbd(2 * C.E_HD * rt, CB_KSV, bf16, T16),
            cbd(2 * mcht * C.E_HD, CB_KV, bfp8, T8),
            cbd(mcht * rt, CB_MSK, bf16, T16),
            cbd(8, CB_SS, bf16, T16),
            cbd(1, CB_M, bf16, T16),
            cbd(C.E_HD, CB_OP, bf16, T16),
            cbd(1, CB_PL, fp32, T32),
            cbd(3 * C.E_HD, CB_PART, bf16, T16),
            cbd(3, CB_PM, bf16, T16),
            cbd(3, CB_PL_IN, fp32, T32),
            cbd(4, CB_D, bf16, T16),
            cbd(C.E_HD, CB_CTXO, bfp8, T8),
            cbd(rt, CB_XRES, fp32, T32),
            cbd(rt, CB_TMP, fp32, T32),
            cbd(rt, CB_XS, bfp8, T8),
            cbd(2 * rt, CB_H, bfp8, T8),
            cbd(16 * rt, CB_HG, bfp8, T8),
            cbd(4 * rt, CB_DP, fp32, T32),
            cbd(8 * rt, CB_RED, fp32, T32),
            cbd(rt, CB_STO, fp32, T32),
            cbd(33, CB_BIAS, bf16, T16),
            cbd(3, CB_CONST, bf16, T16),
            cbd(1, CB_CTRL, bf16, CTRL_BYTES),
            cbd(1, CB_SYNC, bf16, SYNC_TOTAL_BYTES),
        ]

    def program(
        self,
        *,
        num_steps: int = 10,
        dt: float = -0.1,
        noise,
        out,
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ):
        import ttnn

        del num_steps, dt
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            self.rt,
            self.max_cht,
            f32_bits(C.E_RMS_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            f32_bits(1.0 / float(C.E_HD_RAW)),
            *ttnn.TensorAccessorArgs(noise).get_compile_time_args(),
        ]
        common = self._common_args(
            noise=noise,
            out=out,
            k_all=k_all,
            v_all=v_all,
            pmask=pmask,
            smask=smask,
            cos_sl=cos_sl,
            sin_sl=sin_sl,
            cos_fu=cos_fu,
            sin_fu=sin_fu,
        )
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                dm_a, tr_a = self._core_args(x, y)
                rt[x][y] = dm_a
                rt_t[x][y] = tr_a

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_RSTD, CB_PL, CB_PL_IN, CB_XRES, CB_TMP):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("DM05_NCOL", str(self.ncol)),
            ("DM05_MM_FID", str(self.preset.mm_fidelity)),
            ("DM05_ATT_FID", str(self.preset.att_fidelity)),
        ]
        import os
        if os.environ.get("DM05_DE_DBG") == "1":
            defines.append(("DE_DBG", "1"))
        if os.environ.get("DM05_NO_DRAM") == "1":
            defines.append(("DM05_NO_DRAM", "1"))
        if os.environ.get("DM05_DE_PROF") == "1":
            defines.append(("DE_PROF", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=DE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DE_KERNELS["trisc"],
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
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ) -> List:
        sh = self.shared
        return [
            noise,
            out,
            k_all,
            v_all,
            pmask,
            smask,
            cos_sl,
            sin_sl,
            cos_fu,
            sin_fu,
            sh.ctrl_buf,
            sh.mod_compact,
            sh.evec_compact,
            sh.win,
            sh.b_in,
            sh.wout,
            sh.b_out,
            sh.consts,
            sh.w8_arena,
        ]

    def run(
        self,
        *,
        num_steps: int = 10,
        dt: float = -0.1,
        noise,
        out,
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                noise=noise,
                out=out,
                k_all=k_all,
                v_all=v_all,
                pmask=pmask,
                smask=smask,
                cos_sl=cos_sl,
                sin_sl=sin_sl,
                cos_fu=cos_fu,
                sin_fu=sin_fu,
            ),
            self.program(
                num_steps=num_steps,
                dt=dt,
                noise=noise,
                out=out,
                k_all=k_all,
                v_all=v_all,
                pmask=pmask,
                smask=smask,
                cos_sl=cos_sl,
                sin_sl=sin_sl,
                cos_fu=cos_fu,
                sin_fu=sin_fu,
            ),
        )
