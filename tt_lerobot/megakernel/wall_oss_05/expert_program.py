"""Stage 3 (``W05_EXPERT``) host driver: Zero-Barrier 64-Core Continuous Depth-4 Trid 36L Action Expert."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .prefix_program import make_prefix_constants_tensor
from .weights import WallOSS05FoldedWeights, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
WE_KERNELS = {r: str(KDIR / f"we_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match we_defs.hpp (32 CBs: 0..31)
CB_IN0, CB_W8, CB_RSTD, CB_MOD, CB_TAB, CB_QKVO = 0, 1, 2, 3, 4, 5
CB_Q, CB_ROT, CB_KVGATH, CB_KSV, CB_KV, CB_MSK = 6, 7, 8, 9, 10, 11
CB_SS, CB_M, CB_OP, CB_PL, CB_PART, CB_PM, CB_PL_IN = 12, 13, 14, 15, 16, 17, 18
CB_D, CB_CTXO, CB_XRES, CB_XS, CB_H, CB_HG, CB_DP = 19, 20, 21, 22, 23, 24, 25
CB_RED, CB_STO, CB_BIAS, CB_CONST, CB_CTRL, CB_SYNC = 26, 27, 28, 29, 30, 31

T8, T16, T32 = 1088, 2048, 4096
PAGE_TILES = 8
W8_PAGES = 40
RSTD_PER_STEP = 1 + 2 * C.E_DEPTH  # 73
SYNC_BYTES = 2048
GAM_BYTES = RSTD_PER_STEP * 64     # 4,672 B
BSTEP_BYTES = C.MAX_NUM_STEPS * 64 # 1,024 B
QBV_BYTES = C.E_DEPTH * 64         # 2,304 B
KVBV_BYTES = C.E_DEPTH * 64        # 2,304 B
CTRL_BYTES = 128
SYNC_TOTAL_BYTES = SYNC_BYTES + GAM_BYTES + BSTEP_BYTES + QBV_BYTES + KVBV_BYTES

# Role bits matching we_defs.hpp
R_COMPUTE = 1 << 0
R_LO      = 1 << 1
R_OWNER   = 1 << 2
R_QLEAD   = 1 << 3
R_LASTCH  = 1 << 4
R_KROPE   = 1 << 5
R_VGATH   = 1 << 6
R_KVREAD  = 1 << 7
R_ROWLEAD = 1 << 8
R_PHUB    = 1 << 9
R_H0      = 1 << 10
R_H1      = 1 << 11
R_H2      = 1 << 12


def _core_role(x: int, y: int, ncol: int) -> int:
    role = 0
    if x < 8 and y < 8:
        role |= R_COMPUTE
        if y == 0:
            role |= R_KVREAD
        if x == 0:
            role |= R_ROWLEAD
        if x < 4:
            role |= R_LO
            if x == 0:
                role |= R_QLEAD
            elif x == 3:
                role |= R_LASTCH
                if y in (0, 4):
                    role |= R_KROPE
        else:
            role |= R_OWNER
            if x == 4:
                role |= R_QLEAD
            elif x == 7:
                role |= R_LASTCH
                if y in (0, 4):
                    role |= R_VGATH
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


def build_expert_8bank_arena(weights: WallOSS05FoldedWeights) -> Tuple[torch.Tensor, Dict[Tuple[int, int], Tuple[int, int, int]]]:
    """Pack exact 8-bank balanced per-core continuous bfp8 weight stream for all 64 compute cores.

    ``bank = (x + y) % 8`` -> EXACTLY 8 cores/bank, EXACTLY ``2 + 36 * 21 = 758`` pages/core (0 padding waste!).
    """
    wt_w3 = w_tiles(weights.act_w3)  # [32, 32, 32, 32]
    wt_layers = [
        (
            w_tiles(lay.w_q),     # [32, 64]
            w_tiles(lay.w_k),     # [32, 8]
            w_tiles(lay.w_v),     # [32, 8]
            w_tiles(lay.w_o),     # [64, 32]
            w_tiles(lay.w_gu),    # [32, 128] ([up(64) | gate(64)])
            w_tiles(lay.w_down),  # [64, 32]
        )
        for lay in weights.expert_layers
    ]

    pages_per_core = 2 + C.E_DEPTH * 21  # 758 pages = 6,064 tiles
    bank_streams: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    core_plan: Dict[Tuple[int, int], Tuple[int, int, int]] = {}

    for y in range(8):
        for x in range(8):
            chunks: List[torch.Tensor] = []
            is_lo = x < 4
            att_c = x if is_lo else (x - 4)
            qh = y if is_lo else (8 + y)
            owner_n = y * 4 + att_c
            kv_g = y >> 2
            kv_d = y & 3
            h_col = y * 8 + x
            dn_k0 = y * 8

            # 0. W_3: 2-way K-split (16 tiles = 2 pages)
            w3_k0 = 0 if is_lo else 16
            chunks.append(wt_w3[w3_k0 : w3_k0 + 16, owner_n].contiguous())

            # 1..36. 36 Action Expert layers (21 pages/layer)
            for wt_q, wt_k, wt_v, wt_o, wt_gu, wt_dn in wt_layers:
                # Q: 32 tiles (4 pages)
                chunks.append(wt_q[:, qh * C.E_HD + att_c].contiguous())
                # K (x<4) or V (x>=4): 8 tiles (1 page, 4-way K-split)
                kv_k0 = att_c * 8
                if is_lo:
                    chunks.append(wt_k[kv_k0 : kv_k0 + 8, kv_g * C.E_HD + kv_d].contiguous())
                else:
                    chunks.append(wt_v[kv_k0 : kv_k0 + 8, kv_g * C.E_HD + kv_d].contiguous())
                # O: 32 tiles (4 pages, 2-way K-split over K=64)
                o_k0 = 0 if is_lo else 32
                chunks.append(wt_o[o_k0 : o_k0 + 32, owner_n].contiguous())
                # GU: 64 tiles (8 pages, interleaved [up, gate])
                gu_it = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.bfloat16)
                gu_it[0::2] = wt_gu[:, h_col]
                gu_it[1::2] = wt_gu[:, C.E_I + h_col]
                chunks.append(gu_it)
                # DOWN: 32 tiles (4 pages, 2 pairs of ct=2 over K=8)
                for j in range(2):
                    c0 = 4 * x + 2 * j
                    dn_it = torch.empty(16, TILE, TILE, dtype=torch.bfloat16)
                    dn_it[0::2] = wt_dn[dn_k0 : dn_k0 + 8, c0]
                    dn_it[1::2] = wt_dn[dn_k0 : dn_k0 + 8, c0 + 1]
                    chunks.append(dn_it)

            stream = torch.cat(chunks, dim=0)
            assert stream.shape[0] == pages_per_core * PAGE_TILES, (x, y, stream.shape[0])
            bank = (x + y) % N_DRAM_BANKS
            slot_idx = len(bank_streams[bank])
            off8 = slot_idx * pages_per_core * PAGE_TILES * T8
            bank_streams[bank].append(stream)
            core_plan[(x, y)] = (bank, off8, pages_per_core)

    arena_8 = torch.stack([torch.cat(bank_streams[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
    return arena_8, core_plan


class WallOSS05ExpertWeightsOnDevice:
    """Shared Stage 3 8-bank continuous bfp8 arena, compact L1 bias/gamma tables, & fixed-address runtime buffers."""

    def __init__(
        self,
        device,
        weights: WallOSS05FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # 1. Exact 8-bank balanced continuous bfp8 arena (422.26 MB)
        arena_8, self.core_plan = build_expert_8bank_arena(weights)
        self.w8_arena = registry.register(
            "we/w8_arena",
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

        # 2. Boot-resident W_in (32 tiles) & W_out (32 tiles)
        wt_in = w_tiles(weights.act_win_folded)[0]  # [32, 32, 32]
        wt_out = w_tiles(weights.act_wout)[:, 0]    # [32, 32, 32]
        self.win = up_bf16("we/win", wt_in.reshape(-1, TILE))
        self.wout = up_bf16("we/wout", wt_out.reshape(-1, TILE))

        # 3. Compact GAM [32, 73 * 32] bf16 RM: per-owner [ln1(0), ln2(0), ln1(1), ..., ln2(35), final_norm]
        gam_rm = torch.empty(C.E_D, RSTD_PER_STEP, TILE, dtype=torch.bfloat16)
        for l, lay in enumerate(weights.expert_layers):
            gam_rm[:, 2 * l + 0, :] = lay.ln1_w.reshape(C.E_D, TILE)
            gam_rm[:, 2 * l + 1, :] = lay.ln2_w.reshape(C.E_D, TILE)
        gam_rm[:, 2 * C.E_DEPTH, :] = weights.expert_final_norm_w.reshape(C.E_D, TILE)
        self.gam = registry.register(
            "we/gam",
            ttnn.from_torch(
                gam_rm.reshape(C.E_D, -1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 4. Compact QBV [64, 36 * 32] bf16 RM (row = qh * 4 + d) & KVBV [16, 36 * 32] bf16 RM ([0..7]=K, [8..15]=V)
        qbv_rm = torch.empty(C.E_NQ, C.E_DEPTH, TILE, dtype=torch.bfloat16)
        kvbv_rm = torch.empty(2 * C.E_NKV, C.E_DEPTH, TILE, dtype=torch.bfloat16)
        for l, lay in enumerate(weights.expert_layers):
            qbv_rm[:, l, :] = lay.b_q.reshape(C.E_NQ, TILE)
            kvbv_rm[: C.E_NKV, l, :] = lay.b_k.reshape(C.E_NKV, TILE)
            kvbv_rm[C.E_NKV :, l, :] = lay.b_v.reshape(C.E_NKV, TILE)
        self.qbv = registry.register(
            "we/qbv",
            ttnn.from_torch(
                qbv_rm.reshape(C.E_NQ, -1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.kvbv = registry.register(
            "we/kvbv",
            ttnn.from_torch(
                kvbv_rm.reshape(2 * C.E_NKV, -1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.consts = (
            consts if consts is not None else registry.register("we/consts", make_prefix_constants_tensor(device))
        )

        # 5. Fixed-address runtime buffers (updated in-place BEFORE trace replay -> ZERO recapture!)
        self.bstep = registry.register(
            "we/bstep",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.E_D, C.MAX_NUM_STEPS * TILE]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                device,
                dram,
            ),
        )
        self.ctrl = registry.register(
            "we/ctrl",
            ttnn.from_torch(
                torch.zeros(1, CTRL_BYTES // 4, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.act_rope = registry.register(
            "we/act_rope",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([8 * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.noise = registry.register(
            "we/noise",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self.out = registry.register(
            "we/out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )

        self._last_sched_key: Optional[Tuple[int, bytes]] = None
        self._last_rope_key: Optional[int] = None

    def update_runtime(
        self,
        num_steps: int,
        dof_mask: Optional[torch.Tensor | np.ndarray] = None,
    ) -> None:
        """Update fixed-address 128B ``ctrl`` & compact ``bstep`` in-place (ZERO trace recapture!)."""
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside 1..{C.MAX_NUM_STEPS}")
        if dof_mask is None:
            dm_bytes = b"all1"
        else:
            dm_arr = np.asarray(dof_mask, dtype=np.float32).reshape(-1, C.E_ACTION_DIM)[0]
            dm_bytes = dm_arr.tobytes()

        key = (n, dm_bytes)
        if self._last_sched_key == key:
            return

        dts, b_step = self.weights.precompute_step_schedule(n, dof_mask)  # dts [n], b_step [n, 1024] bf16

        ctrl_u32 = np.zeros((1, CTRL_BYTES // 4), dtype=np.uint32)
        ctrl_u32[0, 0] = np.uint32(n)
        for s in range(n):
            ctrl_u32[0, 1 + s] = np.uint32(f32_bits(float(dts[s].item())))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.from_numpy(ctrl_u32.view(np.int32).copy()),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            self.ctrl,
        )

        # Pack bstep as [32, MAX_STEPS * 32] -> row owner_n holds 16 * 64B = 1,024 B contiguous!
        full = torch.zeros(C.E_D, C.MAX_NUM_STEPS, TILE, dtype=torch.bfloat16)
        full[:, :n, :] = b_step.reshape(n, C.E_D, TILE).permute(1, 0, 2)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full.reshape(C.E_D, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.bstep,
        )
        self._last_sched_key = key

    def upload_act_rope(self, act_rope_8x32_32: torch.Tensor, prefix_len: int) -> None:
        import ttnn

        if self._last_rope_key == int(prefix_len):
            return
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(act_rope_8x32_32.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.act_rope,
        )
        self._last_rope_key = int(prefix_len)

    def upload_noise(self, noise_32_26: torch.Tensor) -> None:
        import ttnn

        buf = torch.zeros(TILE, TILE, dtype=torch.float32)
        src = noise_32_26.detach().float().reshape(C.E_CHUNK_SIZE, C.E_ACTION_DIM)
        buf[: C.E_CHUNK_SIZE, : C.E_ACTION_DIM] = src
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(buf.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.noise,
        )


class WallOSS05ExpertProgram:
    """Persistent Stage 3 (``W05_EXPERT``) program for one compiled prompt bucket (704 or 768)."""

    def __init__(
        self,
        device,
        shared: WallOSS05ExpertWeightsOnDevice,
        preset: C.WallOSS05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.nkt = self.pt + 1  # PT prefix tiles + 1 action suffix tile
        self.max_cht = (self.nkt + 3) // 4  # 6 for PT=22, 7 for PT=24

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
        if role & R_COMPUTE:
            is_lo = (role & R_LO) != 0
            att_c = x if is_lo else (x - 4)
            att_g = 0 if is_lo else 1
            qh = y if is_lo else (8 + y)
            kt0, chn, npre = self._chunk_geom(att_c)
            qlx, qly = self._noc[(0 if is_lo else 4, y)]
            qrow = self._rect((0 if is_lo else 4, y), (3 if is_lo else 7, y))
            kvredx, kvredy = self._noc[(3 if is_lo else 7, y)]
            kvgx, kvgy = self._noc[(3 if is_lo else 7, y & 4)]
            # R_KROPE (3, 0)/(3, 4) and R_VGATH (7, 0)/(7, 4): target rect for kv_g = y >> 2!
            kv_g_own = y >> 2
            tgt_x = 3 if kv_g_own == 0 else 7
            ksv_rect = self._rect((tgt_x, 0), (tgt_x, 7))
            ksv_self = 1 if (x == tgt_x) else 0
            ksmx, ksmy = self._noc[(3, att_g * 4)]
            vsmx, vsmy = self._noc[(7, att_g * 4)]
            kvlx, kvly = self._noc[(x, 0)]
            kvcol = self._rect((x, 1), (x, 7))
            op1x, op1y = self._noc[(x + 4, y)] if is_lo else (0, 0)
            owner_n = (y * 4 + att_c) if (role & R_OWNER) else 0
            phubx, phuby = self._noc[(8, y >> 1)] if (role & R_OWNER) else (0, 0)
            phub_slot = ((y & 1) * 4 + att_c) if (role & R_OWNER) else 0
            rlx, rly = self._noc[(0, y)]
            mrow = self._rect((1, y), (7, y))
            ox = [self._noc[(4 + i, x)][0] for i in range(4)]
            oy = [self._noc[(4 + i, x)][1] for i in range(4)]
            bank, off8, n8_p = self.shared.core_plan[(x, y)]
            kvbv_row = ((0 if is_lo else 8) + y) if (role & R_LASTCH) else 0
        elif role & R_PHUB:
            qh = att_g = att_c = kt0 = chn = npre = 0
            qlx = qly = kvredx = kvredy = kvgx = kvgy = ksv_self = 0
            qrow = ksv_rect = kvcol = mrow = [0, 0, 0, 0]
            ksmx = ksmy = vsmx = vsmy = kvlx = kvly = op1x = op1y = 0
            owner_n = phubx = phuby = rlx = rly = bank = off8 = n8_p = kvbv_row = 0
            phub_slot = y
            ox = oy = [0, 0, 0, 0]
        else:
            qh = att_g = att_c = kt0 = chn = npre = 0
            qlx = qly = kvredx = kvredy = kvgx = kvgy = ksv_self = 0
            qrow = ksv_rect = kvcol = mrow = [0, 0, 0, 0]
            ksmx = ksmy = vsmx = vsmy = kvlx = kvly = op1x = op1y = 0
            owner_n = phubx = phuby = phub_slot = rlx = rly = bank = off8 = n8_p = kvbv_row = 0
            ox = oy = [0, 0, 0, 0]

        dm_args = [
            role, x, y, qh, att_g, att_c, kt0, chn, npre,
            qlx, qly, *qrow,
            kvredx, kvredy, kvgx, kvgy, *ksv_rect, ksv_self,
            ksmx, ksmy, vsmx, vsmy,
            kvlx, kvly, *kvcol,
            op1x, op1y, owner_n, phubx, phuby, phub_slot,
            rlx, rly, *mrow, *ox, *oy,
            bank, off8, n8_p, kvbv_row,
        ]
        tr_args = [role, att_c, chn, npre]
        return dm_args, tr_args

    def _common_args(self, k_all, v_all, pmask) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        h0 = self._noc[(self.ncol - 1, 9)]
        h1 = self._noc[(self.ncol - 2, 9)]
        h2 = self._noc[(self.ncol - 3, 9)]
        return [
            h0[0], h0[1], h1[0], h1[1], h2[0], h2[1],
            *self._rect((0, 0), (7, 7)),
            *self._rect((0, 0), (3, 7)),
            *self._rect((4, 0), (7, 7)),
            *self._rect((0, 0), (self.ncol - 1, 9)),
            addr(sh.ctrl),
            addr(sh.noise),
            addr(sh.out),
            addr(k_all),
            addr(v_all),
            addr(pmask),
            addr(sh.act_rope),
            addr(sh.gam),
            addr(sh.bstep),
            addr(sh.qbv),
            addr(sh.kvbv),
            addr(sh.win),
            addr(sh.wout),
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
        mcht = self.max_cht
        return [
            cbd(C.E_D, CB_IN0, bfp8, T8),
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(1, CB_RSTD, fp32, T32),
            cbd(2, CB_MOD, bf16, T16),
            cbd(8, CB_TAB, bf16, T16),
            cbd(1, CB_QKVO, bf16, T16),
            cbd(C.E_HD, CB_Q, bf16, T16),
            cbd(C.E_HD, CB_ROT, bf16, T16),
            cbd(C.E_HD, CB_KVGATH, bf16, T16),
            cbd(2 * C.E_HD, CB_KSV, bf16, T16),
            cbd(2 * mcht * C.E_HD, CB_KV, bfp8, T8),
            cbd(mcht, CB_MSK, bf16, T16),
            cbd(8, CB_SS, bf16, T16),
            cbd(1, CB_M, bf16, T16),
            cbd(C.E_HD, CB_OP, bfp8, T8),
            cbd(1, CB_PL, fp32, T32),
            cbd(3 * C.E_HD, CB_PART, bfp8, T8),
            cbd(3, CB_PM, bf16, T16),
            cbd(3, CB_PL_IN, fp32, T32),
            cbd(4, CB_D, bf16, T16),
            cbd(C.E_HD, CB_CTXO, bfp8, T8),
            cbd(1, CB_XRES, fp32, T32),
            cbd(1, CB_XS, bfp8, T8),
            cbd(1, CB_H, bfp8, T8),
            cbd(8, CB_HG, bfp8, T8),
            cbd(4, CB_DP, fp32, T32),
            cbd(8, CB_RED, fp32, T32),
            cbd(1, CB_STO, fp32, T32),
            cbd(C.E_D, CB_BIAS, bf16, T16),
            cbd(4, CB_CONST, bf16, T16),
            cbd(1, CB_CTRL, bf16, CTRL_BYTES),
            cbd(1, CB_SYNC, bf16, SYNC_TOTAL_BYTES),
        ]

    def program(self, k_all, v_all, pmask):
        import ttnn

        sh = self.shared
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            sh.max_pt,
            self.max_cht,
            f32_bits(C.E_NORM_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            *ttnn.TensorAccessorArgs(k_all).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(sh.gam).get_compile_time_args(),
        ]
        common = self._common_args(k_all, v_all, pmask)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                dm_a, tr_a = self._core_args(x, y)
                rt[x][y] = dm_a
                rt_t[x][y] = tr_a

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_RSTD, CB_PL, CB_PL_IN, CB_XRES):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("W05_NCOL", str(self.ncol)),
            ("W05_MM_FID", str(self.preset.mm_fidelity)),
            ("W05_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=WE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=WE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=WE_KERNELS["trisc"],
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

    def io_tensors(self, k_all, v_all, pmask) -> List[Any]:
        sh = self.shared
        return [
            sh.w8_arena,
            k_all,
            v_all,
            pmask,
            sh.act_rope,
            sh.gam,
            sh.bstep,
            sh.qbv,
            sh.kvbv,
            sh.win,
            sh.wout,
            sh.noise,
            sh.out,
            sh.ctrl,
            sh.consts,
        ]

    def run(self, k_all, v_all, pmask) -> Any:
        import ttnn

        ttnn.generic_op(self.io_tensors(k_all, v_all, pmask), self.program(k_all, v_all, pmask))
        return self.shared.out
