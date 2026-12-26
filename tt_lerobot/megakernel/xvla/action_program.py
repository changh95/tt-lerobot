"""Stage 3 (``XVLA_ACTION_LOOP``) host driver: 24-Block SoftPromptedTransformer x N Euler Steps.

Zero global barriers, 0.00% DRAM bank imbalance across all 8 Blackhole banks, L1-resident context
and fp32 residual, and fixed 256B DRAM ctrl_buf for zero-recapture runtime ``num_steps`` (1..16)
and ``domain_id`` (0..29) switching!
"""

from __future__ import annotations

import os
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
from .weights import XVLAFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
XA_KERNELS = {r: str(KDIR / f"xa_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match xa_defs.hpp
CB_W8, CB_W16, CB_IN0, CB_CTX8, CB_ACT16 = 0, 1, 2, 3, 4
CB_XRES, CB_XCTX, CB_MR, CB_BOOT, CB_MSK = 5, 6, 7, 8, 9
CB_XT, CB_NOISE, CB_CONST, CB_SYNC, CB_CTRL, CB_ARENA = 10, 11, 12, 13, 14, 15
CB_SUM, CB_STO, CB_XS, CB_Q, CB_KV, CB_SS = 16, 17, 18, 19, 20, 21
CB_M, CB_OP, CB_PL, CB_D, CB_CTXO, CB_H = 22, 23, 24, 25, 26, 27
CB_HG, CB_DP, CB_RED, CB_Q1O = 28, 29, 30, 31

PAGE_TILES = 8
W8_PAGES = 12
W16_PAGES = 3
ARENA_BYTES = 5 * 69_632  # 348,160 B (< 1.38 MB top L1!)
SYNC_BYTES = 2048
CTRL_BYTES = 256
T8, T16, T32 = 1088, 2048, 4096

# Role bits (must match xa_defs.hpp)
R_MLP = 1 << 0
R_ROWLEAD = 1 << 1
R_OWN = 1 << 2
R_Q0 = 1 << 3
R_K = 1 << 4
R_V = 1 << 5
R_Q1 = 1 << 6
R_PHUB = 1 << 7
R_HSTAT = 1 << 8
R_H1 = 1 << 9
R_H0 = 1 << 10


def make_transformer_constants(device):
    """9 constant bf16 tiles shared by Stage 2 (BART) and Stage 3 (SoftPromptedTransformer)."""
    import ttnn

    tiles = [torch.zeros(TILE, TILE, dtype=torch.float32) for _ in range(9)]
    tiles[0].fill_(1.0)  # C_ONES
    tiles[1] = torch.eye(TILE, dtype=torch.float32)  # C_IDENT
    # tiles[2] = C_ZERO
    tiles[3][:, 0] = 1.0  # C_E0
    tiles[4][:, 0:8] = 1.0  # C_L0
    tiles[5][:, 8:16] = 1.0  # C_L1
    tiles[6][0, :] = 1.0 / float(C.SPT_D)  # C_B0 (1/1024)
    tiles[7][8, :] = 1.0 / float(C.SPT_D)  # C_B1 (1/1024)
    tiles[8][: C.CHUNK_SIZE, :] = 1.0  # C_M30 (rows 0..29 = 1, 30..31 = 0)
    t = torch.stack(tiles, dim=0).reshape(9 * TILE, TILE).to(torch.bfloat16).contiguous()
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _core_role(x: int, y: int, ncol: int) -> int:
    role = 0
    if x < 8 and y < 8:
        role |= R_MLP
        if x == 0:
            role |= R_ROWLEAD
        if y < 4:
            role |= R_OWN
        if y < 2:
            role |= R_Q0
        elif y < 4:
            role |= R_K
        elif y < 6:
            role |= R_V
        else:
            role |= R_Q1
    elif x == 8 and y < 4:
        role |= R_PHUB
    elif x == 8 and y == 9:
        role |= R_HSTAT
    elif x == ncol - 2 and y == 9:
        role |= R_H1
    elif x == ncol - 1 and y == 9:
        role |= R_H0
    return role


def _pad_pages(tiles_t: torch.Tensor) -> torch.Tensor:
    rem = tiles_t.shape[0] % PAGE_TILES
    if rem == 0:
        return tiles_t
    return torch.cat([tiles_t, torch.zeros(PAGE_TILES - rem, TILE, TILE, dtype=tiles_t.dtype)], dim=0)


class XVLAActionWeightsOnDevice:
    """Shared 8-bank perfectly-balanced bfp8/bf16 weight streams & runtime ctrl/domain buffers for Stage 3."""

    def __init__(
        self,
        device,
        weights: XVLAFoldedWeights,
        registry: PersistentBufferRegistry,
        *,
        consts: Optional[Any] = None,
        ncol: int = 11,
        domain_id: Optional[int] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.ncol = int(ncol)
        self.domain_id = int(weights.default_domain_id if domain_id is None else domain_id)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Pre-tile all 24 SoftPromptedTransformer blocks once
        wt_layers = []
        for lay in weights.spt_layers:
            wt_layers.append((
                w_tiles(lay.w_qkv),
                row_bcast_tiles(lay.b_qkv),
                w_tiles(lay.w_o),
                row_bcast_tiles(lay.b_o),
                w_tiles(lay.w_fc1),
                row_bcast_tiles(lay.b_fc1),
                w_tiles(lay.w_fc2),
                row_bcast_tiles(lay.b_fc2),
            ))

        # Pack per-core contiguous streams in EXACT TRISC consumption order!
        # Assign bank = x (0..7) -> 100.00% exact 8-bank balance (192 bfp8 pages/layer/bank)!
        bank_w8: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_w16: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_w8_p = [0] * N_DRAM_BANKS
        bank_w16_p = [0] * N_DRAM_BANKS
        self.core_plan: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}

        for y in range(10):
            for x in range(self.ncol):
                role = _core_role(x, y, self.ncol)
                if not (role & R_MLP):
                    self.core_plan[(x, y)] = (0, 0, 0, 0, 0)
                    continue

                w8_chunks: List[torch.Tensor] = []
                w16_chunks: List[torch.Tensor] = []
                kg, ng = y, x
                p = kg * 8 + ng
                own_n = y * 8 + x if (role & R_OWN) else 0

                for wt_qkv, b_qkv, wt_o, b_o, wt_fc1, b_fc1, wt_fc2, b_fc2 in wt_layers:
                    # 1. QKV (R_Q0, R_K, R_V)
                    if role & (R_Q0 | R_K | R_V):
                        if role & R_Q0:
                            h = y * 8 + x
                            qkv_col0 = 2 * h
                        elif role & R_K:
                            h = (y - 2) * 8 + x
                            qkv_col0 = C.SPT_DT + 2 * h
                        else:
                            h = (y - 4) * 8 + x
                            qkv_col0 = 2 * C.SPT_DT + 2 * h
                        item = torch.empty(2 * C.SPT_DT, TILE, TILE, dtype=torch.float32)
                        item[0::2] = wt_qkv[:, qkv_col0]
                        item[1::2] = wt_qkv[:, qkv_col0 + 1]
                        w8_chunks.append(item)  # 64 tiles = 8 pages exact!
                        w16_chunks.append(b_qkv[qkv_col0 : qkv_col0 + 2])  # 2 tiles

                    # 2. O_proj (R_OWN): pad bias to 2 tiles so R_OWN consumes 1 exact 8-tile page/layer!
                    if role & R_OWN:
                        w8_chunks.append(wt_o[:, own_n].contiguous())  # 32 tiles = 4 pages exact!
                        w16_chunks.append(b_o[own_n : own_n + 1])
                        w16_chunks.append(torch.zeros(1, TILE, TILE, dtype=torch.float32))

                    # 3. FC1 (all 64 MLP cores)
                    fc1_item = torch.empty(2 * C.SPT_DT, TILE, TILE, dtype=torch.float32)
                    fc1_item[0::2] = wt_fc1[:, 2 * p]
                    fc1_item[1::2] = wt_fc1[:, 2 * p + 1]
                    w8_chunks.append(fc1_item)  # 64 tiles = 8 pages exact!
                    w16_chunks.append(b_fc1[2 * p : 2 * p + 2])  # 2 tiles

                    # 4. FC2 (all 64 MLP cores, 2 pairs of ct=2 over 16 K-tiles)
                    k0 = kg * 16
                    for pair in range(2):
                        c0 = ng * 4 + pair * 2
                        fc2_item = torch.empty(32, TILE, TILE, dtype=torch.float32)
                        fc2_item[0::2] = wt_fc2[k0 : k0 + 16, c0]
                        fc2_item[1::2] = wt_fc2[k0 : k0 + 16, c0 + 1]
                        w8_chunks.append(fc2_item)  # 32 tiles = 4 pages exact!

                    # 5. FC2 bias (R_OWN): pad to 2 tiles -> total 8 tiles/layer (0 page straddling!)
                    if role & R_OWN:
                        w16_chunks.append(b_fc2[own_n : own_n + 1])
                        w16_chunks.append(torch.zeros(1, TILE, TILE, dtype=torch.float32))

                t8 = _pad_pages(torch.cat(w8_chunks, dim=0))
                t16 = _pad_pages(torch.cat(w16_chunks, dim=0))
                b = x  # Perfect 8-bank balance!
                off8 = bank_w8_p[b] * PAGE_TILES * T8
                off16 = bank_w16_p[b] * PAGE_TILES * T16
                n8_p = t8.shape[0] // PAGE_TILES
                n16_p = t16.shape[0] // PAGE_TILES
                bank_w8[b].append(t8)
                bank_w16[b].append(t16)
                bank_w8_p[b] += n8_p
                bank_w16_p[b] += n16_p
                self.core_plan[(x, y)] = (b, off8, n8_p, off16, n16_p)

        assert len(set(bank_w8_p)) == 1, f"Expected exact 8-bank balance, got {bank_w8_p}"
        self.total_w8_bytes_per_step = sum(bank_w8_p) * PAGE_TILES * T8
        self.total_w16_bytes_per_step = sum(bank_w16_p) * PAGE_TILES * T16

        w8_stack = torch.stack([torch.cat(bank_w8[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        w16_stack = torch.stack([torch.cat(bank_w16[b], dim=0).to(torch.bfloat16) for b in range(N_DRAM_BANKS)], dim=0)
        self.w8_arena = registry.register("xa/w8_arena", upload_bank_striped_arena(device, w8_stack, dtype=ttnn.bfloat8_b))
        self.w16_arena = registry.register("xa/w16_arena", upload_bank_striped_arena(device, w16_stack, dtype=ttnn.bfloat16))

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

        # Action row-0 pos_emb[:30] padded to [32, 1024]
        pos0 = torch.zeros(TILE, C.SPT_D, dtype=torch.float32)
        pos0[: C.CHUNK_SIZE, :] = weights.spt_pos_emb[: C.CHUNK_SIZE, :]
        self.pos0 = up_bf16("xa/pos0", pos0)

        # Fixed-address domain-conditioned weights (updatable without trace recapture!)
        self.w_act = up_bf16("xa/w_act", torch.zeros(TILE, C.SPT_D))
        self.w_prop = up_bf16("xa/w_prop", torch.zeros(TILE, C.SPT_D))
        self.w_dec = up_bf16("xa/w_dec", torch.zeros(C.SPT_D, TILE))
        self.b_dec = up_bf16("xa/b_dec", torch.zeros(TILE, TILE))
        self.step_bias = up_bf16("xa/step_bias", torch.zeros(C.MAX_NUM_STEPS * C.SPT_DT * TILE, TILE))
        self.ctrl_buf = registry.register(
            "xa/ctrl",
            ttnn.from_torch(
                torch.zeros((1, 64), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("xa/consts", make_transformer_constants(device))
        self.upload_domain_and_schedule(self.domain_id, num_steps=10)

    def upload_domain_and_schedule(self, domain_id: int, num_steps: int) -> None:
        """Update domain action encoder/decoder + Euler step schedule in-place (ZERO trace recapture!)."""
        import ttnn

        if not 0 <= int(domain_id) < C.NUM_DOMAINS:
            raise ValueError(f"domain_id={domain_id} outside 0..{C.NUM_DOMAINS - 1}")
        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        self.domain_id = int(domain_id)
        w_act, w_prop, _, _ = self.weights.domain_action_weights(self.domain_id)
        w_dec = self.weights.action_dec_w_folded[self.domain_id]  # [1024, 32]
        b_dec = row_bcast_tiles(self.weights.action_dec_b_folded[self.domain_id]).reshape(TILE, TILE)

        put = ttnn.copy_host_to_device_tensor
        put(ttnn.from_torch(w_act.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.w_act)
        put(ttnn.from_torch(w_prop.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.w_prop)
        put(ttnn.from_torch(w_dec.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.w_dec)
        put(ttnn.from_torch(b_dec.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.b_dec)

        sb = self.weights.step_biases(self.domain_id, num_steps)
        full = torch.zeros(C.MAX_NUM_STEPS, C.SPT_DT, TILE, TILE, dtype=torch.bfloat16)
        for s in range(num_steps):
            full[s] = row_bcast_tiles(sb[s]).to(torch.bfloat16)
        put(ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.step_bias)

        ctrl = torch.zeros((1, 64), dtype=torch.int32)
        ctrl[0, 0] = int(num_steps)

        def to_i32(u: int) -> int:
            return u if u < (1 << 31) else (u - (1 << 32))

        for s in range(num_steps):
            t_val = float(num_steps - s) / float(num_steps)
            ctrl[0, 1 + s] = to_i32(f32_bits(t_val))
            ctrl[0, 1 + C.MAX_NUM_STEPS + s] = to_i32(f32_bits(1.0 - t_val))
        put(ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.ctrl_buf)


class XVLAActionProgram:
    """Persistent Stage 3 ``ttnn.generic_op`` program for one compiled ``spt_mt``."""

    def __init__(self, device, shared: XVLAActionWeightsOnDevice, preset: C.XVLACompiledPreset) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.mt = preset.spt_mt
        self.r0 = self.mt // 2
        assert 2 <= self.mt <= 11, f"Supported spt_mt in 2..11, got {self.mt}"

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> Tuple[List[int], List[int]]:
        role = _core_role(x, y, self.ncol)
        myx, myy = self._noc[(x, y)]
        if role & R_Q0:
            head = y * 8 + x
        elif role & R_K:
            head = (y - 2) * 8 + x
        elif role & R_V:
            head = (y - 4) * 8 + x
        elif role & R_Q1:
            head = (y - 6) * 8 + x
        else:
            head = 0

        q0x, q0y = self._noc[(head % 8, head // 8)]
        q1x, q1y = self._noc[(head % 8, 6 + head // 8)]
        kx, ky = self._noc[(head % 8, 2 + head // 8)]
        vx, vy = self._noc[(head % 8, 4 + head // 8)]

        own_n = (y * 8 + x) if (role & R_OWN) else 0
        phx, phy = self._noc[(8, y)] if (role & R_OWN) else (0, 0)
        kg = y if (role & R_MLP) else 0
        ng = x if (role & R_MLP) else 0
        rlx, rly = self._noc[(0, y)] if (role & R_MLP) else (0, 0)
        row = self._rect((0, y), (7, y)) if (role & R_ROWLEAD) else [0, 0, 0, 0]
        ox, oy = [0, 0, 0, 0], [0, 0, 0, 0]
        if role & R_MLP:
            for i in range(4):
                on = ng * 4 + i
                ox[i], oy[i] = self._noc[(on % 8, on // 8)]

        bank, off8, n8_p, off16, n16_p = self.shared.core_plan[(x, y)]
        dm_args = [
            role, x, y, myx, myy, head, own_n, kg, ng,
            q0x, q0y, q1x, q1y, kx, ky, vx, vy, phx, phy, rlx, rly,
            *row, *ox, *oy,
            bank, off8, n8_p, off16, n16_p,
        ]
        return dm_args, [role]

    def build_descriptor(self, *, noise, proprio, x_ctx, out, msk):
        import ttnn

        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        h0 = self._noc[(self.ncol - 1, 9)]
        h1 = self._noc[(self.ncol - 2, 9)]
        hs = self._noc[(8, 9)]
        common = [
            h0[0], h0[1], h1[0], h1[1], hs[0], hs[1],
            *self._rect((0, 0), (7, 5)),
            *self._rect((0, 0), (7, 7)),
            *self._rect((0, 0), (7, 3)),
            *self._rect((0, 0), (self.ncol - 1, 9)),
            addr(sh.ctrl_buf), addr(noise), addr(proprio), addr(x_ctx), addr(out), addr(msk),
            addr(sh.w_act), addr(sh.w_prop), addr(sh.pos0), addr(sh.step_bias),
            addr(sh.w_dec), addr(sh.b_dec), addr(sh.consts), addr(sh.w8_arena), addr(sh.w16_arena),
        ]
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32

        def cbd(pages, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        in0_bytes = self.mt * C.SPT_DT * T8
        in0_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_CTX8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_ACT16, data_format=bf16, page_size=T16),
        ]
        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=ARENA_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=CB_SUM, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STO, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_XS, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_SS, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OP, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_PL, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_D, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_CTXO, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_H, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_HG, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_DP, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_RED, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q1O, data_format=bf16, page_size=T16),
        ]
        cbs = [
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(W16_PAGES * PAGE_TILES, CB_W16, bf16, T16),
            ttnn.CBDescriptor(total_size=in0_bytes, core_ranges=cores, format_descriptors=in0_fds),
            cbd(2 * self.mt, CB_XRES, fp32, T32),  # 2*MT clean double-buffer -> ZERO ring wrap!
            cbd(self.mt - 1, CB_XCTX, bf16, T16),
            cbd(2 * self.mt, CB_MR, fp32, T32),
            cbd(33, CB_BOOT, bf16, T16),
            cbd(self.mt, CB_MSK, bf16, T16),
            cbd(1, CB_XT, bf16, T16),
            cbd(1, CB_NOISE, fp32, T32),
            cbd(9, CB_CONST, bf16, T16),
            cbd(1, CB_SYNC, bf16, SYNC_BYTES),
            cbd(1, CB_CTRL, bf16, CTRL_BYTES),
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
        ]

        ct = [
            self.mt, self.r0, f32_bits(C.SPT_LN_EPS),
            *ttnn.TensorAccessorArgs(noise).get_compile_time_args(),
        ]
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                dm_a, tr_a = self._core_args(x, y)
                rt[x][y] = dm_a
                rt_t[x][y] = tr_a

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_XRES, CB_MR, CB_NOISE, CB_PL):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("XVLA_NCOL", str(self.ncol)),
            ("XVLA_MM_FID", str(self.preset.mm_fidelity)),
            ("XVLA_ATT_FID", str(self.preset.att_fidelity)),
        ]
        if os.environ.get("XA_PROF") == "1":
            defines.append(("XA_PROF", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=XA_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=XA_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=XA_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt_t, common_runtime_args=[], defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, *, noise, proprio, x_ctx, out, msk) -> None:
        import ttnn

        sh = self.shared
        io = [
            noise, proprio, x_ctx, out, msk, sh.ctrl_buf,
            sh.w_act, sh.w_prop, sh.pos0, sh.step_bias, sh.w_dec, sh.b_dec,
            sh.consts, sh.w8_arena, sh.w16_arena,
        ]
        ttnn.generic_op(io, self.build_descriptor(noise=noise, proprio=proprio, x_ctx=x_ctx, out=out, msk=msk))
