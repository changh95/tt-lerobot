"""Stage 3 (``RDT2_EXPERT``) host driver: Zero-Barrier 14L RDT DiT + Permanent L1 14L bfp8 Cross-KV + 64B ctrl_buf."""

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
from .weights import RDT2FoldedWeights, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
RE_KERNELS = {r: str(KDIR / f"re_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match re_defs.hpp (31 CBs: 0..30)
CB_W8, CB_IN0, CB_H, CB_Q, CB_SA_KV, CB_KV_L1, CB_MSK, CB_MOD = 0, 1, 2, 3, 4, 5, 6, 7
CB_RSTD, CB_RED, CB_PART, CB_PM, CB_PL_IN, CB_XT, CB_BOOTW, CB_CPOS = 8, 9, 10, 11, 12, 13, 14, 15
CB_O16, CB_O32, CB_XRES, CB_HEAD, CB_SS, CB_M, CB_PL, CB_OP, CB_D, CB_SCR, CB_FC1H = 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26
CB_CONST, CB_CTRL, CB_MODL1, CB_SYNC = 27, 28, 29, 30

T8, T16, T32 = 1088, 2048, 4096
PAGE_TILES = 8
W8_TILES = 20 * PAGE_TILES        # 160 bfp8 tiles (174,080 B)
KV_L1_TILES = C.E_DEPTH * 32      # 448 bfp8 tiles (476 KiB)
EVEC_SLOTS = 64
MODL1_BYTES = C.MAX_NUM_STEPS * C.E_MOD_VECS_PER_STEP * 64 + EVEC_SLOTS * 64  # 135,168 B
SYNC_BYTES = 2048
CTRL_BYTES = 64

# Role bits matching re_defs.hpp
R_COMP64 = 1 << 0
R_FFN88 = 1 << 1
R_Q = 1 << 2
R_OWNER = 1 << 3
R_K = 1 << 4
R_V = 1 << 5
R_QLEAD = 1 << 6
R_KLEAD = 1 << 7
R_COLLEAD = 1 << 8
R_PHUB = 1 << 9
R_H0 = 1 << 10
R_H1 = 1 << 11
R_H2 = 1 << 12

EV_SA_NQ = 0
EV_CA_NQ = 14
EV_BFC1 = 28
EV_BA0 = 30

W_PAGES_COMP64 = 320
W_PAGES_EXTRA = 168


def make_expert_constants_tensor(device, action_dim: int = C.E_ACTION_DIM) -> Any:
    """7 bf16 constant tiles: [ONES, IDENT, ZERO, E0, SMASK, EMASK, RMASK24]."""
    import ttnn

    e0 = torch.zeros(TILE, TILE, dtype=torch.float32)
    e0[:, 0] = 1.0
    smask = torch.full((TILE, TILE), -1e4, dtype=torch.float32)
    smask[:, : C.E_TOKENS] = 0.0  # 28 valid tokens (24 actions + 4 registers)
    emask = torch.zeros(TILE, TILE, dtype=torch.float32)
    emask[: C.E_HORIZON, : int(action_dim)] = 1.0  # 24 x action_dim valid Euler update mask
    rmask24 = torch.zeros(TILE, TILE, dtype=torch.float32)
    rmask24[: C.E_HORIZON, :] = 1.0  # rows 0..23 = 1.0, rows 24..31 = 0.0
    t = torch.cat(
        [
            torch.ones(TILE, TILE),
            torch.eye(TILE),
            torch.zeros(TILE, TILE),
            e0,
            smask,
            emask,
            rmask24,
        ],
        dim=1,
    ).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 7 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def cross_chunks(pt: int) -> List[Tuple[int, int]]:
    """Split ``pt`` key tiles into 4 cross-attention chunks ``(kt0, nkt)``, larger chunks first."""
    base, rem = divmod(pt, 4)
    out: List[Tuple[int, int]] = []
    t = 0
    for j in range(4):
        n = base + (1 if j < rem else 0)
        out.append((t, n))
        t += n
    assert max(n for _, n in out) <= 4 and min(n for _, n in out) >= 1, out
    return out


class RDT2ExpertWeightsOnDevice:
    """Shared Stage 3 8-bank continuous bfp8 weight arena, fixed-address ctrl/mod/noise/out buffers."""

    def __init__(
        self,
        device,
        weights: RDT2FoldedWeights,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.action_dim = int(weights.action_dim)
        self.state_dim = int(weights.state_dim)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # 1. Pack 100% 8-bank balanced continuous weight arena C_W8 (bank = y in 0..7 -> exact 3,064 pages/bank!)
        wt_a1 = w_tiles(weights.act_w1)   # [32, 32, 32, 32]
        wt_a2 = w_tiles(weights.act_w2)   # [32, 32, 32, 32]
        wt_fc1 = w_tiles(weights.fc1_w)   # [32, 128, 32, 32]

        blk_tiles = []
        for blk in weights.expert_blocks:
            blk_tiles.append(
                (
                    w_tiles(blk.w_qkv),  # [32, 64]
                    w_tiles(blk.w_wo),   # [32, 32]
                    w_tiles(blk.w_cq),   # [32, 32]
                    w_tiles(blk.w_cwo),  # [32, 32]
                    w_tiles(blk.w_w13),  # [32, 176] ([w1_gate(88) | w3_up(88)])
                    w_tiles(blk.w_w2),   # [88, 32]
                )
            )

        # Build per-core tile streams for x = 0..10, y = 0..7 -> pack directly into bank y!
        bank_streams: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        self.core_w8_off: Dict[Tuple[int, int], int] = {}
        self.core_w8_pages: Dict[Tuple[int, int], int] = {}

        for y in range(8):
            cur_tiles = 0
            for x in range(11):
                chunks: List[torch.Tensor] = []
                if x < 8:
                    owner_n = y * 4 + (x & 3)
                    is_q = x < 4
                    k0, k1 = (0, 16) if is_q else (16, 32)
                    # A2 (16 tiles) + A3 (16 tiles)
                    chunks.append(wt_a1[k0:k1, owner_n])
                    chunks.append(wt_a2[k0:k1, owner_n])
                    # 14 RDT blocks
                    for wt_qkv, wt_wo, wt_cq, wt_cwo, wt_w13, wt_w2 in blk_tiles:
                        # QKV (32 tiles)
                        if is_q:
                            qkv_col = y * 4 + x
                        elif y < 4:
                            qkv_col = 32 + y * 4 + (x - 4)
                        else:
                            qkv_col = 48 + (y - 4) * 4 + (x - 4)
                        chunks.append(wt_qkv[:, qkv_col])
                        # WO (16 tiles), CQ (16 tiles), CWO (16 tiles)
                        chunks.append(wt_wo[k0:k1, owner_n])
                        chunks.append(wt_cq[k0:k1, owner_n])
                        chunks.append(wt_cwo[k0:k1, owner_n])
                        # W13 (64 tiles = 32 K x [w1_gate, w3_up])
                        h_col = x * 8 + y
                        w13_c = torch.empty(64, TILE, TILE, dtype=torch.bfloat16)
                        w13_c[0::2] = wt_w13[:, h_col]
                        w13_c[1::2] = wt_w13[:, C.E_I + h_col]
                        chunks.append(w13_c)
                        # W2 (32 tiles = 8 K x 4 cols)
                        wk0 = x * 8
                        wn0 = y * 4
                        chunks.append(wt_w2[wk0 : wk0 + 8, wn0 : wn0 + 4].reshape(32, TILE, TILE))
                    # FC1 (64 tiles = 32 K x [2*cid, 2*cid+1])
                    cid = y * 8 + x
                    fc1_c = torch.empty(64, TILE, TILE, dtype=torch.bfloat16)
                    fc1_c[0::2] = wt_fc1[:, 2 * cid]
                    fc1_c[1::2] = wt_fc1[:, 2 * cid + 1]
                    chunks.append(fc1_c)
                    expected_pages = W_PAGES_COMP64
                else:
                    # R_FFN_EXTRA (x = 8..10): 14 blocks x [W13(64) + W2(32)] = 1,344 tiles = 168 pages
                    h_col = x * 8 + y
                    wk0 = x * 8
                    wn0 = y * 4
                    for _, _, _, _, wt_w13, wt_w2 in blk_tiles:
                        w13_c = torch.empty(64, TILE, TILE, dtype=torch.bfloat16)
                        w13_c[0::2] = wt_w13[:, h_col]
                        w13_c[1::2] = wt_w13[:, C.E_I + h_col]
                        chunks.append(w13_c)
                        chunks.append(wt_w2[wk0 : wk0 + 8, wn0 : wn0 + 4].reshape(32, TILE, TILE))
                    expected_pages = W_PAGES_EXTRA

                cat = torch.cat(chunks, dim=0)
                assert cat.shape[0] == expected_pages * PAGE_TILES, (x, y, cat.shape[0], expected_pages * PAGE_TILES)
                self.core_w8_off[(x, y)] = cur_tiles * T8
                self.core_w8_pages[(x, y)] = expected_pages
                bank_streams[y].append(cat)
                cur_tiles += cat.shape[0]

        arena_w8 = torch.stack([torch.cat(bank_streams[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.w8 = registry.register("re/w8", upload_bank_striped_arena(device, arena_w8, dtype=ttnn.bfloat8_b))

        # 2. Compact EVEC [64 * 64, 32] bf16 RM (64B pages: QK-norms + act_adaptor & fc1 biases!)
        evec = torch.zeros(64, EVEC_SLOTS, TILE, dtype=torch.bfloat16)
        b_fc1_t = weights.fc1_b.reshape(C.E_F1, TILE)
        b_a0_t = weights.act_b0.reshape(C.E_D, TILE)
        b_a1_t = weights.act_b1.reshape(C.E_D, TILE)
        b_a2_t = weights.act_b2.reshape(C.E_D, TILE)
        for y in range(8):
            for x in range(8):
                cid = y * 8 + x
                evec[cid, EV_BFC1] = b_fc1_t[2 * cid]
                evec[cid, EV_BFC1 + 1] = b_fc1_t[2 * cid + 1]
                if x < 4:
                    d = x
                    for l, blk in enumerate(weights.expert_blocks):
                        evec[cid, EV_SA_NQ + l] = blk.norm_q_scaled.reshape(C.E_HD, TILE)[d]
                        evec[cid, EV_CA_NQ + l] = blk.cnorm_q_scaled.reshape(C.E_HD, TILE)[d]
                else:
                    owner_n = y * 4 + (x - 4)
                    evec[cid, EV_BA0 + 0] = b_a0_t[owner_n]
                    evec[cid, EV_BA0 + 1] = b_a1_t[owner_n]
                    evec[cid, EV_BA0 + 2] = b_a2_t[owner_n]
                    if y < 4:
                        d = x - 4
                        for l, blk in enumerate(weights.expert_blocks):
                            evec[cid, EV_SA_NQ + l] = blk.norm_k.reshape(C.E_HD, TILE)[d]
        self.evec = registry.register(
            "re/evec",
            ttnn.from_torch(
                evec.reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 3. Resident boot weights C_BOOTW [64 * 3 * 32, 32] bf16 TILE: {fc2_w0, fc2_w1, act_w0}
        wt_fc2 = w_tiles(weights.fc2_w)[:, 0]  # [128, 32, 32]
        wt_a0 = w_tiles(weights.act_w0)[0]     # [32, 32, 32]
        bw_list = []
        for y in range(8):
            for x in range(8):
                cid = y * 8 + x
                t0 = wt_fc2[2 * cid]
                t1 = wt_fc2[2 * cid + 1]
                t2 = wt_a0[y * 4 + (x - 4)] if x >= 4 else torch.zeros(TILE, TILE, dtype=torch.bfloat16)
                bw_list.extend([t0, t1, t2])
        self.bootw = registry.register(
            "re/bootw",
            ttnn.from_torch(
                torch.stack(bw_list, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 4. Resident fp32 C_CPOS [33 * 32, 32] fp32 TILE: 0..31 = C_pos_reg[n], 32 = b_fc2 (row-broadcast!)
        cpos_tiles = weights.c_pos_reg.reshape(TILE, C.E_D, TILE).permute(1, 0, 2).contiguous()  # [32, 32, 32]
        bfc2_tile = weights.fc2_b.reshape(1, TILE).expand(TILE, TILE).unsqueeze(0).contiguous()   # [1, 32, 32]
        self.cpos = registry.register(
            "re/cpos",
            ttnn.from_torch(
                torch.cat([cpos_tiles, bfc2_tile], dim=0).reshape(-1, TILE).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.consts = registry.register(
            "re/consts", make_expert_constants_tensor(device, action_dim=self.action_dim)
        )

        # 5. Fixed-address runtime buffers (updated via copy_host_to_device_tensor BEFORE trace replay -> ZERO recapture!)
        self.mod_tab = registry.register(
            "re/mod_tab",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.E_MOD_VECS_PER_STEP * C.E_D, TILE]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                device,
                dram,
            ),
        )
        self.ctrl = registry.register(
            "re/ctrl",
            ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.noise = registry.register(
            "re/noise",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self.out = registry.register(
            "re/out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self._last_mod_key: Optional[Tuple[bytes, int]] = None
        self._last_ctrl_steps: Optional[int] = None

    def update_runtime(self, state: np.ndarray | torch.Tensor, num_steps: int) -> None:
        """Update fixed-address 64B ``ctrl`` & ``mod_tab`` in-place (cached -> 0.0 ms when unchanged, ZERO trace recapture!)."""
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside 1..{C.MAX_NUM_STEPS}")
        if self._last_ctrl_steps != n:
            ctrl_arr = np.zeros((1, 16), dtype=np.uint32)
            ctrl_arr[0, 0] = np.uint32(n)
            ctrl_arr[0, 1] = np.uint32(f32_bits(1.0 / float(n)))
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.from_numpy(ctrl_arr.view(np.int32).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self.ctrl,
            )
            self._last_ctrl_steps = n

        st_arr = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        key = (st_arr.tobytes(), n)
        if self._last_mod_key != key:
            mod_f32 = self.weights.precompute_mod_table(st_arr, n)  # [n, 128, 1024]
            full = torch.zeros(C.MAX_NUM_STEPS, C.E_MOD_VECS_PER_STEP, C.E_D, TILE, dtype=torch.bfloat16)
            full[:n] = mod_f32.reshape(n, C.E_MOD_VECS_PER_STEP, C.E_D, TILE).to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
                self.mod_tab,
            )
            self._last_mod_key = key

    def upload_noise(self, noise_24_d: torch.Tensor) -> None:
        import ttnn

        buf = torch.zeros(TILE, TILE, dtype=torch.float32)
        src = noise_24_d.detach().float().reshape(C.E_HORIZON, self.action_dim)
        buf[: C.E_HORIZON, : self.action_dim] = src
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(buf.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.noise,
        )


class RDT2ExpertProgram:
    """Persistent Stage 3 (``RDT2_EXPERT``) program for one compiled prompt bucket (416, 448, or 512)."""

    def __init__(
        self,
        device,
        shared: RDT2ExpertWeightsOnDevice,
        preset: C.RDT2CompiledPreset,
        max_pt: int,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.max_pt = int(max_pt)
        self.chunks = cross_chunks(self.pt)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _role(self, x: int, y: int) -> int:
        r = 0
        if y < 8 and x < 11:
            r |= R_FFN88
            if y == 0:
                r |= R_COLLEAD
            if x < 8:
                r |= R_COMP64
                if x < 4:
                    r |= R_Q
                    if x == 0:
                        r |= R_QLEAD
                else:
                    r |= R_OWNER
                    if y < 4:
                        r |= R_K
                        if x == 4:
                            r |= R_KLEAD
                    else:
                        r |= R_V
        elif y == 8 and x < 4:
            r |= R_PHUB
        elif y == 9:
            if x == self.ncol - 1:
                r |= R_H0
            elif x == self.ncol - 2:
                r |= R_H1
            elif x == self.ncol - 3:
                r |= R_H2
        return r

    def _core_args(self, x: int, y: int) -> List[int]:
        role = self._role(x, y)
        bank = y if (y < 8 and x < 11) else 0
        w8_off = self.shared.core_w8_off.get((x, y), 0)
        w8_pages = self.shared.core_w8_pages.get((x, y), 0)
        owner_n = (y * 4 + (x - 4)) if (role & R_OWNER) else 0
        kt0, nkt = self.chunks[x] if (role & R_Q) else (0, 0)

        # 1-to-1 partner: R_Q (x, y) <-> R_OWNER (x+4, y)
        if role & R_Q:
            px, py = self._noc[(x + 4, y)]
        elif role & R_OWNER:
            px, py = self._noc[(x - 4, y)]
        else:
            px, py = 0, 0

        # QK-norm row leader & 3-dest non-leader rect
        if role & R_Q:
            qklx, qkly = self._noc[(0, y)]
            qkr = self._rect((1, y), (3, y))
        elif role & R_K:
            qklx, qkly = self._noc[(4, y)]
            qkr = self._rect((5, y), (7, y))
        else:
            qklx, qkly = 0, 0
            qkr = [0, 0, 0, 0]

        # R_K / R_V target SA leaders (0, 2g) & (0, 2g+1)
        if role & (R_K | R_V):
            g = y if (role & R_K) else (y - 4)
            sa0x, sa0y = self._noc[(0, 2 * g)]
            sa1x, sa1y = self._noc[(0, 2 * g + 1)]
        else:
            sa0x, sa0y, sa1x, sa1y = 0, 0, 0, 0

        # PHUB mapping: 8 Owners (2 rows x 4) -> 1 PHUB at (y // 2, 8)
        if role & R_OWNER:
            phub_id = y // 2
            phubx, phuby = self._noc[(phub_id, 8)]
            phub_slot = (y & 1) * 4 + (x - 4)
        elif role & R_PHUB:
            phubx, phuby = 0, 0
            phub_slot = x  # slot 0..3 inside H0
        else:
            phubx, phuby, phub_slot = 0, 0, 0

        # Vertical W13->W2 column leader (x, 0) & 7-dest non-leader rect (x, 1)..(x, 7)
        if role & R_FFN88:
            collx, colly = self._noc[(x, 0)]
            colr = self._rect((x, 1), (x, 7))
            ox = [self._noc[(4 + k, y)][0] for k in range(4)]
            oy = [self._noc[(4 + k, y)][1] for k in range(4)]
            rowlx, rowly = self._noc[(0, y)]
        else:
            collx, colly = 0, 0
            colr = [0, 0, 0, 0]
            ox, oy = [0, 0, 0, 0], [0, 0, 0, 0]
            rowlx, rowly = 0, 0

        return [
            role, x, y, bank, w8_off, w8_pages, owner_n, kt0, nkt,
            px, py, qklx, qkly, *qkr,
            sa0x, sa0y, sa1x, sa1y,
            phubx, phuby, phub_slot,
            collx, colly, *colr,
            *ox, *oy,
            rowlx, rowly,
        ]

    def _common_args(self, k_all, v_all, mask) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        h0 = self._noc[(self.ncol - 1, 9)]
        h1 = self._noc[(self.ncol - 2, 9)]
        h2 = self._noc[(self.ncol - 3, 9)]
        return [
            addr(sh.w8),
            addr(k_all),
            addr(v_all),
            addr(mask),
            addr(sh.mod_tab),
            addr(sh.evec),
            addr(sh.bootw),
            addr(sh.cpos),
            addr(sh.noise),
            addr(sh.out),
            addr(sh.ctrl),
            addr(sh.consts),
            h0[0], h0[1], h1[0], h1[1], h2[0], h2[1],
            *self._rect((0, 0), (7, 7)),
            *self._rect((0, 0), (10, 7)),
            *self._rect((0, 0), (3, 7)),
            *self._rect((4, 0), (7, 7)),
            *self._rect((0, 0), (self.ncol - 1, 9)),
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        return [
            cbd(W8_TILES * T8, CB_W8, bfp8, T8),
            cbd(32 * T16, CB_IN0, bf16, T16),
            cbd(8 * T16, CB_H, bf16, T16),
            cbd(4 * T16, CB_Q, bf16, T16),
            cbd(8 * T16, CB_SA_KV, bf16, T16),
            cbd(KV_L1_TILES * T8, CB_KV_L1, bfp8, T8),
            cbd(4 * T16, CB_MSK, bf16, T16),
            cbd(4 * T16, CB_MOD, bf16, T16),
            cbd(1 * T32, CB_RSTD, fp32, T32),
            cbd(11 * T32, CB_RED, fp32, T32),
            cbd(12 * T16, CB_PART, bf16, T16),
            cbd(3 * T16, CB_PM, bf16, T16),
            cbd(3 * T32, CB_PL_IN, fp32, T32),
            cbd(1 * T16, CB_XT, bf16, T16),
            cbd(3 * T16, CB_BOOTW, bf16, T16),
            cbd(1 * T32, CB_CPOS, fp32, T32),
            cbd(4 * T16, CB_O16, bf16, T16),
            cbd(4 * T32, CB_O32, fp32, T32),
            cbd(1 * T32, CB_XRES, fp32, T32),
            cbd(1 * T16, CB_HEAD, bf16, T16),
            cbd(4 * T16, CB_SS, bf16, T16),
            cbd(1 * T16, CB_M, bf16, T16),
            cbd(1 * T32, CB_PL, fp32, T32),
            cbd(4 * T16, CB_OP, bf16, T16),
            cbd(4 * T16, CB_D, bf16, T16),
            cbd(1 * T32, CB_SCR, fp32, T32),
            cbd(2 * T16, CB_FC1H, bf16, T16),
            cbd(7 * T16, CB_CONST, bf16, T16),
            cbd(CTRL_BYTES, CB_CTRL, bf16, CTRL_BYTES),
            cbd(MODL1_BYTES, CB_MODL1, bf16, MODL1_BYTES),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
        ]

    def program(self, k_all, v_all, mask):
        import ttnn

        sh = self.shared
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.max_pt,
            f32_bits(C.E_NORM_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            f32_bits(1.0 / float(C.E_HD_RAW)),
            *ttnn.TensorAccessorArgs(k_all).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(sh.mod_tab).get_compile_time_args(),
        ]
        common = self._common_args(k_all, v_all, mask)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                role = self._role(x, y)
                nkt = self.chunks[x][1] if (role & R_Q) else 0
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [role, nkt]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_RSTD, CB_PL_IN, CB_CPOS, CB_XRES, CB_PL):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("RDT2_NCOL", str(self.ncol)),
            ("RDT2_MM_FID", str(self.preset.mm_fidelity)),
            ("RDT2_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=RE_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=RE_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=RE_KERNELS["trisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt_t,
                common_runtime_args=[],
                config=cc,
            ),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=cores, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(self, k_all, v_all, mask) -> List[Any]:
        sh = self.shared
        return [
            sh.w8,
            k_all,
            v_all,
            mask,
            sh.mod_tab,
            sh.evec,
            sh.bootw,
            sh.cpos,
            sh.noise,
            sh.out,
            sh.ctrl,
            sh.consts,
        ]

    def run(self, k_all, v_all, mask) -> Any:
        import ttnn

        ttnn.generic_op(self.io_tensors(k_all, v_all, mask), self.program(k_all, v_all, mask))
        return self.shared.out
