"""Stage 3 (``LBV2_EXPERT``) host driver: 36L Sparse-MoE AdaRMS Action Expert x runtime N=1..16 Euler steps."""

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
from .weights import LingBotVLAv2FoldedWeights, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LE_KERNELS = {r: str(KDIR / f"le_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match le_defs.hpp (31 CBs: 0..30)
CB_W16, CB_S16, CB_PART, CB_STAT, CB_MR, CB_KV, CB_Q_PEER, CB_RWT = 0, 1, 2, 3, 4, 5, 6, 7
CB_O16, CB_O8, CB_O32, CB_Q, CB_Q16, CB_SS, CB_M, CB_PL, CB_D, CB_PF, CB_SCR = 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
CB_BIG, CB_W8, CB_XN, CB_XRES, CB_STEMB, CB_ROPE, CB_MSK, CB_CONST, CB_VECL1, CB_CTRL, CB_META, CB_SYNC = (
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
)

T8, T16, T32 = 1088, 2048, 4096
WP_TILES = 8
W_RING_TILES = 20 * WP_TILES  # 160 bfp8 tiles
BIG_BYTES = 630_784           # 616 KiB (matches le_defs.hpp BIG_BYTES)
VECL1_BYTES = 36_864          # 36 KiB
CTRL_BYTES = 64
META_BYTES = 64
SYNC_BYTES = 2048
ADA_SLOTS = C.E_L * 4 * 3 + 3  # 435 vectors x 64B = 27,840 B

WID_HUB0, WID_IDLE = 96, 0xFF


def make_expert_constants_tensor(device) -> Any:
    """4 bf16 constant tiles: [ONES, IDENT, ZERO, E0 (col 0 = 1.0, cols 1..31 = 0.0)]."""
    import ttnn

    e0 = torch.zeros(TILE, TILE, dtype=torch.float32)
    e0[:, 0] = 1.0
    t = torch.cat([torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE), e0], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 4 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _core_wid(x: int, y: int, ncol: int) -> int:
    """Map logical (x, y) to 12-Group 8-Core 1D-Line worker ID (0..95, wid=g*8+c, bank=c; 96=HUB0; 0xFF=spare)."""
    if y == 9:
        return WID_HUB0 if x == ncol - 1 else WID_IDLE
    if x < 8 and y <= 8:
        return y * 8 + x  # Groups 0..8 horizontal (g=y, c=x)
    if 8 <= x <= 10 and y < 8:
        return (9 + (x - 8)) * 8 + y  # Groups 9..11 vertical (g=9..11, c=y)
    return WID_IDLE


def _pack_ct2_pair(wt_kt_n: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
    """Pack [K=24, 2] tiles interleaved [k0c0, k0c1, k1c0, k1c1, ...] -> [48, 32, 32]."""
    kt = wt_kt_n.shape[0]
    out = torch.empty(kt * 2, TILE, TILE, dtype=wt_kt_n.dtype)
    out[0::2] = wt_kt_n[:, c0]
    out[1::2] = wt_kt_n[:, c1]
    return out


def _pack_ct1_cols(wt_kt_n: torch.Tensor, cols: List[int]) -> torch.Tensor:
    """Pack [K, len(cols)] column-by-column -> [len(cols)*K, 32, 32]."""
    return torch.cat([wt_kt_n[:, col] for col in cols], dim=0)


class LingBotExpertWeightsOnDevice:
    """Shared device weight arenas & runtime schedule buffers for Stage 3 across ALL prompt buckets & N=1..16."""

    def __init__(
        self,
        device,
        weights: LingBotVLAv2FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        self._registry = registry
        dram = ttnn.DRAM_MEMORY_CONFIG

        def up_tile(name: str, t: torch.Tensor, dt):
            return registry.register(
                name,
                ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
            )

        def up_rm(name: str, t: torch.Tensor, dt):
            return registry.register(
                name,
                ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
            )

        # 1. Static QKV + O_proj 8-bank bfp8 arena (ALL 36 layers, bank = c = wid % 8!)
        #    Per worker wid = g*8 + c:
        #      g = 0..7: QKV cols = Q head h=4*g + (c>>1), half (c&1) -> [4*h + 2*(c&1), +1]
        #                O_proj K-slice = [16*g .. 16*g+15], N cols = [3*c, 3*c+1, 3*c+2]
        #      g = 8:    K_suf head c, d=0,1 -> QKV cols [128 + 4*c + 0, +1]
        #      g = 9:    K_suf head c, d=2,3 -> QKV cols [128 + 4*c + 2, +3]
        #      g = 10:   V_suf head c, d=0,1 -> QKV cols [160 + 4*c + 0, +1]
        #      g = 11:   V_suf head c, d=2,3 -> QKV cols [160 + 4*c + 2, +3]
        worker_attn_chunks: List[List[torch.Tensor]] = [[] for _ in range(96)]
        bqkv_table = torch.zeros(96, C.E_L * 2, TILE, dtype=torch.bfloat16)

        for l, lay in enumerate(weights.expert_layers):
            wt_qkv = w_tiles(lay.w_qkv)  # [24, 192, 32, 32] bf16
            wt_o = w_tiles(lay.w_o)      # [128, 24, 32, 32] bf16
            b_qkv = lay.b_qkv.to(torch.bfloat16).reshape(C.E_NQKV, TILE)

            for wid in range(96):
                g = wid >> 3
                c = wid & 7
                if g < 8:
                    h = 4 * g + (c >> 1)
                    d0 = (c & 1) * 2
                    col0 = h * 4 + d0
                    col1 = col0 + 1
                elif g == 8:
                    col0, col1 = 128 + 4 * c + 0, 128 + 4 * c + 1
                elif g == 9:
                    col0, col1 = 128 + 4 * c + 2, 128 + 4 * c + 3
                elif g == 10:
                    col0, col1 = 160 + 4 * c + 0, 160 + 4 * c + 1
                else:
                    col0, col1 = 160 + 4 * c + 2, 160 + 4 * c + 3

                bqkv_table[wid, l * 2 + 0] = b_qkv[col0]
                bqkv_table[wid, l * 2 + 1] = b_qkv[col1]

                qkv_t = _pack_ct2_pair(wt_qkv, col0, col1)  # [48, 32, 32]
                if g < 8:
                    o_slice = wt_o[16 * g : 16 * (g + 1)]  # [16, 24, 32, 32]
                    o_t = _pack_ct1_cols(o_slice, [3 * c, 3 * c + 1, 3 * c + 2])  # [48, 32, 32]
                    worker_attn_chunks[wid].append(torch.cat([qkv_t, o_t], dim=0))
                else:
                    worker_attn_chunks[wid].append(qkv_t)

        self.attn_off_bytes: List[int] = [0] * 96
        bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_cursor = [0] * N_DRAM_BANKS
        for wid in range(96):
            c = wid & 7
            cat = torch.cat(worker_attn_chunks[wid], dim=0)
            self.attn_off_bytes[wid] = bank_cursor[c] * T8
            bank_cursor[c] += int(cat.shape[0])
            bank_chunks[c].append(cat)
        assert len(set(bank_cursor)) == 1, f"W_attn bank imbalance: {bank_cursor}"
        wattn_arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.wattn = registry.register("le/wattn", upload_bank_striped_arena(device, wattn_arena, dtype=ttnn.bfloat8_b))
        self.bqkv = up_rm("le/bqkv", bqkv_table.reshape(96, C.E_L * 2 * TILE), ttnn.bfloat16)

        # 2. Per-layer 8-bank bfp8 Shared Expert (36 arenas) & 32-Expert Sparse MoE (36 arenas)!
        #    Bank c (0..7) stores:
        #      Shared Expert: [GU 3 pairs (f=3c..3c+2) = 144 tiles | DOWN 3 cols (3c..3c+2, K=24) = 72 tiles] = 216 tiles/bank
        #      MoE Expert e:  [GU 2 pairs (f=2c..2c+1) = 96 tiles  | DOWN 3 cols (3c..3c+2, K=16) = 48 tiles] = 144 tiles/bank
        self.wsh = []
        self.wmoe = []
        wrtr_tiles = []
        ebias_tiles = []

        for l, lay in enumerate(weights.expert_layers):
            # Shared expert
            wt_sgu = w_tiles(lay.w_sh_gu)      # [24, 48, 32, 32] ([up(24)|gate(24)])
            wt_sdn = w_tiles(lay.w_sh_down)    # [24, 24, 32, 32]
            sh_banks = []
            for c in range(N_DRAM_BANKS):
                parts = [_pack_ct2_pair(wt_sgu, 3 * c + p, 24 + 3 * c + p) for p in range(3)]
                parts.append(_pack_ct1_cols(wt_sdn, [3 * c, 3 * c + 1, 3 * c + 2]))
                sh_banks.append(torch.cat(parts, dim=0))  # [216, 32, 32]
            self.wsh.append(
                registry.register(
                    f"le/wsh_{l}", upload_bank_striped_arena(device, torch.stack(sh_banks, dim=0), dtype=ttnn.bfloat8_b)
                )
            )

            # 32 Routed Experts: vectorized fast pack [8, 32 * 144, 32, 32]!
            # lay.w_moe_gu: [32, 768, 1024] -> [32, 24, 32, 32, 32] -> permute [32, 24, 32_n, 32, 32]
            gu_t = (
                lay.w_moe_gu.reshape(C.MOE_NUM_EXPERTS, C.E_D, TILE, 2 * C.MOE_I, TILE)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )  # [32, 24, 32, 32, 32]
            dn_t = (
                lay.w_moe_down.reshape(C.MOE_NUM_EXPERTS, C.MOE_I, TILE, C.E_D, TILE)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )  # [32, 16, 24, 32, 32]
            # Vectorize across all 32 experts & 8 banks:
            #   For bank c: GU pair p in {0,1} -> [up=2c+p, gate=16+2c+p] interleaved along K=24 -> [32, 2, 24, 2, 32, 32] -> [32, 96, 32, 32]
            #   DOWN cols 3c..3c+2 -> [32, 3, 16, 32, 32] -> [32, 48, 32, 32]
            moe_banks = torch.empty(N_DRAM_BANKS, C.MOE_NUM_EXPERTS, 144, TILE, TILE, dtype=torch.bfloat16)
            for c in range(N_DRAM_BANKS):
                for p in range(2):
                    f = 2 * c + p
                    # [32, 24, 2, 32, 32] -> [32, 48, 32, 32]
                    pair = torch.stack([gu_t[:, :, f], gu_t[:, :, 16 + f]], dim=2).reshape(C.MOE_NUM_EXPERTS, 48, TILE, TILE)
                    moe_banks[c, :, p * 48 : (p + 1) * 48] = pair
                # DOWN: [32, 16, 3, 32, 32] -> transpose(1,2) -> [32, 3, 16, 32, 32] -> [32, 48, 32, 32]
                moe_banks[c, :, 96:144] = dn_t[:, :, 3 * c : 3 * c + 3].permute(0, 2, 1, 3, 4).reshape(
                    C.MOE_NUM_EXPERTS, 48, TILE, TILE
                )
            self.wmoe.append(
                registry.register(
                    f"le/wmoe_{l}",
                    upload_bank_striped_arena(
                        device, moe_banks.reshape(N_DRAM_BANKS, C.MOE_NUM_EXPERTS * 144, TILE, TILE), dtype=ttnn.bfloat8_b
                    ),
                )
            )

            # Router weights [24, 1, 32, 32] bf16 & e_bias [32] fp32
            wrtr_tiles.append(w_tiles(lay.w_router)[:, 0])  # [24, 32, 32]
            ebias_tiles.append(lay.e_bias.to(torch.float32))  # [32]

        self.wrtr = up_tile("le/wrtr", torch.cat(wrtr_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16), ttnn.bfloat16)
        self.ebias = up_rm("le/ebias", torch.stack(ebias_tiles, dim=0).to(torch.float32), ttnn.float32)

        # 3. K_IN weights & biases (Group 0) and K_OUT weights & masks (HUB0)
        #    Per lane c in 0..7 in C_KIN_W: [W_state(6) | W_actin(6) | W_mlpin_act(72) | W_mlpout(72)] = 156 tiles!
        #    (Each stored col-major j*K + k matching TRISC!)
        wt_st = w_tiles(weights.w_state_proj.to(torch.bfloat16))     # [2, 24, 32, 32]
        wt_ai = w_tiles(weights.w_act_in.to(torch.bfloat16))         # [2, 24, 32, 32]
        wt_mi = w_tiles(weights.w_mlp_in_act.to(torch.bfloat16))     # [24, 24, 32, 32]
        wt_mo = w_tiles(weights.w_mlp_out.to(torch.bfloat16))        # [24, 24, 32, 32]
        kin_all = []
        for c in range(8):
            cols = [3 * c, 3 * c + 1, 3 * c + 2]
            kin_all.append(
                torch.cat(
                    [
                        _pack_ct1_cols(wt_st, cols),
                        _pack_ct1_cols(wt_ai, cols),
                        _pack_ct1_cols(wt_mi, cols),
                        _pack_ct1_cols(wt_mo, cols),
                    ],
                    dim=0,
                )
            )
        self.kin_w = up_tile("le/kin_w", torch.cat(kin_all, dim=0).reshape(-1, TILE), ttnn.bfloat16)

        b0_tbl = torch.zeros(8, 16, TILE, dtype=torch.bfloat16)
        bs = weights.b_state_proj.to(torch.bfloat16).reshape(C.E_D, TILE)
        ba = weights.b_act_in.to(torch.bfloat16).reshape(C.E_D, TILE)
        bm = weights.b_mlp_out.to(torch.bfloat16).reshape(C.E_D, TILE)
        for c in range(8):
            b0_tbl[c, 0:3] = bs[3 * c : 3 * c + 3]
            b0_tbl[c, 3:6] = ba[3 * c : 3 * c + 3]
            b0_tbl[c, 6:9] = bm[3 * c : 3 * c + 3]
        self.b0 = up_rm("le/b0", b0_tbl.reshape(8, 16 * TILE), ttnn.bfloat16)

        # K_IN masks: [M_ROW0(1) | M_ACT_ROWS(2)] fp32
        m_row0 = C.build_row0_mask()
        m_act_r = C.build_act_rows_mask().reshape(2, TILE, TILE)
        self.kin_msk = up_tile(
            "le/kin_msk", torch.cat([m_row0[None], m_act_r], dim=0).reshape(-1, TILE), ttnn.float32
        )

        # K_OUT (HUB0): W_act_out [24, 2] col-major -> [48, 32, 32] bf16; b_act_out row-0 only -> [2, 32, 32] bf16; M_ACT_OUT [2, 2] -> [4, 32, 32] fp32
        wt_ao = w_tiles(weights.w_act_out.to(torch.bfloat16))  # [24, 2, 32, 32]
        self.wout = up_tile("le/wout", _pack_ct1_cols(wt_ao, [0, 1]).reshape(-1, TILE), ttnn.bfloat16)
        b_out_t = torch.zeros(2, TILE, TILE, dtype=torch.bfloat16)
        b_out_v = weights.b_act_out.to(torch.bfloat16).reshape(2, TILE)
        b_out_t[0, 0] = b_out_v[0]
        b_out_t[1, 0] = b_out_v[1]
        self.bout = up_tile("le/bout", b_out_t.reshape(-1, TILE), ttnn.bfloat16)
        m_ao = w_tiles(C.build_action_out_mask()).reshape(4, TILE, TILE)  # row-major [r0c0, r0c1, r1c0, r1c1]
        self.amask = up_tile("le/amask", m_ao.reshape(-1, TILE), ttnn.float32)

        self.smask = up_tile("le/smask", C.build_suffix_self_mask(), ttnn.bfloat16)
        self.consts = registry.register("le/consts", make_expert_constants_tensor(device))

        # Fixed-address runtime control buffer (64 B) & compact AdaRMS schedule [MAX_STEPS * 8, 435 * 32] ROW_MAJOR!
        self.ctrl = up_rm("le/ctrl", torch.zeros(1, 16, dtype=torch.uint32), ttnn.uint32)
        self.ada_tab = registry.register(
            "le/ada_tab",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * 8, ADA_SLOTS * TILE]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                device,
                dram,
            ),
        )

        self._widxy_by_ncol: Dict[int, Any] = {}
        self._ada_cache: Dict[int, torch.Tensor] = {}
        self._cur_num_steps = -1
        self._cur_dt = 0.0
        self.upload_runtime_schedule(C.DEFAULT_NUM_STEPS)

    def get_widxy(self, ncol: int) -> Any:
        import ttnn

        cached = self._widxy_by_ncol.get(ncol)
        if cached is not None:
            return cached
        tbl = np.zeros(256, dtype=np.uint8)
        for x in range(ncol):
            for y in range(10):
                wid = _core_wid(x, y, ncol)
                if wid < 128:
                    nc = self.device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                    tbl[wid] = int(nc.x)
                    tbl[128 + wid] = int(nc.y)
        t_u32 = torch.from_numpy(tbl.view(np.uint32).reshape(1, 64).copy())
        dev_t = self._registry.register(
            f"le/widxy_{ncol}",
            ttnn.from_torch(
                t_u32,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        )
        self._widxy_by_ncol[ncol] = dev_t
        return dev_t

    def _build_ada_tab(self, num_steps: int) -> torch.Tensor:
        cached = self._ada_cache.get(num_steps)
        if cached is not None:
            return cached
        ada_f, b_mlp_t = self.weights.precompute_step_schedule(num_steps)
        # ada_f: [N, 144, 768] -> [N, 144, 8, 3, 32] -> permute [N, 8, 144, 3, 32] -> [N, 8, 432, 32]
        # b_mlp_t: [N, 768] -> [N, 8, 3, 32]
        full = torch.zeros(C.MAX_NUM_STEPS, 8, ADA_SLOTS, TILE, dtype=torch.bfloat16)
        full[:num_steps, :, : C.E_L * 4 * 3] = (
            ada_f.to(torch.bfloat16)
            .reshape(num_steps, C.E_L * 4, 8, 3, TILE)
            .permute(0, 2, 1, 3, 4)
            .reshape(num_steps, 8, C.E_L * 4 * 3, TILE)
        )
        full[:num_steps, :, C.E_L * 4 * 3 :] = b_mlp_t.to(torch.bfloat16).reshape(num_steps, 8, 3, TILE)
        out = full.reshape(C.MAX_NUM_STEPS * 8, ADA_SLOTS * TILE).contiguous()
        self._ada_cache[num_steps] = out
        return out

    def upload_runtime_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Update fixed-address ``ctrl`` & compact ``ada_tab`` for runtime ``num_steps in 1..16`` (zero recapture!)."""
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside 1..{C.MAX_NUM_STEPS}")
        step_dt = (-1.0 / float(n)) if dt is None else float(dt)
        if n == self._cur_num_steps and step_dt == self._cur_dt:
            return

        ctrl_h = torch.zeros(1, 16, dtype=torch.uint32)
        ctrl_h[0, 0] = n
        ctrl_h[0, 1] = f32_bits(step_dt)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(ctrl_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.ctrl,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._build_ada_tab(n), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.ada_tab,
        )
        self._cur_num_steps = n
        self._cur_dt = step_dt


class LingBotExpertProgram:
    """Persistent ``LBV2_EXPERT`` stage for one compiled prompt bucket (runtime ``num_steps`` 1..16!)."""

    def __init__(
        self,
        device,
        shared: LingBotExpertWeightsOnDevice,
        preset: C.LingBotVLAv2CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.widxy = shared.get_widxy(self.ncol)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        wid = _core_wid(x, y, self.ncol)
        g = self._rect((0, 0), (self.ncol - 1, 9))
        a_off = self.shared.attn_off_bytes[wid] if wid < 96 else 0
        return [
            x,
            y,
            y * self.ncol + x,
            wid,
            g[0],
            g[1],
            g[2],
            g[3],
            a_off,
            *[self._noc[(xx, 0)][0] for xx in range(self.ncol)],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, *, state, noise, out, k_all, v_all, pmask, cos_e, sin_e) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.ctrl),
            addr(state),
            addr(noise),
            addr(out),
            addr(k_all),
            addr(v_all),
            addr(pmask),
            addr(sh.smask),
            addr(cos_e),
            addr(sin_e),
            addr(sh.consts),
            addr(self.widxy),
            addr(sh.bqkv),
            addr(sh.b0),
            addr(sh.ada_tab),
            addr(sh.kin_w),
            addr(sh.kin_msk),
            addr(sh.wout),
            addr(sh.bout),
            addr(sh.amask),
            addr(sh.wrtr),
            addr(sh.ebias),
            addr(sh.wattn),
            *[addr(t) for t in sh.wsh],
            *[addr(t) for t in sh.wmoe],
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
        cbs = []
        # Minimal 1-page placeholders for dynamic re-pointed CBs (0..18)
        for idx in (CB_W16, CB_S16, CB_Q_PEER, CB_RWT, CB_O16, CB_Q16, CB_SS, CB_M, CB_D):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_KV, CB_O8, CB_Q):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_PART, CB_STAT, CB_MR, CB_O32, CB_PL, CB_PF, CB_SCR):
            cbs.append(cbd(T32, idx, fp32, T32))
        # Static permanent CBs (19..30)
        cbs.append(cbd(BIG_BYTES, CB_BIG, bf16, BIG_BYTES))
        cbs.append(cbd(W_RING_TILES * T8, CB_W8, bfp8, T8))
        cbs.append(cbd(C.SUFFIX_RT * C.E_D * T16, CB_XN, bf16, T16))
        cbs.append(cbd(6 * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(3 * T32, CB_STEMB, fp32, T32))
        cbs.append(cbd(16 * T16, CB_ROPE, bf16, T16))
        cbs.append(cbd(2 * (self.pt + 2) * T16, CB_MSK, bf16, T16))
        cbs.append(cbd(4 * T16, CB_CONST, bf16, T16))
        cbs.append(cbd(VECL1_BYTES, CB_VECL1, bf16, VECL1_BYTES))
        cbs.append(cbd(CTRL_BYTES, CB_CTRL, bf16, CTRL_BYTES))
        cbs.append(cbd(META_BYTES, CB_META, bf16, META_BYTES))
        cbs.append(cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES))
        return cbs

    def program(self, *, state, noise, out, k_all, v_all, pmask, cos_e, sin_e):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            f32_bits(C.E_RMS_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            *ttnn.TensorAccessorArgs(noise).get_compile_time_args(),
        ]
        common = self._common_args(
            state=state, noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask, cos_e=cos_e, sin_e=sin_e
        )
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [x, y, _core_wid(x, y, self.ncol)]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_PART, CB_MR, CB_PL, CB_PF, CB_XRES, CB_STEMB):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("LBV2_NCOL", str(self.ncol)),
            ("LBV2_MM_FID", str(self.preset.mm_fidelity)),
            ("LBV2_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LE_KERNELS["trisc"],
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

    def io_tensors(self, *, state, noise, out, k_all, v_all, pmask, cos_e, sin_e) -> List:
        sh = self.shared
        return [
            state,
            noise,
            out,
            k_all,
            v_all,
            pmask,
            cos_e,
            sin_e,
            sh.ctrl,
            sh.smask,
            sh.consts,
            self.widxy,
            sh.bqkv,
            sh.b0,
            sh.ada_tab,
            sh.kin_w,
            sh.kin_msk,
            sh.wout,
            sh.bout,
            sh.amask,
            sh.wrtr,
            sh.ebias,
            sh.wattn,
            *sh.wsh,
            *sh.wmoe,
        ]

    def run(self, *, state, noise, out, k_all, v_all, pmask, cos_e, sin_e) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                state=state, noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask, cos_e=cos_e, sin_e=sin_e
            ),
            self.program(
                state=state, noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask, cos_e=cos_e, sin_e=sin_e
            ),
        )
