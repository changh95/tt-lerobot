"""Stage 3 (``MOLMO_EXPERT``) host driver: Zero-Barrier 4-Band Disjoint Multi-Hub + Fused Distributed L1 bfp8 KV."""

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
from .weights import MolmoAct2FoldedWeights, pack_direct_regions, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
ME_KERNELS = {r: str(KDIR / f"me_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match me_defs.hpp (29 CBs: 0..28)
CB_W16, CB_S16, CB_PART, CB_STAT, CB_MR, CB_KV, CB_Q_PEER = 0, 1, 2, 3, 4, 5, 6
CB_O16, CB_O8, CB_O32, CB_Q, CB_SS, CB_M, CB_PL, CB_D, CB_PF, CB_SCR = 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
CB_BIG, CB_KV_L1, CB_W8, CB_XN, CB_ACT, CB_XRES = 17, 18, 19, 20, 21, 22
CB_ROPE96, CB_MSK, CB_CONST, CB_VECL1, CB_CTRL, CB_SYNC = 23, 24, 25, 26, 27, 28

T8, T16, T32 = 1088, 2048, 4096
WP_TILES = 8
W_RING_TILES = 20 * WP_TILES  # 160 bfp8 tiles (174,080 B)
BIG_BYTES = 507_904           # 496 KiB (supports 2-row ping-pong PreCtx!)
VEC_SLOTS = 256
VEC_BYTES = VEC_SLOTS * 64    # 16,384 B
VECL1_BYTES = VEC_BYTES + 21_504  # 37,888 B
CTRL_BYTES = 64
SYNC_BYTES = 1792

WID_HUB0, WID_HUB1, WID_HUB2, WID_HUB3, WID_IDLE = 96, 97, 98, 99, 0xFF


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
    """Map logical (x, y) to 4-Band Disjoint Multi-Hub worker ID (0..95 workers, 96..99 HUB0..3, 0xFF spare)."""
    if y == 9:
        if x == ncol - 1:
            return WID_HUB0
        if x == ncol - 2:
            return WID_HUB1
        if x == ncol - 3:
            return WID_HUB2
        if x == ncol - 4:
            return WID_HUB3
        return WID_IDLE
    if x < 8 and y < 9:
        band = y // 3
        h = x
        d = y % 3
        return band * C.E_D + h * C.E_HD + d
    if 8 <= x <= 10 and y < 8:
        h = y
        d = x - 8
        return 3 * C.E_D + h * C.E_HD + d
    return WID_IDLE


class MolmoExpertWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 3 across ALL prompt buckets & runtime step counts."""

    def __init__(
        self,
        device,
        weights: MolmoAct2FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG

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

        # 1. Shared Context K/V projection weights [1024, 768] in bf16: 8 heads x 96 tiles (1 head/bank!)
        wt_ck = w_tiles(weights.w_ctx_k).to(torch.bfloat16)  # [32, 24, 32, 32]
        wt_cv = w_tiles(weights.w_ctx_v).to(torch.bfloat16)  # [32, 24, 32, 32]
        ck_items, cv_items = [], []
        for h in range(C.E_HEADS):
            ik = torch.empty(C.V_NKV * C.E_HD, TILE, TILE, dtype=torch.bfloat16)
            iv = torch.empty(C.V_NKV * C.E_HD, TILE, TILE, dtype=torch.bfloat16)
            for dd in range(C.E_HD):
                ik[dd :: C.E_HD] = wt_ck[:, h * C.E_HD + dd]
                iv[dd :: C.E_HD] = wt_cv[:, h * C.E_HD + dd]
            ck_items.append(ik)
            cv_items.append(iv)
        self.wctx = registry.register(
            "me/wctx",
            upload_bank_striped_arena(device, pack_direct_regions([ck_items, cv_items]), dtype=ttnn.bfloat16),
        )

        # 2. action_embed [32, 768] & final_layer [768, 32] in bf16 (loaded ONCE into L1 at boot!)
        wt_in = w_tiles(weights.w_act_in).to(torch.bfloat16)  # [1, 24, 32, 32]
        self.win = up_bf16("me/win", wt_in[0].reshape(-1, TILE))
        wt_out = w_tiles(weights.w_act_out).to(torch.bfloat16)  # [24, 1, 32, 32]
        self.wout = up_bf16("me/wout", wt_out[:, 0].reshape(-1, TILE))

        # 3. Single 8-bank continuous weight streaming arena C_WE_ALL (ALL 36 layers, bank = wid % 8!)
        #    Per-layer consumption order per core wid (band = wid // 24, n = wid % 24):
        #      Band 0 (12 pages/L): SO[0..7](1), CQ[0..7](1), CO[0..7](1), GU(6), DOWN[0..23](3)
        #      Band 1 (14 pages/L): SQKV_Q(3), SO[8..15](1), CO[8..15](1), GU(6), DOWN[24..47](3)
        #      Band 2 (14 pages/L): SQKV_K(3), SO[16..23](1), CQ[8..15](1), GU(6), DOWN[48..71](3)
        #      Band 3 (14 pages/L): SQKV_V(3), CQ[16..23](1), CO[16..23](1), GU(6), DOWN[72..95](3)
        #    AND compact 1-row (64 B = 32 bf16) bias table C_VEC [97, 256 * 32] ROW_MAJOR!
        core_tiles: List[List[torch.Tensor]] = [[] for _ in range(96)]
        vec_table = torch.zeros(97, VEC_SLOTS, TILE, dtype=torch.bfloat16)

        b_in_t = weights.b_act_in.to(torch.bfloat16).reshape(C.E_D, TILE)
        for n in range(C.E_D):
            vec_table[n, C.E_L * 6] = b_in_t[n]
        vec_table[WID_HUB0, 0] = weights.b_act_out.to(torch.bfloat16).reshape(TILE)

        for l, lay in enumerate(weights.expert_layers):
            wt_sqkv = w_tiles(lay.w_sqkv).to(torch.bfloat16)  # [24, 72, 32, 32]
            wt_so = w_tiles(lay.w_so).to(torch.bfloat16)      # [24, 24, 32, 32]
            wt_cq = w_tiles(lay.w_cq).to(torch.bfloat16)      # [24, 24, 32, 32]
            wt_co = w_tiles(lay.w_co).to(torch.bfloat16)      # [24, 24, 32, 32]
            wt_gu = w_tiles(lay.w_gu).to(torch.bfloat16)      # [24, 192, 32, 32]
            wt_dn = w_tiles(lay.w_down).to(torch.bfloat16)    # [96, 24, 32, 32]

            b_sqkv = lay.b_sqkv.to(torch.bfloat16).reshape(3 * C.E_D, TILE)
            b_so = lay.b_so.to(torch.bfloat16).reshape(C.E_D, TILE)
            b_cq = lay.b_cq.to(torch.bfloat16).reshape(C.E_D, TILE)
            b_co = lay.b_co.to(torch.bfloat16).reshape(C.E_D, TILE)
            b_up = lay.b_up.to(torch.bfloat16).reshape(C.E_I, TILE)
            b_gate = lay.b_gate.to(torch.bfloat16).reshape(C.E_I, TILE)
            b_dn = lay.b_down.to(torch.bfloat16).reshape(C.E_D, TILE)

            gu_inter = torch.empty(C.E_I, 2 * C.E_D, TILE, TILE, dtype=torch.bfloat16)
            gu_inter[:, 0::2] = wt_gu[:, : C.E_I].permute(1, 0, 2, 3)
            gu_inter[:, 1::2] = wt_gu[:, C.E_I :].permute(1, 0, 2, 3)

            for wid in range(96):
                band = wid // C.E_D
                n = wid % C.E_D
                v0 = l * 6
                vec_table[wid, v0 + 3] = b_up[wid]
                vec_table[wid, v0 + 4] = b_gate[wid]
                if band == 0:
                    core_tiles[wid].append(
                        torch.cat([wt_so[0:8, n], wt_cq[0:8, n], wt_co[0:8, n], gu_inter[wid], wt_dn[0:24, n]], dim=0)
                    )
                    vec_table[wid, v0 + 0] = b_so[n]
                    vec_table[wid, v0 + 1] = b_cq[n]
                    vec_table[wid, v0 + 2] = b_co[n]
                    vec_table[wid, v0 + 5] = b_dn[n]
                elif band == 1:
                    core_tiles[wid].append(
                        torch.cat(
                            [wt_sqkv[:, n], wt_so[8:16, n], wt_co[8:16, n], gu_inter[wid], wt_dn[24:48, n]], dim=0
                        )
                    )
                    vec_table[wid, v0 + 0] = b_sqkv[n]
                elif band == 2:
                    core_tiles[wid].append(
                        torch.cat(
                            [wt_sqkv[:, C.E_D + n], wt_so[16:24, n], wt_cq[8:16, n], gu_inter[wid], wt_dn[48:72, n]],
                            dim=0,
                        )
                    )
                    vec_table[wid, v0 + 0] = b_sqkv[C.E_D + n]
                else:
                    core_tiles[wid].append(
                        torch.cat(
                            [wt_sqkv[:, 2 * C.E_D + n], wt_cq[16:24, n], wt_co[16:24, n], gu_inter[wid], wt_dn[72:96, n]],
                            dim=0,
                        )
                    )
                    vec_table[wid, v0 + 0] = b_sqkv[2 * C.E_D + n]

        self.w_off_bytes: List[int] = [0] * 96
        self.w_pages: List[int] = [0] * 96
        bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_tile_cursor = [0] * N_DRAM_BANKS
        for wid in range(96):
            cat = torch.cat(core_tiles[wid], dim=0)
            nt = int(cat.shape[0])
            assert nt % WP_TILES == 0, (wid, nt)
            b = wid % N_DRAM_BANKS
            self.w_off_bytes[wid] = bank_tile_cursor[b] * T8
            self.w_pages[wid] = nt // WP_TILES
            bank_tile_cursor[b] += nt
            bank_chunks[b].append(cat)
        assert len(set(bank_tile_cursor)) == 1, f"Bank imbalance: {bank_tile_cursor}"

        we_arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        self.we_all = registry.register("me/we_all", upload_bank_striped_arena(device, we_arena, dtype=ttnn.bfloat8_b))

        self.vec = registry.register(
            "me/vec",
            ttnn.from_torch(
                vec_table.reshape(97, VEC_SLOTS * TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.smask = up_bf16("me/smask", C.build_expert_self_mask(weights.chunk_size))
        self.act_mask = up_bf16("me/act_mask", C.build_action_dim_mask(weights.action_dim_raw))

        # Static 96D RoPE + P_ROT96 constant table: 15 tiles ([cos(3) | sin(3) | P_ROT96(9)])
        cos96, sin96, p_rot96 = C.build_expert_rope_96(TILE)
        cos_t = cos96.reshape(TILE, 3, TILE).permute(1, 0, 2).contiguous()
        sin_t = sin96.reshape(TILE, 3, TILE).permute(1, 0, 2).contiguous()
        prot_t = w_tiles(p_rot96).reshape(9, TILE, TILE).contiguous()
        self.rope96 = up_bf16("me/rope96", torch.cat([cos_t, sin_t, prot_t], dim=0).reshape(-1, TILE))

        # Fixed-address runtime control buffer (64 B) & compact 1-row modulation table [MAX_STEPS*24, 326*32]
        self.ctrl = registry.register(
            "me/ctrl",
            ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.uint32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.mod_tab = registry.register(
            "me/mod_tab",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.E_D, C.E_MOD_VECS_PER_STEP * TILE]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                device,
                dram,
            ),
        )
        self.consts = registry.register("me/consts_exp", make_expert_constants_tensor(device))

        # wid -> (noc_x, noc_y) lookup table cache per grid_x (registered lazily on first program creation)
        self._widxy_by_ncol: Dict[int, Any] = {}
        self._registry = registry

        self._mod_cache: Dict[int, torch.Tensor] = {}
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
            f"me/widxy_{ncol}",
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

    def _build_mod_tab(self, num_steps: int) -> torch.Tensor:
        cached = self._mod_cache.get(num_steps)
        if cached is not None:
            return cached
        tab = self.weights.precompute_step_mod_table(num_steps).to(torch.bfloat16)  # [N, 326, 768]
        # Reshape to [N, 326, 24, 32] -> permute to [N, 24, 326, 32] so page (s * 24 + n) is 20,864 B contiguous!
        full = torch.zeros(C.MAX_NUM_STEPS, C.E_D, C.E_MOD_VECS_PER_STEP, TILE, dtype=torch.bfloat16)
        full[:num_steps] = tab.reshape(num_steps, C.E_MOD_VECS_PER_STEP, C.E_D, TILE).permute(0, 2, 1, 3)
        out = full.reshape(C.MAX_NUM_STEPS * C.E_D, C.E_MOD_VECS_PER_STEP * TILE).contiguous()
        self._mod_cache[num_steps] = out
        return out

    def upload_runtime_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Update fixed-address ``ctrl`` & compact ``mod_tab`` for runtime ``num_steps in 1..16`` (zero recapture!)."""
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside 1..{C.MAX_NUM_STEPS}")
        step_dt = (1.0 / float(n)) if dt is None else float(dt)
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
            ttnn.from_torch(self._build_mod_tab(n), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.mod_tab,
        )
        self._cur_num_steps = n
        self._cur_dt = step_dt


class MolmoExpertProgram:
    """Persistent ``MOLMO_EXPERT`` stage for one compiled prompt bucket (runtime ``num_steps`` 1..16!)."""

    def __init__(
        self,
        device,
        shared: MolmoExpertWeightsOnDevice,
        preset: C.MolmoAct2CompiledPreset,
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
        w_off = self.shared.w_off_bytes[wid] if wid < 96 else 0
        w_pages = self.shared.w_pages[wid] if wid < 96 else 0
        return [
            x,
            y,
            y * self.ncol + x,
            wid,
            g[0],
            g[1],
            g[2],
            g[3],
            w_off,
            w_pages,
            *[self._noc[(xx, 0)][0] for xx in range(self.ncol)],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, *, noise, out, k_all, v_all, pmask) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.ctrl),
            addr(noise),
            addr(out),
            addr(k_all),
            addr(v_all),
            addr(pmask),
            addr(sh.smask),
            addr(sh.act_mask),
            addr(sh.rope96),
            addr(sh.mod_tab),
            addr(sh.vec),
            addr(sh.consts),
            addr(self.widxy),
            addr(sh.wctx),
            addr(sh.win),
            addr(sh.wout),
            addr(sh.we_all),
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
        # Minimal 1-page placeholders for dynamic re-pointed CBs (0..16)
        for idx in (CB_W16, CB_S16, CB_Q_PEER, CB_O16, CB_Q, CB_SS, CB_M, CB_D):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_KV, CB_O8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_PART, CB_STAT, CB_MR, CB_O32, CB_PL, CB_PF, CB_SCR):
            cbs.append(cbd(T32, idx, fp32, T32))
        # Static permanent CBs (17..28)
        cbs.append(cbd(BIG_BYTES, CB_BIG, bf16, BIG_BYTES))
        cbs.append(cbd(3 * 6 * self.pt * T8, CB_KV_L1, bfp8, T8))
        cbs.append(cbd(W_RING_TILES * T8, CB_W8, bfp8, T8))
        cbs.append(cbd(C.E_D * T8, CB_XN, bfp8, T8))
        cbs.append(cbd(C.E_D * T8, CB_ACT, bfp8, T8))
        cbs.append(cbd(1 * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(15 * T16, CB_ROPE96, bf16, T16))
        cbs.append(cbd((self.pt + 1) * T16, CB_MSK, bf16, T16))
        cbs.append(cbd(4 * T16, CB_CONST, bf16, T16))
        cbs.append(cbd(VECL1_BYTES, CB_VECL1, bf16, VECL1_BYTES))
        cbs.append(cbd(CTRL_BYTES, CB_CTRL, bf16, CTRL_BYTES))
        cbs.append(cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES))
        return cbs

    def program(self, *, noise, out, k_all, v_all, pmask):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            f32_bits(C.E_RMS_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            f32_bits(1.0 / float(C.E_HD_RAW)),
            f32_bits(C.E_Q_SCALE),
            *ttnn.TensorAccessorArgs(noise).get_compile_time_args(),
        ]
        common = self._common_args(noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [x, y, _core_wid(x, y, self.ncol)]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_PART, CB_MR, CB_PL, CB_XRES):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("MOLMO_NCOL", str(self.ncol)),
            ("MOLMO_MM_FID", str(self.preset.mm_fidelity)),
            ("MOLMO_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=ME_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=ME_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=ME_KERNELS["trisc"],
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

    def io_tensors(self, *, noise, out, k_all, v_all, pmask) -> List:
        sh = self.shared
        return [
            noise,
            out,
            k_all,
            v_all,
            pmask,
            sh.ctrl,
            sh.smask,
            sh.act_mask,
            sh.rope96,
            sh.mod_tab,
            sh.vec,
            sh.consts,
            self.widxy,
            sh.wctx,
            sh.win,
            sh.wout,
            sh.we_all,
        ]

    def run(self, *, noise, out, k_all, v_all, pmask) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask),
            self.program(noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask),
        )
