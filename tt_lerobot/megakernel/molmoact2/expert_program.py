"""Stage 3 (``MOLMO_EXPERT``) host driver: One-time 36L Context KV + Runtime N-step AdaLN Flow Action Expert."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_base_constants_tensor
from .weights import MolmoAct2FoldedWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
ME_KERNELS = {r: str(KDIR / f"me_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match me_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4, 5
CB_X32, CB_STAT, CB_Q, CB_KV, CB_MSK = 6, 7, 8, 9, 10
CB_HEAD, CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 18, 19, 20, 21
CB_ACT, CB_XRES, CB_RSTD, CB_RSV = 22, 23, 24, 25
CB_SCR, CB_O16, CB_O32 = 26, 27, 28
OPD_BYTES = 256
SYNC_BYTES = 32 * 16
T8, T16, T32 = 1088, 2048, 4096
# Worst L1 op: K_PRECTX_MM (~544 KB); 640 KiB + 192 KiB CB_ACT = 832 KiB (>500 KiB free in 1,395,712 B L1!)
ARENA_BYTES = 655_360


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

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        # Shared Context K/V projection weights [1024, 768] in bf16: 12 col pairs x 64 tiles each
        wt_ck = w_tiles(weights.w_ctx_k)  # [32, 24, 32, 32]
        wt_cv = w_tiles(weights.w_ctx_v)  # [32, 24, 32, 32]
        ck_items, cv_items = [], []
        for p in range(C.E_D // 2):
            ik = torch.empty(2 * C.V_NKV, TILE, TILE, dtype=torch.bfloat16)
            ik[0::2] = wt_ck[:, 2 * p].to(torch.bfloat16)
            ik[1::2] = wt_ck[:, 2 * p + 1].to(torch.bfloat16)
            ck_items.append(ik)
            iv = torch.empty(2 * C.V_NKV, TILE, TILE, dtype=torch.bfloat16)
            iv[0::2] = wt_cv[:, 2 * p].to(torch.bfloat16)
            iv[1::2] = wt_cv[:, 2 * p + 1].to(torch.bfloat16)
            cv_items.append(iv)
        self.wctx = registry.register(
            "me/wctx",
            upload_bank_striped_arena(device, pack_direct_regions([ck_items, cv_items]), dtype=ttnn.bfloat16),
        )

        # action_embed [32, 768] & final_layer [768, 32] in bf16
        wt_in = w_tiles(weights.w_act_in)  # [1, 24, 32, 32]
        self.win = registry.register(
            "me/win",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_in[0:1, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat16
            ),
        )
        wt_out = w_tiles(weights.w_act_out)  # [24, 1, 32, 32]
        self.wout = registry.register(
            "me/wout",
            upload_bank_striped_arena(device, pack_direct_regions([[wt_out[:, 0]]]), dtype=ttnn.bfloat16),
        )

        # 36 Action Expert layer bfp8 bank-striped arenas: [SQKV(24x72), SO(24x24), CQ(8x72), CO(24x24), GU(96x48), DN(72x32)]
        self.we = []
        evec_tiles = []
        for l, lay in enumerate(weights.expert_layers):
            # SQKV: 24 heads (8 Q + 8 K + 8 V), each head = 3 interleaved output cols per K-tile -> 72 tiles!
            wt_sqkv = w_tiles(lay.w_sqkv)  # [24, 72, 32, 32]
            sqkv_items = []
            for h in range(3 * C.E_HEADS):
                item = torch.empty(C.E_D * C.E_HD, TILE, TILE, dtype=torch.bfloat16)
                for d in range(C.E_HD):
                    item[d :: C.E_HD] = wt_sqkv[:, h * C.E_HD + d].to(torch.bfloat16)
                sqkv_items.append(item)

            # SO: 24 cols x 24 tiles
            wt_so = w_tiles(lay.w_so)
            so_items = [wt_so[:, n].to(torch.bfloat16) for n in range(C.E_D)]

            # CQ: 8 heads x 72 tiles (3 interleaved output cols per K-tile)
            wt_cq = w_tiles(lay.w_cq)
            cq_items = []
            for h in range(C.E_HEADS):
                item = torch.empty(C.E_D * C.E_HD, TILE, TILE, dtype=torch.bfloat16)
                for d in range(C.E_HD):
                    item[d :: C.E_HD] = wt_cq[:, h * C.E_HD + d].to(torch.bfloat16)
                cq_items.append(item)

            # CO: 24 cols x 24 tiles
            wt_co = w_tiles(lay.w_co)
            co_items = [wt_co[:, n].to(torch.bfloat16) for n in range(C.E_D)]

            # GU: 96 items x 48 tiles ([up, gate] interleaved)
            wt_gu = w_tiles(lay.w_gu)  # [24, 192, 32, 32]
            gu_items = []
            for p in range(C.E_I):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.bfloat16)
                item[0::2] = wt_gu[:, p].to(torch.bfloat16)
                item[1::2] = wt_gu[:, C.E_I + p].to(torch.bfloat16)
                gu_items.append(item)

            # DN: 3 kg x 24 cols = 72 items x 32 tiles
            wt_dn = w_tiles(lay.w_down)  # [96, 24, 32, 32]
            dn_items = [
                wt_dn[kg * 32 : (kg + 1) * 32, n].to(torch.bfloat16)
                for kg in range(3)
                for n in range(C.E_D)
            ]

            arena = pack_direct_regions(
                [sqkv_items, so_items, cq_items, co_items, gu_items, dn_items],
                dtype=torch.bfloat16,
            )
            self.we.append(registry.register(f"me/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))

            evec_tiles.append(
                torch.cat(
                    [
                        row_bcast_tiles(lay.b_sqkv),
                        row_bcast_tiles(lay.b_so),
                        row_bcast_tiles(lay.b_cq),
                        row_bcast_tiles(lay.b_co),
                        row_bcast_tiles(lay.b_up),
                        row_bcast_tiles(lay.b_gate),
                        row_bcast_tiles(lay.b_down),
                    ],
                    dim=0,
                )
            )

        self.evec = up_bf16("me/evec", torch.cat(evec_tiles, dim=0).reshape(-1, TILE))
        self.b_in = up_bf16("me/b_in", row_bcast_tiles(weights.b_act_in).reshape(-1, TILE))
        self.b_out = up_bf16("me/b_out", row_bcast_tiles(weights.b_act_out).reshape(TILE, TILE))
        self.smask = up_bf16("me/smask", C.build_expert_self_mask(weights.chunk_size))
        self.act_mask = up_bf16("me/act_mask", C.build_action_dim_mask(weights.action_dim_raw))

        # Static 96D RoPE + P_ROT96 constant table: 15 tiles ([cos(3) | sin(3) | P_ROT96(9)])
        cos96, sin96, p_rot96 = C.build_expert_rope_96(TILE)
        cos_t = cos96.reshape(TILE, 3, TILE).permute(1, 0, 2).contiguous()  # [3, 32, 32]
        sin_t = sin96.reshape(TILE, 3, TILE).permute(1, 0, 2).contiguous()  # [3, 32, 32]
        prot_t = w_tiles(p_rot96).reshape(9, TILE, TILE).contiguous()  # [9, 32, 32]
        self.rope96 = up_bf16("me/rope96", torch.cat([cos_t, sin_t, prot_t], dim=0).reshape(-1, TILE))

        # Fixed-address runtime control buffer (64 B) & modulation table [MAX_STEPS, 326, 24]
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
                ttnn.Shape([C.MAX_NUM_STEPS * C.E_MOD_VECS_PER_STEP * C.E_D * TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("me/consts", make_base_constants_tensor(device))
        )

        # Scratch: xt/xt16 + 36L projected & normalized Context K/V (only 56 MB in bf16!)
        self.xt = scratch("me/xt", [TILE, TILE], ttnn.float32)
        self.xt16 = scratch("me/xt16", [TILE, TILE], ttnn.bfloat16)
        self.kc = scratch("me/kc", [C.E_L * self.max_pt * TILE, C.E_HIDDEN], ttnn.bfloat16)
        self.vc = scratch("me/vc", [C.E_L * self.max_pt * TILE, C.E_HIDDEN], ttnn.bfloat16)

        self._mod_cache: Dict[int, torch.Tensor] = {}
        self._cur_num_steps = -1
        self._cur_dt = 0.0
        self.upload_runtime_schedule(C.DEFAULT_NUM_STEPS)

    def _build_mod_tab(self, num_steps: int) -> torch.Tensor:
        cached = self._mod_cache.get(num_steps)
        if cached is not None:
            return cached
        tab = self.weights.precompute_step_mod_table(num_steps)  # [N, 326, 768]
        full = torch.zeros(C.MAX_NUM_STEPS, C.E_MOD_VECS_PER_STEP, C.E_D, TILE, TILE, dtype=torch.bfloat16)
        bcast = tab.to(torch.bfloat16).reshape(num_steps, C.E_MOD_VECS_PER_STEP, C.E_D, 1, TILE).expand(
            -1, -1, -1, TILE, TILE
        )
        full[:num_steps] = bcast
        out = full.reshape(-1, TILE).contiguous()
        self._mod_cache[num_steps] = out
        return out

    def upload_runtime_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Update fixed-address ``ctrl`` & ``mod_tab`` for runtime ``num_steps in 1..16`` (zero trace recapture!)."""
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
            ttnn.from_torch(self._build_mod_tab(n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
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

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x,
            y,
            y * self.ncol + x,
            hub[0],
            hub[1],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, *, noise, out, k_all, v_all, pmask) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.ctrl),
            addr(noise),
            addr(out),
            addr(sh.xt),
            addr(sh.xt16),
            addr(k_all),
            addr(v_all),
            addr(sh.kc),
            addr(sh.vc),
            addr(pmask),
            addr(sh.smask),
            addr(sh.act_mask),
            addr(sh.rope96),
            addr(sh.mod_tab),
            addr(sh.evec),
            addr(sh.b_in),
            addr(sh.b_out),
            addr(sh.consts),
            addr(sh.wctx),
            addr(sh.win),
            addr(sh.wout),
            *[addr(t) for t in sh.we],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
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
        cbs = [
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_Q, CB_KV, CB_MSK, CB_HEAD, CB_SS, CB_M, CB_OP, CB_PM, CB_O16, CB_RSV):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_X32, CB_STAT, CB_PL, CB_D, CB_SCR, CB_O32):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        cbs.append(cbd(C.E_I * T16, CB_ACT, bf16, T16))
        cbs.append(cbd(2 * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(1 * T32, CB_RSTD, fp32, T32))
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
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.xt).get_compile_time_args(),
        ]
        common = self._common_args(noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [y * self.ncol + x]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PART, CB_PL, CB_XRES, CB_RSTD):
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
            sh.xt,
            sh.xt16,
            sh.kc,
            sh.vc,
            sh.smask,
            sh.act_mask,
            sh.rope96,
            sh.mod_tab,
            sh.evec,
            sh.b_in,
            sh.b_out,
            sh.consts,
            sh.wctx,
            sh.win,
            sh.wout,
            *sh.we,
        ]

    def run(self, *, noise, out, k_all, v_all, pmask) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask),
            self.program(noise=noise, out=out, k_all=k_all, v_all=v_all, pmask=pmask),
        )
