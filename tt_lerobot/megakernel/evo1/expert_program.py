"""Stage 3 (``EVO_EXPERT``) host driver: State MLP + 8L Cross-Attn K/V + N-step Flow-Matching DiT."""

from __future__ import annotations

import os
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
from .vision_program import make_constants_tensor
from .weights import (
    Evo1FoldedWeights,
    pack_direct_regions,
    pack_pair_striped_arena,
    row_bcast_tiles,
    w_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
EE_KERNELS = {r: str(KDIR / f"ee_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ee_defs.hpp
CB_IN0, CB_W, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4
CB_O16, CB_O32, CB_X32, CB_SCR, CB_R = 5, 6, 7, 8, 9
CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 10, 11, 12, 13, 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_INBUF, CB_O8 = 19, 20, 21, 22, 23, 24
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096
# Worst op is K_PREKV (~316 KB); 352 KB + 128 KB (CB_INBUF) = 480 KB << 1.37 MB (>850 KB L1 free!)
ARENA_BYTES = 360_448


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


class EvoExpertWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 3 across ALL prompt buckets & runtime step counts."""

    def __init__(
        self,
        device,
        weights: Evo1FoldedWeights,
        max_pkt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pkt = int(max_pkt)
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

        wt_st1 = w_tiles(weights.w_st1)
        self.wst1 = registry.register(
            "ee/wst1",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_st1[0:1, n] for n in range(C.E_MLP_H)]]), dtype=ttnn.bfloat8_b
            ),
        )
        wt_st2 = w_tiles(weights.w_st2)
        self.wst2 = registry.register(
            "ee/wst2",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_st2[:, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat8_b
            ),
        )
        wt_a1 = w_tiles(weights.w_act1)
        self.wact1 = registry.register(
            "ee/wact1",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_a1[0:1, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat8_b
            ),
        )
        wt_a2 = w_tiles(weights.w_act2)
        self.wact2 = registry.register(
            "ee/wact2",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_a2[:, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat8_b
            ),
        )
        wt_a3 = w_tiles(weights.w_act3)
        self.wact3 = registry.register(
            "ee/wact3",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_a3[:, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat8_b
            ),
        )

        # seq_pool_proj (norm_out already folded!): 1400 direct items ((h*2 + ch)*14 + p), 28 tiles/item
        wt_pool = w_tiles(weights.w_pool).reshape(C.CHUNK_SIZE, C.E_D, C.E_D, TILE, TILE)
        pool_items: List[torch.Tensor] = []
        for h in range(C.CHUNK_SIZE):
            for ch in range(2):
                k0 = ch * 14
                k1 = k0 + 14
                for p in range(C.E_D // 2):
                    item = torch.empty(28, TILE, TILE, dtype=torch.float32)
                    item[0::2] = wt_pool[h, k0:k1, 2 * p]
                    item[1::2] = wt_pool[h, k0:k1, 2 * p + 1]
                    pool_items.append(item)
        self.wpool = registry.register(
            "ee/wpool",
            upload_bank_striped_arena(device, pack_direct_regions([pool_items]), dtype=ttnn.bfloat8_b),
        )

        wt_m1 = w_tiles(weights.w_mlp1)
        m1_items = []
        for p in range(C.E_MLP_H // 2):
            item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
            item[0::2] = wt_m1[:, 2 * p]
            item[1::2] = wt_m1[:, 2 * p + 1]
            m1_items.append(item)
        self.wmlp1 = registry.register(
            "ee/wmlp1",
            upload_bank_striped_arena(device, pack_direct_regions([m1_items]), dtype=ttnn.bfloat8_b),
        )

        m2_items = [w_tiles(weights.w_mlp2_steps[h])[:, 0] for h in range(C.CHUNK_SIZE)]
        self.wmlp2 = registry.register(
            "ee/wmlp2",
            upload_bank_striped_arena(device, pack_direct_regions([m2_items]), dtype=ttnn.bfloat8_b),
        )

        # 8 DiT layers: PREKV pair-striped arena + per-step direct arena (Q, O, FF1_folded, FF2) + EVEC biases
        self.wkv = []
        self.we = []
        evec_tiles = []
        for l, lay in enumerate(weights.expert_layers):
            akv = pack_pair_striped_arena([(lay.w_kv, C.E_NATT, 7, _pair_col)])
            self.wkv.append(registry.register(f"ee/wkv_{l}", upload_bank_striped_arena(device, akv, dtype=ttnn.bfloat8_b)))

            wt_q = w_tiles(lay.w_q)
            q_items = []
            for p in range(C.E_NATT // 2):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                item[0::2] = wt_q[:, 2 * p]
                item[1::2] = wt_q[:, 2 * p + 1]
                q_items.append(item)

            wt_o = w_tiles(lay.w_o)
            o_items = [wt_o[:, n] for n in range(C.E_D)]

            wt_f1 = w_tiles(lay.w_ff1_folded)
            f1_items = []
            for p in range(C.E_FF // 2):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                item[0::2] = wt_f1[:, 2 * p]
                item[1::2] = wt_f1[:, 2 * p + 1]
                f1_items.append(item)

            wt_f2 = w_tiles(lay.w_ff2)
            f2_items = []
            for kg in range(4):
                k0 = kg * 28
                k1 = k0 + 28
                for p in range(C.E_D // 2):
                    item = torch.empty(56, TILE, TILE, dtype=torch.float32)
                    item[0::2] = wt_f2[k0:k1, 2 * p]
                    item[1::2] = wt_f2[k0:k1, 2 * p + 1]
                    f2_items.append(item)

            arena = pack_direct_regions([q_items, o_items, f1_items, f2_items])
            self.we.append(registry.register(f"ee/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))

            evec_tiles.append(
                torch.cat(
                    [
                        row_bcast_tiles(lay.b_kv),
                        row_bcast_tiles(lay.b_q),
                        row_bcast_tiles(lay.b_o),
                        row_bcast_tiles(lay.b_ff2),
                    ],
                    dim=0,
                )
            )

        self.evec = up_bf16("ee/evec", torch.cat(evec_tiles, dim=0).reshape(-1, TILE))
        self.act_pos = up_bf16("ee/act_pos", weights.act_pos_enc)
        self.bst1 = up_bf16("ee/bst1", row_bcast_tiles(weights.b_st1).reshape(-1, TILE))
        self.bst2 = up_bf16("ee/bst2", row_bcast_tiles(weights.b_st2).reshape(-1, TILE))
        self.bact1 = up_bf16("ee/bact1", row_bcast_tiles(weights.b_act1).reshape(-1, TILE))
        self.bact2 = up_bf16("ee/bact2", row_bcast_tiles(weights.b_act2).reshape(-1, TILE))
        self.bact3 = up_bf16("ee/bact3", row_bcast_tiles(weights.b_act3).reshape(-1, TILE))
        self.bpool = up_bf16("ee/bpool", row_bcast_tiles(weights.b_pool).reshape(-1, TILE))
        self.bmlp1 = up_bf16("ee/bmlp1", row_bcast_tiles(weights.b_mlp1).reshape(-1, TILE))
        bmlp2_tiles = torch.stack([row_bcast_tiles(weights.b_mlp2_steps[h])[0] for h in range(C.CHUNK_SIZE)], dim=0)
        self.bmlp2 = up_bf16("ee/bmlp2", bmlp2_tiles.reshape(-1, TILE))

        # Fixed-address runtime control buffer (64 B) & per-step folded FF1 biases [32 * 8 * 112 * 32, 32]
        self.ctrl = registry.register(
            "ee/ctrl",
            ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.uint32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bff1_step = registry.register(
            "ee/bff1_step",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.E_L * C.E_FF * TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("ee/consts", make_constants_tensor(device))

        self.xt = scratch("ee/xt", [2 * TILE, TILE], ttnn.float32)
        self.xt16 = scratch("ee/xt16", [2 * TILE, TILE], ttnn.bfloat16)
        self.x_e = scratch("ee/x_e", [2 * TILE, C.E_HIDDEN], ttnn.float32)
        self.xn_e = scratch("ee/xn_e", [2 * TILE, C.E_HIDDEN], ttnn.bfloat16)
        self.ctx_e = scratch("ee/ctx_e", [2 * TILE, C.E_NATT * TILE], ttnn.bfloat16)
        self.h_e = scratch("ee/h_e", [4 * 2 * TILE, C.E_HIDDEN], ttnn.bfloat16)
        self.q_e = scratch("ee/q_e", [C.E_HEADS * 2 * TILE, C.E_HD_PAD], ttnn.bfloat16)
        kv_rows = self.max_pkt * TILE
        self.kc = [scratch(f"ee/kc_{l}", [kv_rows, C.E_NATT * TILE], ttnn.bfloat8_b) for l in range(C.E_L)]
        self.vc = [scratch(f"ee/vc_{l}", [kv_rows, C.E_NATT * TILE], ttnn.bfloat8_b) for l in range(C.E_L)]

        # Host cache of packed per-step FF1 biases by num_steps -> instant switching!
        self._bff1_cache: Dict[int, torch.Tensor] = {}
        self._cur_num_steps = -1
        self._cur_dt = 0.0
        self.upload_runtime_schedule(C.DEFAULT_NUM_STEPS)

    def _build_bff1_step(self, num_steps: int) -> torch.Tensor:
        cached = self._bff1_cache.get(num_steps)
        if cached is not None:
            return cached
        te = C.build_step_time_embeddings(num_steps, self.weights.time_pe)[:num_steps]  # [N, 896]
        full = torch.zeros(C.MAX_NUM_STEPS, C.E_L, C.E_FF, TILE, TILE, dtype=torch.bfloat16)
        for l, lay in enumerate(self.weights.expert_layers):
            # [N, 3584] = b_ff1_base + te @ w_ff1_raw
            b_all = (lay.b_ff1_base[None, :] + te @ lay.w_ff1_raw).to(torch.bfloat16)  # [N, 3584]
            full[:num_steps, l] = b_all.reshape(num_steps, C.E_FF, 1, TILE).expand(-1, -1, TILE, -1)
        out = full.reshape(-1, TILE).contiguous()
        self._bff1_cache[num_steps] = out
        return out

    def upload_runtime_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Update fixed-address ``ctrl`` & folded ``bff1_step`` for runtime ``num_steps in 1..32`` (zero trace recapture!)."""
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
            ttnn.from_torch(self._build_bff1_step(n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.bff1_step,
        )
        self._cur_num_steps = n
        self._cur_dt = step_dt


class EvoExpertProgram:
    """Persistent ``EVO_EXPERT`` stage for one compiled prompt bucket (runtime ``num_steps`` 1..32!)."""

    def __init__(
        self,
        device,
        shared: EvoExpertWeightsOnDevice,
        preset: C.Evo1CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.pkt = preset.pkt
        self.pk_rpb = (self.pkt + 7) // 8
        assert self.pk_rpb <= 3, f"PKT={self.pkt} yields pk_rpb={self.pk_rpb} > 3"
        self.pk_nb = (self.pkt + self.pk_rpb - 1) // self.pk_rpb

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        wf = self._noc[(x, 8)]
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x,
            y,
            y * self.ncol + x,
            wf[0],
            wf[1],
            hub[0],
            hub[1],
            self._noc[(x, 0)][0],
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, fused_out, state_in, ctx_mask, noise, out) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.ctrl),
            addr(fused_out),
            addr(state_in),
            addr(ctx_mask),
            addr(noise),
            addr(out),
            addr(sh.xt),
            addr(sh.xt16),
            addr(sh.x_e),
            addr(sh.xn_e),
            addr(sh.ctx_e),
            addr(sh.h_e),
            addr(sh.q_e),
            addr(sh.bff1_step),
            addr(sh.act_pos),
            addr(sh.bst1),
            addr(sh.bst2),
            addr(sh.bact1),
            addr(sh.bact2),
            addr(sh.bact3),
            addr(sh.evec),
            addr(sh.bpool),
            addr(sh.bmlp1),
            addr(sh.bmlp2),
            addr(sh.consts),
            addr(sh.wst1),
            addr(sh.wst2),
            addr(sh.wact1),
            addr(sh.wact2),
            addr(sh.wact3),
            addr(sh.wpool),
            addr(sh.wmlp1),
            addr(sh.wmlp2),
            *[addr(t) for t in sh.wkv],
            *[addr(t) for t in sh.we],
            *[addr(t) for t in sh.kc],
            *[addr(t) for t in sh.vc],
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
            cbd(4 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W, bfp8, T8),
            cbd(T8, CB_KV, bfp8, T8),
            cbd(T8, CB_O8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_S16, CB_O16, CB_Q, CB_MSK, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL, CB_D):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        cbs.append(cbd(64 * T16, CB_INBUF, bf16, T16))
        return cbs

    def program(self, fused_out, state_in, ctx_mask, noise, out):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.pkt,
            self.pk_nb,
            self.pk_rpb,
            f32_bits(C.E_LN_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.x_e).get_compile_time_args(),
        ]
        common = self._common_args(fused_out, state_in, ctx_mask, noise, out)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PART, CB_PL):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("EVO_NCOL", str(self.ncol)),
            ("EVO_MM_FID", str(self.preset.mm_fidelity)),
            ("EVO_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=EE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EE_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_empty,
                common_runtime_args=[],
                defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(self, fused_out, state_in, ctx_mask, noise, out) -> List:
        sh = self.shared
        return [
            fused_out,
            state_in,
            ctx_mask,
            noise,
            out,
            sh.ctrl,
            sh.xt,
            sh.xt16,
            sh.x_e,
            sh.xn_e,
            sh.ctx_e,
            sh.h_e,
            sh.q_e,
            sh.bff1_step,
            sh.act_pos,
            sh.bst1,
            sh.bst2,
            sh.bact1,
            sh.bact2,
            sh.bact3,
            sh.evec,
            sh.bpool,
            sh.bmlp1,
            sh.bmlp2,
            sh.consts,
            sh.wst1,
            sh.wst2,
            sh.wact1,
            sh.wact2,
            sh.wact3,
            sh.wpool,
            sh.wmlp1,
            sh.wmlp2,
            *sh.wkv,
            *sh.we,
            *sh.kc,
            *sh.vc,
        ]

    def run(self, fused_out, state_in, ctx_mask, noise, out) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(fused_out, state_in, ctx_mask, noise, out),
            self.program(fused_out, state_in, ctx_mask, noise, out),
        )
