"""Stage 2 (``G05_PREFIX``) host driver: fused GDN_AB, bfp8 activations/KV, 96-core GDN_CONV, 1x triangle_solve GDN_SCAN."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    kernel_source_digest,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_g05_constants_tensor
from .weights import (
    FullAttnLayerWeights,
    G05FoldedWeights,
    GDNLayerWeights,
    pack_pair_striped_arena,
    pad_k_n,
    row_bcast_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
GP_KERNELS = {r: str(KDIR / f"gp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match gp_defs.hpp (immutable producer->consumer CB partitioning 0..31)
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_X32, CB_R, CB_Q, CB_KV, CB_MSK, CB_G_IN = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
)
CB_O16, CB_O32, CB_O8 = 11, 12, 31
CB_SS, CB_M, CB_PL, CB_SCR, CB_IR, CB_IN08 = 13, 14, 15, 16, 17, 18
CB_G_F0, CB_G_F1, CB_G_F2, CB_G_F3, CB_G_F4, CB_G_F5, CB_G_L, CB_G_U0 = 19, 20, 21, 22, 23, 24, 25, 26
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 27, 28, 29, 30
OPD_BYTES = 256
SYNC_BYTES = 96 * 16
T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 786_432  # 768 KB


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _gu_col(p: int, t: int) -> int:
    return p + C.P_I * t  # [up(192) | gate(192)]


class G05PrefixWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: G05FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        self.ncol = int(ncol)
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

        # Token embedding table in ROW_MAJOR bf16 DRAM
        self.embed = registry.register(
            "gp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # Proprio MLP arenas (bf16) + bias tiles
        self.wprop1 = registry.register(
            "gp/wprop1",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_prop1, C.P_D // 2, 1, _pair_col)], dtype=torch.bfloat16, ncol=self.ncol),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wprop2 = registry.register(
            "gp/wprop2",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_prop2, C.P_D // 2, 16, _pair_col)], dtype=torch.bfloat16, ncol=self.ncol),
                dtype=ttnn.bfloat16,
            ),
        )
        self.bprop1 = up_bf16("gp/bprop1", row_bcast_tiles(weights.b_prop1).reshape(-1, TILE))
        self.bprop2 = up_bf16("gp/bprop2", row_bcast_tiles(weights.b_prop2).reshape(-1, TILE))

        # 24 VLM layer arenas (bfp8; W_GDN_AB fused into W_GDN_IN as pair 128!)
        self.wl = []
        qknorm_tiles: List[torch.Tensor] = []
        convw_tiles: List[torch.Tensor] = []
        gdnnw_tiles: List[torch.Tensor] = []
        gdn_scalars_u32 = torch.zeros(18, 32, dtype=torch.int32)

        gdn_i = 0
        for l, lay in enumerate(weights.vlm_layers):
            if isinstance(lay, GDNLayerWeights):
                w_ab_64 = pad_k_n(lay.w_in_ab, C.P_HIDDEN, 64)
                w_in_fused = torch.cat([lay.w_in_qkvz, w_ab_64], dim=1).contiguous()  # [2048, 8256] = 129 pairs!
                specs = [
                    (w_in_fused, C.GDN_IN_DT // 2 + 1, 16, _pair_col),
                    (lay.w_o, C.P_D // 2, 16, _pair_col),
                    (lay.w_gu, C.P_I, 16, _gu_col),
                    (lay.w_down, C.P_D // 2, 24, _pair_col),
                ]
                a = pack_pair_striped_arena(specs, dtype=torch.float32, ncol=self.ncol)
                self.wl.append(registry.register(f"gp/wl_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))

                # Compact 1-tile-per-(h,comp) conv_w: [4, 6144] -> 48 tiles (rows 0..15 = tap*4 + d) -> 16x less DRAM!
                cw = lay.conv_w.reshape(4, 3, C.GDN_H, C.GDN_HD, TILE)  # [tap, comp, h, d, 32]
                for h in range(C.GDN_H):
                    for comp in range(3):
                        tile = torch.zeros(TILE, TILE, dtype=torch.float32)
                        tile[:16] = cw[:, comp, h, :, :].reshape(16, TILE)
                        convw_tiles.append(tile.unsqueeze(0))
                gdnnw_tiles.append(row_bcast_tiles(lay.norm_w))  # 4 tiles
                for h in range(C.GDN_H):
                    gdn_scalars_u32[gdn_i, h] = struct.unpack("<i", struct.pack("<f", float(lay.neg_a[h])))[0]
                    gdn_scalars_u32[gdn_i, 16 + h] = struct.unpack("<i", struct.pack("<f", float(lay.dt_bias[h])))[0]
                gdn_i += 1
            else:
                assert isinstance(lay, FullAttnLayerWeights)
                qknorm_tiles.append(row_bcast_tiles(lay.q_norm_scaled))  # 8 tiles
                qknorm_tiles.append(row_bcast_tiles(lay.k_norm_1p))  # 8 tiles
                if lay.is_last:
                    specs = [(lay.w_qkv, C.P_NKV, 16, _pair_col)]  # [K(16)|V(16)] = 16 pairs
                else:
                    assert lay.w_o is not None and lay.w_gu is not None and lay.w_down is not None
                    specs = [
                        (lay.w_qkv, C.P_FQKV_N // 2, 16, _pair_col),
                        (lay.w_o, C.P_D // 2, 16, _pair_col),
                        (lay.w_gu, C.P_I, 16, _gu_col),
                        (lay.w_down, C.P_D // 2, 24, _pair_col),
                    ]
                a = pack_pair_striped_arena(specs, dtype=torch.float32, ncol=self.ncol)
                self.wl.append(registry.register(f"gp/wl_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))

        self.qknorm = up_bf16("gp/qknorm", torch.cat(qknorm_tiles, dim=0).reshape(-1, TILE))
        self.convw = up_bf16("gp/convw", torch.cat(convw_tiles, dim=0).reshape(-1, TILE))
        self.gdnnw = up_bf16("gp/gdnnw", torch.cat(gdnnw_tiles, dim=0).reshape(-1, TILE))
        self.gdnsc = registry.register(
            "gp/gdnsc",
            ttnn.from_torch(
                gdn_scalars_u32.contiguous(),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("gp/consts", make_g05_constants_tensor(device))

        # DRAM scratch tensors (sized for max_pt):
        #   - XN_V, CTX_V, H_V in bfp8 (2x less DRAM/NoC BW across all 24 layers!)
        #   - GDN_Q/K/V in bf16 (2x less DRAM BW in GDN_CONV + GDN_SCAN!)
        rows = self.max_pt * TILE
        self.prop_h = scratch("gp/prop_h", [TILE, C.P_HIDDEN], ttnn.float32)
        self.prop_n = scratch("gp/prop_n", [TILE, C.P_HIDDEN], ttnn.bfloat16)
        self.prop_out = scratch("gp/prop_out", [TILE, C.P_HIDDEN], ttnn.float32)
        self.x_v = scratch("gp/x_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.xn_v = scratch("gp/xn_v", [rows, C.P_HIDDEN], ttnn.bfloat8_b)
        self.q_raw = scratch("gp/q_raw", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.k_raw = scratch("gp/k_raw", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.v_raw = scratch("gp/v_raw", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.z_v = scratch("gp/z_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.ab_raw = scratch("gp/ab_raw", [rows, 64], ttnn.bfloat16)
        self.gdn_q = scratch("gp/gdn_q", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.gdn_k = scratch("gp/gdn_k", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.gdn_v = scratch("gp/gdn_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.q_v = scratch("gp/q_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.ctx_v = scratch("gp/ctx_v", [rows, C.P_HIDDEN], ttnn.bfloat8_b)
        self.h_v = scratch("gp/h_v", [rows, 6144], ttnn.bfloat8_b)

        # 6 persistent KV caches shared with Stage 3 (G05_EXPERT): bfp8 [max_pt*32, 512]
        self.k_caches = [scratch(f"gp/kc_{i}", [rows, 512], ttnn.bfloat8_b) for i in range(C.P_N_FULL)]
        self.v_caches = [scratch(f"gp/vc_{i}", [rows, 512], ttnn.bfloat8_b) for i in range(C.P_N_FULL)]


class G05PrefixProgram:
    """Persistent ``G05_PREFIX`` stage for one compiled prompt bucket (``PT in {6, 7, 8}``)."""

    def __init__(
        self,
        device,
        shared: G05PrefixWeightsOnDevice,
        preset: C.G05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.p_len = preset.prefix_len
        assert self.pt <= 8, f"G05PrefixProgram requires PT <= 8, got {self.pt}"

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

    def _common_args(self, vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(vis_out),
            addr(state_tile),
            addr(tok_src),
            addr(sh.embed),
            addr(mask_2d),
            addr(gdn_mask),
            addr(cos_p),
            addr(sin_p),
            addr(sh.consts),
            addr(sh.prop_h),
            addr(sh.prop_n),
            addr(sh.prop_out),
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.q_raw),
            addr(sh.k_raw),
            addr(sh.v_raw),
            addr(sh.z_v),
            addr(sh.ab_raw),
            addr(sh.gdn_q),
            addr(sh.gdn_k),
            addr(sh.gdn_v),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(sh.bprop1),
            addr(sh.bprop2),
            addr(sh.qknorm),
            addr(sh.convw),
            addr(sh.gdnnw),
            addr(sh.gdnsc),
            addr(sh.wprop1),
            addr(sh.wprop2),
            *[addr(t) for t in sh.wl],
            *[addr(t) for t in sh.k_caches],
            *[addr(t) for t in sh.v_caches],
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
            cbd(12 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W8, bfp8, T8),
            cbd(T8, CB_IN08, bfp8, T8),
            cbd(T8, CB_O8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_Q, CB_KV, CB_MSK, CB_G_IN, CB_O16, CB_SS, CB_M):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (
            CB_S32,
            CB_X32,
            CB_R,
            CB_O32,
            CB_PL,
            CB_SCR,
            CB_IR,
            CB_G_F0,
            CB_G_F1,
            CB_G_F2,
            CB_G_F3,
            CB_G_F4,
            CB_G_F5,
            CB_G_L,
            CB_G_U0,
        ):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.p_len,
            f32_bits(C.P_RMS_EPS),
            f32_bits(C.PROPRIO_LN_EPS),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PL, CB_G_U0):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        kver = kernel_source_digest([KDIR / "g05_common.hpp", KDIR / "gp_defs.hpp", *GP_KERNELS.values()])
        defines = [
            ("G05_NCOL", str(self.ncol)),
            ("G05_MM_FID", str(self.preset.mm_fidelity)),
            ("G05_ATT_FID", str(self.preset.att_fidelity)),
            ("G05_KVER", f"0x{kver[:8]}"),
        ]
        if os.environ.get("G05_PROF_GP") == "1":
            defines.append(("G05_PROF_GP", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=GP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GP_KERNELS["trisc"],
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

    def io_tensors(self, vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            vis_out,
            state_tile,
            tok_src,
            mask_2d,
            gdn_mask,
            cos_p,
            sin_p,
            sh.embed,
            sh.consts,
            sh.prop_h,
            sh.prop_n,
            sh.prop_out,
            sh.x_v,
            sh.xn_v,
            sh.q_raw,
            sh.k_raw,
            sh.v_raw,
            sh.z_v,
            sh.ab_raw,
            sh.gdn_q,
            sh.gdn_k,
            sh.gdn_v,
            sh.q_v,
            sh.ctx_v,
            sh.h_v,
            sh.bprop1,
            sh.bprop2,
            sh.qknorm,
            sh.convw,
            sh.gdnnw,
            sh.gdnsc,
            sh.wprop1,
            sh.wprop2,
            *sh.wl,
            *sh.k_caches,
            *sh.v_caches,
        ]

    def run(self, vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p),
            self.program(vis_out, state_tile, tok_src, mask_2d, gdn_mask, cos_p, sin_p),
        )
