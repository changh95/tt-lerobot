"""Stage 2 (``NAT_PREFIX``) host driver: Multimodal Embed + 16L LFM2 Hybrid Prefill (10 ShortConv + 6 FullAttn)."""

from __future__ import annotations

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
from .vision_program import make_nat_constants_tensor
from .weights import (
    LFM2AttnLayerWeights,
    LFM2ConvLayerWeights,
    NATVLAWeights,
    pack_pair_striped_arena,
    row_bcast_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
NP_KERNELS = {r: str(KDIR / f"np_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match np_defs.hpp
CB_IN0, CB_W16, CB_S16, CB_Q, CB_KV, CB_MSK, CB_X, CB_R = 0, 1, 2, 3, 4, 5, 6, 7
CB_O16, CB_O32 = 8, 9
CB_SCR, CB_IR, CB_BX, CB_SS, CB_M, CB_PL, CB_OP = 10, 11, 12, 13, 14, 15, 16
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 17, 18, 19, 20
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T16, T32 = 2048, 4096
ARENA_BYTES = 917_504  # 896 KB (fits PT <= 12 with >400 KB headroom!)


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _gu_col(p: int, t: int) -> int:
    return p + C.P_I * t  # [up(144) | gate(144)]


class NATPrefixWeightsOnDevice:
    """Shared device weight arenas, KV caches, conv_state, and scratch for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: NATVLAWeights,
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

        # Full tied token embedding table in ROW_MAJOR bf16 DRAM [91401, 1024]
        self.embed = registry.register(
            "np/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 16 LFM2 layer bf16 arenas + unfolded norm weights + compact conv_w + QK-norm weights
        self.wl = []
        normw_tiles: List[torch.Tensor] = []
        convw_tiles: List[torch.Tensor] = []
        qknorm_tiles: List[torch.Tensor] = []

        for l, lay in enumerate(weights.lfm2_layers):
            normw_tiles.append(row_bcast_tiles(lay.op_norm_w))   # 32 tiles
            normw_tiles.append(row_bcast_tiles(lay.ffn_norm_w))  # 32 tiles
            if isinstance(lay, LFM2ConvLayerWeights):
                specs = [
                    (lay.w_in_proj, C.P_CONV_IN // 2, 8, _pair_col),
                    (lay.w_out_proj, C.P_D // 2, 8, _pair_col),
                    (lay.w_gu, C.P_I, 8, _gu_col),
                    (lay.w_down, C.P_D // 2, 16, _pair_col),
                ]
                # Compact conv_w: 1 tile per channel tile d in 0..31; row 0=w[2](t), row 1=w[1](t-1), row 2=w[0](t-2)
                cw = lay.conv_w  # [3, 1024] where cw[0]=t-2, cw[1]=t-1, cw[2]=t
                for d in range(C.P_D):
                    tile = torch.zeros(TILE, TILE, dtype=torch.float32)
                    tile[0] = cw[2, d * TILE : (d + 1) * TILE]
                    tile[1] = cw[1, d * TILE : (d + 1) * TILE]
                    tile[2] = cw[0, d * TILE : (d + 1) * TILE]
                    convw_tiles.append(tile.unsqueeze(0))
            else:
                assert isinstance(lay, LFM2AttnLayerWeights)
                specs = [
                    (lay.w_qkv, C.P_FQKV // 2, 8, _pair_col),
                    (lay.w_out_proj, C.P_D // 2, 8, _pair_col),
                    (lay.w_gu, C.P_I, 8, _gu_col),
                    (lay.w_down, C.P_D // 2, 16, _pair_col),
                ]
                qknorm_tiles.append(row_bcast_tiles(lay.q_norm_scaled))  # 2 tiles
                qknorm_tiles.append(row_bcast_tiles(lay.k_norm_w))       # 2 tiles
            a = pack_pair_striped_arena(specs, dtype=torch.bfloat16, ncol=self.ncol)
            self.wl.append(registry.register(f"np/wl_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat16)))

        # Final embedding_norm.weight appended at slot 2*16 = 32
        normw_tiles.append(row_bcast_tiles(weights.embedding_norm_w))
        self.normw = up_bf16("np/normw", torch.cat(normw_tiles, dim=0).reshape(-1, TILE))
        self.convw = up_bf16("np/convw", torch.cat(convw_tiles, dim=0).reshape(-1, TILE))
        self.qknorm = up_bf16("np/qknorm", torch.cat(qknorm_tiles, dim=0).reshape(-1, TILE))
        self.consts = consts if consts is not None else registry.register("np/consts", make_nat_constants_tensor(device))

        # DRAM scratch tensors (sized for max_pt)
        rows = self.max_pt * TILE
        self.x_v = scratch("np/x_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.xn_v = scratch("np/xn_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.bcx_b = scratch("np/bcx_b", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.bcx_c = scratch("np/bcx_c", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.bcx_x = scratch("np/bcx_x", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.q_raw = scratch("np/q_raw", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.k_raw = scratch("np/k_raw", [rows, 512], ttnn.bfloat16)
        self.q_v = scratch("np/q_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.ctx_v = scratch("np/ctx_v", [rows, C.P_HIDDEN], ttnn.bfloat16)
        self.h_v = scratch("np/h_v", [rows, C.P_INTERMEDIATE], ttnn.bfloat16)
        self.prefix_out = scratch("np/prefix_out", [rows, C.P_HIDDEN], ttnn.bfloat16)

        # Persistent Stage 2 -> Stage 3 handoff buffers!
        self.out_hidden = scratch("np/out_hidden", [TILE, C.P_HIDDEN], ttnn.bfloat16)
        # conv_state: 10 conv layers x 32 channel tiles x 2 slots (row 0 = bx[L-2], row 0 = bx[L-1]) = 640 tiles!
        self.conv_state = scratch("np/conv_state", [C.P_N_CONV * C.P_D * 2 * TILE, TILE], ttnn.bfloat16)
        # 6 persistent bf16 KV caches [max_pt * 32, 512]
        self.k_caches = [scratch(f"np/kc_{i}", [rows, 512], ttnn.bfloat16) for i in range(C.P_N_FULL)]
        self.v_caches = [scratch(f"np/vc_{i}", [rows, 512], ttnn.bfloat16) for i in range(C.P_N_FULL)]


class NATPrefixProgram:
    """Persistent ``NAT_PREFIX`` stage for one compiled prompt bucket (``PT in {6, 8, 12}``)."""

    def __init__(
        self,
        device,
        shared: NATPrefixWeightsOnDevice,
        preset: C.NATVLACompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.p_len = preset.prefix_len
        assert self.pt in (6, 8, 12), f"NATPrefixProgram requires PT in {{6, 8, 12}}, got {self.pt}"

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

    def _common_args(self, vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(vis_out),
            addr(tok_src),
            addr(ctrl_buf),
            addr(sh.embed),
            addr(mask_2d),
            addr(conv_mask),
            addr(cos_p),
            addr(sin_p),
            addr(sh.consts),
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.bcx_b),
            addr(sh.bcx_c),
            addr(sh.bcx_x),
            addr(sh.q_raw),
            addr(sh.k_raw),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(sh.prefix_out),
            addr(sh.out_hidden),
            addr(sh.conv_state),
            addr(sh.normw),
            addr(sh.convw),
            addr(sh.qknorm),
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

        bf16, fp32 = ttnn.bfloat16, ttnn.float32
        cbs = [
            cbd(7 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_Q, CB_KV, CB_MSK, CB_X, CB_O16, CB_BX, CB_SS, CB_M):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_R, CB_O32, CB_SCR, CB_IR, CB_PL, CB_OP):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.p_len,
            f32_bits(C.P_RMS_EPS),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_PL, CB_OP):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        kver = kernel_source_digest([KDIR / "nat_common.hpp", KDIR / "np_defs.hpp", *NP_KERNELS.values()])
        defines = [
            ("NAT_NCOL", str(self.ncol)),
            ("NAT_MM_FID", str(self.preset.mm_fidelity)),
            ("NAT_ATT_FID", str(self.preset.att_fidelity)),
            ("NAT_KVER", f"0x{kver[:8]}"),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=NP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=NP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=NP_KERNELS["trisc"],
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

    def io_tensors(self, vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            vis_out,
            tok_src,
            ctrl_buf,
            mask_2d,
            conv_mask,
            cos_p,
            sin_p,
            sh.embed,
            sh.consts,
            sh.x_v,
            sh.xn_v,
            sh.bcx_b,
            sh.bcx_c,
            sh.bcx_x,
            sh.q_raw,
            sh.k_raw,
            sh.q_v,
            sh.ctx_v,
            sh.h_v,
            sh.prefix_out,
            sh.out_hidden,
            sh.conv_state,
            sh.normw,
            sh.convw,
            sh.qknorm,
            *sh.wl,
            *sh.k_caches,
            *sh.v_caches,
        ]

    def run(self, vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p),
            self.program(vis_out, tok_src, ctrl_buf, mask_2d, conv_mask, cos_p, sin_p),
        )
