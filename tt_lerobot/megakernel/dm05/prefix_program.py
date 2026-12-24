"""Stage 2 (``DM05_PREFIX``) host driver v2.1: 99-core NB=9, bf16 XN_V/CTX_V, 4-feeder KV mcast, depth-8 trid."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from .weights import DM05FoldedWeights, pack_general_striped_arena, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
DP_KERNELS = {r: str(KDIR / f"dp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match dp_defs.hpp
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_S16, CB_S32, CB_O8, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5, 6, 7, 8
CB_X32, CB_XNEW, CB_SCR, CB_R, CB_Q, CB_KV8, CB_MSK, CB_SS = 9, 10, 11, 12, 13, 14, 15, 16
CB_M, CB_PL, CB_OP, CB_D, CB_SUM32, CB_HEAD = 17, 18, 19, 20, 21, 22
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_STAT = 23, 24, 25, 26, 27
OPD_BYTES = 256
SYNC_BYTES = 96 * 16
T8, T16, T32 = 1088, 2048, 4096


def _qkv4_col(q: int, t: int) -> int:
    """Balanced W_VQKV ct=4 quad layout (32 quads = 128 cols):
      cols 0..7 (q=0..23, 3 quads each): Q_c[0..3], Q_c[4..7], V_{c//2}[(c&1)*4 + 0..3]
      cols 8..10 (q=24..31, 2 quads/head): K0, K1, K2, K3 ([0..3] then [4..7])
    """
    if q < 24:
        col = q // 3
        rem = q % 3
        if rem < 2:
            return col * C.V_HD + rem * 4 + t
        vh = col // 2
        return (C.V_HQ + C.V_HKV + vh) * C.V_HD + (col & 1) * 4 + t
    kq = q - 24
    kh = kq // 2
    half = kq & 1
    return (C.V_HQ + kh) * C.V_HD + half * 4 + t


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _gu4_col(q: int, t: int) -> int:
    """Quad q -> [up(2q), gate(2q), up(2q+1), gate(2q+1)]."""
    p = 2 * q + (t >> 1)
    return p + C.V_I * (t & 1)


def _bf16_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0] >> 16)


def pack_general_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, int, Any]],
) -> torch.Tensor:
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_blocks, ct, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn)
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_blocks * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = ct * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=torch.float32)
        for p in range(np_blocks):
            cols = [col_fn(p, t) for t in range(ct)]
            for q in range(nq):
                g = p * nq + q
                b = g % N_DRAM_BANKS
                s = g // N_DRAM_BANKS
                k0 = q * piece
                k1 = k0 + piece
                for t in range(ct):
                    region[b, s, t::ct] = wt[k0:k1, cols[t]]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


class DM05PrefixWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: DM05FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        self.qkv_bf16 = os.environ.get("DM05_QKV_BF16", "0") == "1"
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "dp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        qkv_dtype = ttnn.bfloat16 if self.qkv_bf16 else ttnn.bfloat8_b
        self.wv_qkv = []
        self.wv = []
        vvec_tiles = []
        for l, lay in enumerate(weights.vlm_layers):
            a_qkv = pack_general_striped_arena([(lay.w_qkv, C.V_NQKV // 4, 4, 20, _qkv4_col)])
            self.wv_qkv.append(
                registry.register(f"dp/wvqkv_{l}", upload_bank_striped_arena(device, a_qkv, dtype=qkv_dtype))
            )
            if l < C.V_L - 1:
                a_rest = pack_general_striped_arena(
                    [
                        (lay.w_o, C.V_D // 2, 2, 16, _pair_col),
                        (lay.w_gu, C.V_I // 2, 4, 16, _gu4_col),
                        (lay.w_down, C.V_D // 2, 2, 32, _pair_col),
                    ]
                )
                self.wv.append(
                    registry.register(f"dp/wv_{l}", upload_bank_striped_arena(device, a_rest, dtype=ttnn.bfloat8_b))
                )
            vvec_tiles.append(
                torch.cat(
                    [
                        row_bcast_tiles(lay.q_norm_w_scaled),
                        row_bcast_tiles(lay.k_norm_w),
                        row_bcast_tiles(lay.post_attn_ln_w),
                        row_bcast_tiles(lay.post_mlp_ln_w),
                    ],
                    dim=0,
                )
            )

        self.vvec = registry.register(
            "dp/vvec",
            ttnn.from_torch(
                torch.cat(vvec_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("dp/consts", make_base_constants_tensor(device))
        )

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        max_mt = max(self.max_pt, ((self.max_pt + 2) // 3) * 3)
        rows = max_mt * TILE
        self.x_v = scratch("dp/x_v", [rows, C.V_HIDDEN], ttnn.float32)
        self.xn_v = scratch("dp/xn_v", [rows, C.V_HIDDEN], ttnn.bfloat16)
        self.temp_v = scratch("dp/temp_v", [rows, C.V_HIDDEN], ttnn.bfloat16)
        self.q_v = scratch("dp/q_v", [C.V_HQ * rows, C.V_HD_RAW], ttnn.bfloat16)
        self.ctx_v = scratch("dp/ctx_v", [rows, C.V_NQ * TILE], ttnn.bfloat16)
        self.h_v = scratch("dp/h_v", [rows, C.V_INTER], ttnn.bfloat8_b)

        self.k_all = scratch("dp/k_all", [C.V_L * self.max_pt * TILE, C.V_NKV * TILE], ttnn.bfloat8_b)
        self.v_all = scratch("dp/v_all", [C.V_L * self.max_pt * TILE, C.V_NKV * TILE], ttnn.bfloat8_b)


class DM05PrefixProgram:
    """Persistent ``DM05_PREFIX`` stage v2.1 for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: DM05PrefixWeightsOnDevice,
        preset: C.DM05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.nb = preset.nb_vlm
        self.rpb = preset.rpb_vlm
        self.mt = preset.mt_vlm
        self.p_tok = preset.prefix_len
        # Worst L1 op: W_VDOWN MM_R ct=2 = 937 KB at RPB=2, 1,233 KB at RPB=3
        self.arena_bytes = 983_040 if self.rpb == 2 else 1_245_184

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        wf = self._noc[(x, 9)]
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

    def _common_args(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.temp_v),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(sh.k_all),
            addr(sh.v_all),
            addr(tokens),
            addr(sh.embed),
            addr(img_rm),
            addr(mask_2d),
            addr(cos_sl),
            addr(sin_sl),
            addr(cos_fu),
            addr(sin_fu),
            addr(sh.vvec),
            addr(sh.consts),
            *[addr(t) for t in sh.wv_qkv],
            *[addr(t) for t in sh.wv],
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
        ]
        for idx in (CB_IN08, CB_W8, CB_O8, CB_KV8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_Q, CB_MSK, CB_SS, CB_M, CB_OP, CB_D, CB_HEAD):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_O32, CB_X32, CB_XNEW, CB_SCR, CB_R, CB_PL, CB_SUM32, CB_STAT):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

    def program(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            self.nb,
            self.rpb,
            self.mt,
            self.p_tok,
            f32_bits(C.V_RMS_EPS),
            f32_bits(1.0 / float(C.V_HIDDEN)),
            f32_bits(1.0 / float(C.V_HD_RAW)),
            _bf16_bits(C.V_EMB_SCALE),
            1 if self.shared.qkv_bf16 else 0,
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PL):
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
        if os.environ.get("DM05_DP_PROF") == "1":
            defines.append(("DP_PROF", "1"))
        if os.environ.get("DM05_DP_HIFI2") == "1":
            defines.append(("DP_HIFI2", "1"))
        if os.environ.get("DM05_DP_LOFI_ALL", "1") == "1":
            defines.append(("DP_LOFI_ALL", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=DP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DP_KERNELS["trisc"],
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

    def io_tensors(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu) -> List:
        sh = self.shared
        return [
            img_rm,
            tokens,
            mask_2d,
            cos_sl,
            sin_sl,
            cos_fu,
            sin_fu,
            sh.x_v,
            sh.xn_v,
            sh.temp_v,
            sh.q_v,
            sh.ctx_v,
            sh.h_v,
            sh.k_all,
            sh.v_all,
            sh.embed,
            sh.vvec,
            sh.consts,
            *sh.wv_qkv,
            *sh.wv,
        ]

    def run(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu),
            self.program(img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu),
        )
