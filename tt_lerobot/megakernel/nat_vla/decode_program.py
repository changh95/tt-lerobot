"""Stage 3 (``NAT_DECODE``) host driver: 1-Column-Per-Bank persistent multi-step 16L LFM2 + 25,600-vocab lm_head."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    kernel_source_digest,
    upload_bank_striped_arena,
)
from . import config as C
from .prefix_program import NATPrefixWeightsOnDevice
from .weights import LFM2AttnLayerWeights, LFM2ConvLayerWeights, NATVLAWeights, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
ND_KERNELS = {r: str(KDIR / f"nd_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match nd_defs.hpp
T8, T16, T32 = 1088, 2048, 4096
W_RING_PAGES = 16
LM_PAGE_T = 8
WLM_RING_PAGES = 8
MAX_PT = 12
OUT_TOK_WORDS = 64
CB_SYNC_BYTES = 8192

DR_MAIN, DR_OWNER, DR_Q0, DR_Q1, DR_KV_K, DR_KV_V, DR_ROWLEAD, DR_H0, DR_H1 = (
    1, 2, 4, 8, 16, 32, 64, 128, 256
)


@dataclass(frozen=True)
class BankColumns:
    """Dynamically discovered 1-column-per-DRAM-bank logical layout (portable across all 4 Blackhole chips!)."""

    cols: Tuple[int, ...]
    col_banks: Tuple[int, ...]
    east_x: int


def discover_bank_columns(device=None) -> BankColumns:
    """Query optimal NOC_0 DRAM-bank workers dynamically (ZERO hardcoded coordinates!)."""
    if device is None:
        return BankColumns(cols=(0, 1, 2, 3, 6, 7, 8, 9), col_banks=(0, 1, 2, 3, 4, 5, 6, 7), east_x=6)
    import ttnn

    opt0 = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    west_banks = [b for b, (cx, _) in enumerate(opt0) if cx == 0]
    east_banks = [b for b, (cx, _) in enumerate(opt0) if cx > 0]
    assert len(west_banks) == 4 and len(east_banks) == 4, opt0
    east_x = opt0[east_banks[0]][0]
    assert east_x >= 4 and east_x + 3 < 10, f"Unexpected east_x={east_x} from {opt0}"
    cols = (0, 1, 2, 3, east_x, east_x + 1, east_x + 2, east_x + 3)
    col_banks = tuple(west_banks + east_banks)
    return BankColumns(cols=cols, col_banks=col_banks, east_x=east_x)


def _mlp_pairs_for_y(y: int) -> int:
    return 3 if y in (4, 5) else 2


def _mlp_pair_range(ci: int, y: int) -> Tuple[int, int]:
    """Exact global MLP pair range [p0, p0 + mp) for core (ci, y).

    Row y's 8 columns form contiguous K indices for w_down:
      row_base(y) = sum_{yy < y} (8 * mlp_pairs_for_y(yy))
      core (ci, y) owns pairs [row_base(y) + ci * mp .. row_base(y) + (ci + 1) * mp - 1]!
    """
    row_base = sum(8 * _mlp_pairs_for_y(yy) for yy in range(y))
    mp = _mlp_pairs_for_y(y)
    return row_base + ci * mp, mp


def _lm_tile_range(ci: int, y: int) -> Tuple[int, int]:
    """Exact global lm_head output tile range [t0, t0 + nt) for core (ci, y) (800 tiles total!)."""
    nt = 13 if y >= 4 else 12
    local0 = y * 12 if y < 4 else (48 + (y - 4) * 13)
    return ci * 100 + local0, nt


@dataclass
class DecCoreInfo:
    xy: Tuple[int, int]
    ci: int = 0
    y: int = 0
    role: int = 0
    owner_m: int = 0
    lm_tile0: int = 0
    lm_tiles: int = 0
    bank: int = 0
    off_conv: int = 0
    pg_conv: int = 0
    off_attn: int = 0
    pg_attn: int = 0
    off_lm: int = 0
    pg_lm: int = 0


def build_decode_roles_and_plan(
    ncol: int,
    bcols: BankColumns,
    *,
    bf16_weights: bool = False,
) -> Tuple[Dict[Tuple[int, int], DecCoreInfo], int, int, int]:
    """Build per-core roles and exact 1-column-per-bank page offsets."""
    m_fac = 2 if bf16_weights else 1
    dpage_t = 8 if bf16_weights else 16
    wtb = T16 if bf16_weights else T8

    h_x = ncol - 1
    roles = {(x, y): DecCoreInfo((x, y), y=y) for x in range(ncol) for y in range(10)}
    pos_conv = [0] * N_DRAM_BANKS
    pos_attn = [0] * N_DRAM_BANKS
    pos_lm = [0] * N_DRAM_BANKS

    for ci, x in enumerate(bcols.cols):
        b = bcols.col_banks[ci]
        for y in range(8):
            c = roles[(x, y)]
            c.ci = ci
            c.bank = b
            c.role |= DR_MAIN
            if ci == 0:
                c.role |= DR_ROWLEAD
            if y < 4:
                c.role |= DR_OWNER
                c.owner_m = ci * 4 + y
                if y == 0:
                    c.role |= DR_Q0
                elif y == 1:
                    c.role |= DR_Q1
                elif y == 2:
                    c.role |= DR_KV_K
                else:
                    c.role |= DR_KV_V
            else:
                c.owner_m = ci * 4 + (y - 4)

            c.lm_tile0, c.lm_tiles = _lm_tile_range(ci, y)
            mp = _mlp_pairs_for_y(y)
            k_down = 8 * mp  # 24 or 16
            # Pages per core in EXACT TRISC consumption order:
            #   Conv: [in_proj (y<4: 6)] + out_proj (1) + w_gu (mp*4) + w_down (k_down*4/16)
            #   Attn: [w_qkv (y<4: 4)] + out_proj (1) + w_gu (mp*4) + w_down (k_down*4/16)
            pg_in_conv = (6 if y < 4 else 0) * m_fac
            pg_in_attn = (4 if y < 4 else 0) * m_fac
            pg_o = 1 * m_fac
            pg_gu = (4 * mp) * m_fac
            pg_down = ((k_down * 4) // 16) * m_fac

            c.pg_conv = pg_in_conv + pg_o + pg_gu + pg_down
            c.pg_attn = pg_in_attn + pg_o + pg_gu + pg_down
            c.pg_lm = c.lm_tiles * 4  # each tile K=32 = 4 bf16 pages of 8 tiles

            c.off_conv = pos_conv[b] * wtb
            pos_conv[b] += c.pg_conv * dpage_t
            c.off_attn = pos_attn[b] * wtb
            pos_attn[b] += c.pg_attn * dpage_t
            c.off_lm = pos_lm[b] * T16
            pos_lm[b] += c.pg_lm * LM_PAGE_T

    roles[(h_x, 9)].role |= DR_H0
    roles[(h_x, 8)].role |= DR_H1

    assert len(set(pos_conv)) == 1 and pos_conv[0] == 2240, pos_conv
    assert len(set(pos_attn)) == 1 and pos_attn[0] == 2112, pos_attn
    assert len(set(pos_lm)) == 1 and pos_lm[0] == 3200, pos_lm
    return roles, pos_conv[0], pos_attn[0], pos_lm[0]


def _pack_interleaved(wt_k_ct: torch.Tensor, ct: int, dpage_t: int) -> torch.Tensor:
    """Pack ``[K, ct, 32, 32]`` into ``[K * ct, 32, 32]`` ordered in DPAGE_T pages with ct-interleaved cols."""
    k, c, h, w = wt_k_ct.shape
    assert c == ct and (k * ct) % dpage_t == 0
    return wt_k_ct.reshape(k * ct, h, w).contiguous()


def build_decode_layer_arena(
    lay: LFM2ConvLayerWeights | LFM2AttnLayerWeights,
    bcols: BankColumns,
    *,
    bf16_weights: bool = False,
) -> torch.Tensor:
    """Pack one LFM2 layer into exact 1-column-per-bank ``[8, T_bank, 32, 32]`` arena."""
    dtype = torch.bfloat16 if bf16_weights else torch.float32
    dpage_t = 8 if bf16_weights else 16
    is_conv = isinstance(lay, LFM2ConvLayerWeights)

    wt_in = w_tiles(lay.w_in_proj.to(dtype)) if is_conv else w_tiles(lay.w_qkv.to(dtype))
    wt_o = w_tiles(lay.w_out_proj.to(dtype))    # [32, 32, 32, 32]
    wt_gu = w_tiles(lay.w_gu.to(dtype))         # [32, 288, 32, 32] ([up(144) | gate(144)])
    wt_dn = w_tiles(lay.w_down.to(dtype))       # [144, 32, 32, 32]

    bank_streams: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for ci in range(8):
        b = bcols.col_banks[ci]
        for y in range(8):
            chunks: List[torch.Tensor] = []
            # 1. Operator input proj on y = 0..3
            if y < 4:
                if is_conv:
                    m = ci * 4 + y
                    # 3 sequential ct=1 tiles: B[m], C[m], X[m]
                    chunks.append(wt_in[:, m].contiguous())
                    chunks.append(wt_in[:, C.P_D + m].contiguous())
                    chunks.append(wt_in[:, 2 * C.P_D + m].contiguous())
                else:
                    # y=0: Q head 2*ci; y=1: Q head 2*ci+1; y=2: K head ci; y=3: V head ci (ct=2!)
                    if y == 0:
                        c0 = (2 * ci) * 2
                    elif y == 1:
                        c0 = (2 * ci + 1) * 2
                    elif y == 2:
                        c0 = C.P_NQ + ci * 2
                    else:
                        c0 = C.P_NQ + C.P_NKV + ci * 2
                    chunks.append(_pack_interleaved(wt_in[:, c0 : c0 + 2], 2, dpage_t))

            # 2. out_proj (y=0..3: K=0..15 for owner ci*4+y; y=4..7: K=16..31 for owner ci*4+(y-4))
            om = ci * 4 + (y if y < 4 else (y - 4))
            k0_o = 0 if y < 4 else 16
            chunks.append(wt_o[k0_o : k0_o + 16, om].contiguous())

            # 3. w_gu (mp pairs, each ct=2: [up_p, gate_p])
            p0, mp = _mlp_pair_range(ci, y)
            for j in range(mp):
                p = p0 + j
                pair_wt = torch.stack([wt_gu[:, p], wt_gu[:, C.P_I + p]], dim=1)  # [32, 2, 32, 32]
                chunks.append(_pack_interleaved(pair_wt, 2, dpage_t))

            # 4. w_down (K = row y's 8*mp tiles -> 4 owner cols ci*4..ci*4+3, ct=4!)
            row_k0 = sum(8 * _mlp_pairs_for_y(yy) for yy in range(y))
            row_k = 8 * mp
            dn_wt = wt_dn[row_k0 : row_k0 + row_k, ci * 4 : ci * 4 + 4]  # [row_k, 4, 32, 32]
            chunks.append(_pack_interleaved(dn_wt, 4, dpage_t))

            bank_streams[b].append(torch.cat(chunks, dim=0))

    return torch.stack([torch.cat(bank_streams[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def build_lm_head_arena(weights: NATVLAWeights, bcols: BankColumns) -> torch.Tensor:
    """Pack ``w_lm_head [1024, 25600]`` into exact 1-column-per-bank ``[8, 3200, 32, 32]`` bf16 arena."""
    wt = w_tiles(weights.w_lm_head.to(torch.bfloat16))  # [32, 800, 32, 32]
    bank_streams: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for ci in range(8):
        b = bcols.col_banks[ci]
        for y in range(8):
            t0, nt = _lm_tile_range(ci, y)
            # For each output tile t in [t0..t0+nt-1], emit all 32 K-tiles (4 pages of 8 tiles)
            chunks = [wt[:, t0 + i].contiguous() for i in range(nt)]
            bank_streams[b].append(torch.cat(chunks, dim=0))
    return torch.stack([torch.cat(bank_streams[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


class NATDecodeTensors:
    """Fixed-address DRAM tensors for Stage 3 (``NAT_DECODE``), registered in ``PersistentBufferRegistry``."""

    def __init__(
        self,
        device,
        weights: NATVLAWeights,
        registry: PersistentBufferRegistry,
        *,
        bcols: Optional[BankColumns] = None,
        bf16_weights: bool = True,
        max_pos: int = 512,
    ) -> None:
        import ttnn

        self.device = device
        self.bcols = bcols if bcols is not None else discover_bank_columns(device)
        self.bf16_weights = bool(bf16_weights)
        dram = ttnn.DRAM_MEMORY_CONFIG
        w_dtype = ttnn.bfloat16 if self.bf16_weights else ttnn.bfloat8_b

        self.w_layers: List = []
        for l, lay in enumerate(weights.lfm2_layers):
            a = build_decode_layer_arena(lay, self.bcols, bf16_weights=self.bf16_weights)
            self.w_layers.append(
                registry.register(f"nd/w_{l}", upload_bank_striped_arena(device, a, dtype=w_dtype))
            )
            del a

        a_lm = build_lm_head_arena(weights, self.bcols)
        self.w_lm = registry.register("nd/w_lm", upload_bank_striped_arena(device, a_lm, dtype=ttnn.bfloat16))
        del a_lm

        self.action_embed = registry.register(
            "nd/act_emb",
            ttnn.from_torch(
                weights.action_embed.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.rope = registry.register(
            "nd/rope",
            ttnn.from_torch(
                C.build_decode_rope_table(max_pos=max_pos),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.cmask = registry.register(
            "nd/cmask",
            ttnn.from_torch(
                C.build_decode_causal_row_masks(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.out_tokens = registry.register(
            "nd/out_tokens",
            ttnn.from_torch(
                torch.zeros(1, OUT_TOK_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

    def all(self) -> List:
        return list(self.w_layers) + [self.w_lm, self.action_embed, self.rope, self.cmask, self.out_tokens]


class NATDecodeProgram:
    """Persistent 1-column-per-bank multi-step 16L LFM2 + 25,600-vocab ``lm_head`` ``ttnn.generic_op``."""

    def __init__(
        self,
        device,
        dec_tensors: NATDecodeTensors,
        prefix_shared: NATPrefixWeightsOnDevice,
        *,
        ncol: int = 11,
        mm_fidelity: int = 3,
        att_fidelity: int = 3,
    ) -> None:
        import ttnn

        self.device = device
        self.dt = dec_tensors
        self.psh = prefix_shared
        self.bcols = dec_tensors.bcols
        self.ncol = int(ncol)
        self.mm_fidelity = int(mm_fidelity)
        self.att_fidelity = int(att_fidelity)
        self.bf16_weights = dec_tensors.bf16_weights

        self.roles, self.tiles_conv, self.tiles_attn, self.tiles_lm = build_decode_roles_and_plan(
            self.ncol, self.bcols, bf16_weights=self.bf16_weights
        )
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        r = self.roles[(x, y)]
        row0 = self._noc[(self.bcols.cols[0], y)]
        me = self._noc[(x, y)]
        return [
            r.ci,
            y,
            r.role,
            r.owner_m,
            r.lm_tile0,
            r.lm_tiles,
            r.bank,
            r.off_conv,
            r.pg_conv,
            r.off_attn,
            r.pg_attn,
            r.off_lm,
            r.pg_lm,
            row0[0],
            row0[1],
            me[0],
            me[1],
            *[self._noc[(x, yy)][1] for yy in range(8)],
        ]

    def _common_args(self, ctrl_buf, vmask) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        h_x = self.ncol - 1
        ex = self.bcols.east_x
        rw = self._rect((0, 0), (3, 0))
        re_ = self._rect((ex, 0), (ex + 3, 0))
        return [
            *self._rect((0, 0), (self.ncol - 1, 9)),
            *self._rect((0, 0), (3, 3)),
            *self._rect((ex, 0), (ex + 3, 3)),
            *self._rect((0, 0), (3, 7)),
            *self._rect((ex, 0), (ex + 3, 7)),
            rw[0], rw[2],
            re_[0], re_[2],
            *self._noc[(h_x, 9)],
            *self._noc[(h_x, 8)],
            addr(ctrl_buf),
            addr(self.dt.action_embed),
            addr(self.dt.rope),
            addr(vmask),
            addr(self.dt.cmask),
            addr(self.psh.consts),
            addr(self.psh.out_hidden),
            addr(self.psh.conv_state),
            addr(self.psh.normw),
            addr(self.psh.convw),
            addr(self.psh.qknorm),
            addr(self.dt.w_lm),
            addr(self.dt.out_tokens),
            *[addr(t) for t in self.dt.w_layers],
            *[addr(t) for t in self.psh.k_caches],
            *[addr(t) for t in self.psh.v_caches],
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])

        def cbd(pages, idx, fmt, page_bytes):
            return ttnn.CBDescriptor(
                total_size=pages * page_bytes,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_bytes)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        w_fmt = bf16 if self.bf16_weights else bfp8
        w_tb = T16 if self.bf16_weights else T8
        dpage_t = 8 if self.bf16_weights else 16

        return [
            cbd(32, 0, bf16, T16),                       # CB_IN0
            cbd(24, 1, bf16, T16),                       # CB_HG
            cbd(W_RING_PAGES * dpage_t, 2, w_fmt, w_tb), # CB_W
            cbd(WLM_RING_PAGES * LM_PAGE_T, 3, bf16, T16),  # CB_WLM
            cbd(4, 4, bf16, T16),                        # CB_ROPE
            cbd(33, 5, bf16, T16),                       # CB_GAMMA
            cbd(10, 6, bf16, T16),                       # CB_CW
            cbd(2, 7, bf16, T16),                        # CB_CS_IN
            cbd(12, 8, bf16, T16),                       # CB_QKN
            cbd(2 * MAX_PT * 2, 9, bf16, T16),           # CB_PRE_KV (48)
            cbd(4, 10, bf16, T16),                       # CB_DEC_KV
            cbd(MAX_PT + 1, 11, bf16, T16),              # CB_MSK (13)
            cbd(1, 12, bf16, T16),                       # CB_EMB
            cbd(1, 13, bf16, T16),                       # CB_ROUT
            cbd(8, 14, fp32, T32),                       # CB_RED
            cbd(32, 15, fp32, T32),                      # CB_H0_SQ
            cbd(4, 16, bf16, T16),                       # CB_O16
            cbd(4, 17, fp32, T32),                       # CB_O32
            cbd(1, 18, bf16, T16),                       # CB_CS_OUT
            cbd(1, 19, bf16, T16),                       # CB_H0_R
            cbd(2, 20, fp32, T32),                       # CB_XRES
            cbd(2, 21, bf16, T16),                       # CB_Q
            cbd(2, 22, fp32, T32),                       # CB_IR
            cbd(8, 23, bf16, T16),                       # CB_SS
            cbd(2, 24, bf16, T16),                       # CB_M
            cbd(2, 25, fp32, T32),                       # CB_PL
            cbd(2, 26, fp32, T32),                       # CB_OP
            cbd(3, 27, bf16, T16),                       # CB_CONST
            cbd(1, 28, bf16, CB_SYNC_BYTES),             # CB_SYNC
            cbd(1, 29, bf16, 20 * T16),                  # CB_STATE (40 KB BRISC-private)
        ]

    def program(self, ctrl_buf, vmask):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            f32_bits(C.P_RMS_EPS),
            *ttnn.TensorAccessorArgs(self.psh.x_v).get_compile_time_args(),
        ]
        common = self._common_args(ctrl_buf, vmask)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                a = self._core_args(x, y)
                rt[x][y] = a
                rt_t[x][y] = a[:6]  # TRISC only reads DA_CI..DA_LM_TILES

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (14, 20, 25, 26):  # CB_RED, CB_XRES, CB_PL, CB_OP
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        kver = kernel_source_digest(
            [KDIR / "nat_common.hpp", KDIR / "nd_defs.hpp", KDIR / "nd_dm.hpp", *ND_KERNELS.values()]
        )
        defines = [
            ("NAT_NCOL", str(self.ncol)),
            ("DEC_W_BF16", "1" if self.bf16_weights else "0"),
            ("DEC_MM_FID", str(self.mm_fidelity)),
            ("DEC_ATT_FID", str(self.att_fidelity)),
            ("NAT_KVER", f"0x{kver[:8]}"),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=ND_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=ND_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=ND_KERNELS["trisc"],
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

    def io_tensors(self, ctrl_buf, vmask) -> List:
        sh = self.psh
        return (
            self.dt.all()
            + [ctrl_buf, vmask, sh.consts, sh.out_hidden, sh.conv_state, sh.normw, sh.convw, sh.qknorm]
            + list(sh.k_caches)
            + list(sh.v_caches)
        )

    def run(self, ctrl_buf, vmask) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(ctrl_buf, vmask), self.program(ctrl_buf, vmask))
