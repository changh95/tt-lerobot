"""Stage 2 (``XVLA_PREFIX``) host driver: 12L Post-LN BART Encoder + Fused VLM/Aux Projections."""

from __future__ import annotations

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
from .action_program import make_transformer_constants
from .weights import XVLAFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
XP_KERNELS = {r: str(KDIR / f"xp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match xp_defs.hpp
CB_W8, CB_W16, CB_IN0, CB_CTX8, CB_AUX16 = 0, 1, 2, 3, 4
CB_XRES, CB_MR, CB_MSK, CB_CONST, CB_SYNC, CB_ARENA = 5, 6, 7, 8, 9, 10
CB_SUM, CB_STO, CB_XS, CB_IN16, CB_Q, CB_KV = 11, 12, 13, 14, 15, 16
CB_SS, CB_M, CB_CTXO, CB_H, CB_HG, CB_DP, CB_RED, CB_OUT16 = 17, 18, 19, 20, 21, 22, 23, 24

PAGE_TILES = 8
W8_PAGES = 12
W16_PAGES = 4
ARENA_BYTES = 3 * 69_632  # 208,896 B
SYNC_BYTES = 2048
T8, T16, T32 = 1088, 2048, 4096

R_MLP = 1 << 0
R_ROWLEAD = 1 << 1
R_OWN = 1 << 2
R_Q0 = 1 << 3
R_K = 1 << 4
R_V = 1 << 5
R_PHUB = 1 << 6
R_HSTAT = 1 << 7
R_H1 = 1 << 8
R_H0 = 1 << 9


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


class XVLAPrefixWeightsOnDevice:
    """Shared 8-bank perfectly-balanced bfp8/bf16 weights for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: XVLAFoldedWeights,
        registry: PersistentBufferRegistry,
        *,
        num_cameras: int = 2,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.ncol = int(ncol)
        self.naux = int(num_cameras) - 1
        dram = ttnn.DRAM_MEMORY_CONFIG

        g_emb = row_bcast_tiles(weights.bart_ln_emb_g)
        b_emb = row_bcast_tiles(weights.bart_ln_emb_b)
        wt_vlm = w_tiles(weights.vlm_proj_w)
        b_vlm = row_bcast_tiles(weights.vlm_proj_b)
        wt_aux = w_tiles(weights.aux_proj_w)
        b_aux = row_bcast_tiles(weights.aux_proj_b)

        wt_layers = []
        for lay in weights.bart_layers:
            wt_layers.append((
                w_tiles(lay.w_qkv), row_bcast_tiles(lay.b_qkv),
                w_tiles(lay.w_o), row_bcast_tiles(lay.b_o),
                row_bcast_tiles(lay.sa_ln_g), row_bcast_tiles(lay.sa_ln_b),
                w_tiles(lay.w_fc1), row_bcast_tiles(lay.b_fc1),
                w_tiles(lay.w_fc2), row_bcast_tiles(lay.b_fc2),
                row_bcast_tiles(lay.fin_ln_g), row_bcast_tiles(lay.fin_ln_b),
            ))

        bank_w8: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_w16: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_w8_p = [0] * N_DRAM_BANKS
        bank_w16_p = [0] * N_DRAM_BANKS
        self.core_plan: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}
        z1 = torch.zeros(1, TILE, TILE, dtype=torch.float32)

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
                own_n = (y * 8 + x) if (role & R_OWN) else 0

                # Prologue layernorm_embedding [g, b] on R_OWN (2 tiles -> even!)
                if role & R_OWN:
                    w16_chunks.append(g_emb[own_n : own_n + 1])
                    w16_chunks.append(b_emb[own_n : own_n + 1])

                for (wt_qkv, b_qkv, wt_o, b_o, sa_g, sa_b, wt_fc1, b_fc1, wt_fc2, b_fc2, fin_g, fin_b) in wt_layers:
                    if role & (R_Q0 | R_K | R_V):
                        if role & R_Q0:
                            qkv_c0 = 2 * (y * 8 + x)
                        elif role & R_K:
                            qkv_c0 = C.BART_DT + 2 * ((y - 2) * 8 + x)
                        else:
                            qkv_c0 = 2 * C.BART_DT + 2 * ((y - 4) * 8 + x)
                        item = torch.empty(2 * C.BART_DT, TILE, TILE, dtype=torch.float32)
                        item[0::2] = wt_qkv[:, qkv_c0]
                        item[1::2] = wt_qkv[:, qkv_c0 + 1]
                        w8_chunks.append(item)
                        w16_chunks.append(b_qkv[qkv_c0 : qkv_c0 + 2])

                    if role & R_OWN:
                        w8_chunks.append(wt_o[:, own_n].contiguous())
                        w16_chunks.append(b_o[own_n : own_n + 1])
                        w16_chunks.append(z1)
                        w16_chunks.append(sa_g[own_n : own_n + 1])
                        w16_chunks.append(sa_b[own_n : own_n + 1])

                    fc1_item = torch.empty(2 * C.BART_DT, TILE, TILE, dtype=torch.float32)
                    fc1_item[0::2] = wt_fc1[:, 2 * p]
                    fc1_item[1::2] = wt_fc1[:, 2 * p + 1]
                    w8_chunks.append(fc1_item)
                    w16_chunks.append(b_fc1[2 * p : 2 * p + 2])

                    k0 = kg * 16
                    for pair in range(2):
                        c0 = ng * 4 + pair * 2
                        fc2_item = torch.empty(32, TILE, TILE, dtype=torch.float32)
                        fc2_item[0::2] = wt_fc2[k0 : k0 + 16, c0]
                        fc2_item[1::2] = wt_fc2[k0 : k0 + 16, c0 + 1]
                        w8_chunks.append(fc2_item)

                    if role & R_OWN:
                        w16_chunks.append(b_fc2[own_n : own_n + 1])
                        w16_chunks.append(z1)
                        w16_chunks.append(fin_g[own_n : own_n + 1])
                        w16_chunks.append(fin_b[own_n : own_n + 1])

                # Epilogue: vlm_proj + NAUX * aux_visual_proj on R_OWN!
                if role & R_OWN:
                    w8_chunks.append(wt_vlm[:, own_n].contiguous())
                    w16_chunks.append(b_vlm[own_n : own_n + 1])
                    w16_chunks.append(z1)
                    for _ in range(self.naux):
                        w8_chunks.append(wt_aux[:, own_n].contiguous())
                        w16_chunks.append(b_aux[own_n : own_n + 1])
                        w16_chunks.append(z1)

                t8 = _pad_pages(torch.cat(w8_chunks, dim=0))
                t16 = _pad_pages(torch.cat(w16_chunks, dim=0))
                b = x  # Exact 8-bank balance!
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
        self.total_bytes = sum(bank_w8_p) * PAGE_TILES * T8 + sum(bank_w16_p) * PAGE_TILES * T16

        w8_stack = torch.stack([torch.cat(bank_w8[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        w16_stack = torch.stack([torch.cat(bank_w16[b], dim=0).to(torch.bfloat16) for b in range(N_DRAM_BANKS)], dim=0)
        self.w8_arena = registry.register("xp/w8_arena", upload_bank_striped_arena(device, w8_stack, dtype=ttnn.bfloat8_b))
        self.w16_arena = registry.register("xp/w16_arena", upload_bank_striped_arena(device, w16_stack, dtype=ttnn.bfloat16))

        bpos0 = torch.zeros(C.VIEW_T * TILE, C.BART_D, dtype=torch.float32)
        bpos0[: C.TOKENS_PER_VIEW] = weights.bart_embed_positions[C.BART_POS_OFFSET : C.BART_POS_OFFSET + C.TOKENS_PER_VIEW]
        self.bart_pos0 = registry.register(
            "xp/bart_pos0",
            ttnn.from_torch(bpos0.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = consts if consts is not None else registry.register("xp/consts", make_transformer_constants(device))


def build_spt_pos_dynamic_tensor(weights: XVLAFoldedWeights, preset: C.XVLACompiledPreset) -> torch.Tensor:
    """Build ``[(bart_mt + dyn_aux_t) * 32, 1024]`` SoftPromptedTransformer pos_emb for dynamic context rows."""
    lay = C.compute_spt_layout(preset.num_cameras, preset.num_views, preset.prompt_bucket)
    tot_t = lay["bart_mt"] + lay["dyn_aux_t"]
    out = torch.zeros(tot_t * TILE, C.SPT_D, dtype=torch.float32)
    pos = weights.spt_pos_emb
    L = preset.prompt_bucket

    # 1. vlm_img0: pos[30 : 80]
    out[0 : C.TOKENS_PER_VIEW] = pos[C.CHUNK_SIZE : C.CHUNK_SIZE + C.TOKENS_PER_VIEW]
    cur = C.VIEW_T * TILE
    # 2. vlm_txt: pos[80 : 80 + L]
    out[cur : cur + L] = pos[C.CHUNK_SIZE + C.TOKENS_PER_VIEW : C.CHUNK_SIZE + C.TOKENS_PER_VIEW + L]
    cur += lay["txt_t"] * TILE
    # 3. Dynamic aux cameras (last real aux cam also folds first folded_empty tokens!)
    p_aux = C.CHUNK_SIZE + C.TOKENS_PER_VIEW + L
    for c in range(lay["n_aux_real"]):
        n_valid = C.TOKENS_PER_VIEW + (lay["folded_empty"] if c == lay["n_aux_real"] - 1 else 0)
        out[cur : cur + n_valid] = pos[p_aux : p_aux + n_valid]
        p_aux += n_valid
        cur += C.VIEW_T * TILE
    return out


def build_x_ctx_constant_tail(weights: XVLAFoldedWeights, preset: C.XVLACompiledPreset, domain_id: int) -> torch.Tensor:
    """Build full ``[(spt_mt - 1) * 32, 1024]`` initial ``x_ctx`` with pre-populated constant empty-aux + soft_prompts."""
    lay = C.compute_spt_layout(preset.num_cameras, preset.num_views, preset.prompt_bucket)
    out = torch.zeros((lay["spt_mt"] - 1) * TILE, C.SPT_D, dtype=torch.float32)
    cur = (lay["bart_mt"] + lay["dyn_aux_t"]) * TILE
    p_rem = (
        C.CHUNK_SIZE
        + C.TOKENS_PER_VIEW
        + preset.prompt_bucket
        + lay["n_aux_real"] * C.TOKENS_PER_VIEW
        + lay["folded_empty"]
    )
    rem_empty = lay["rem_empty"]
    if rem_empty > 0:
        out[cur : cur + rem_empty] = weights.aux_proj_b[None, :] + weights.spt_pos_emb[p_rem : p_rem + rem_empty]
    out[cur + rem_empty : cur + rem_empty + C.LEN_SOFT_PROMPTS] = weights.soft_prompt_hub[int(domain_id)]
    return out


def build_text_plus_pos_tensor(weights: XVLAFoldedWeights, token_ids: List[int], prompt_bucket: int) -> torch.Tensor:
    """Host cached lookup: ``embed_tokens[ids] + bart_embed_positions[52 : 52 + L]`` padded to ``[txt_t * 32, 1024]``."""
    txt_t = (prompt_bucket + TILE - 1) // TILE
    out = torch.zeros(txt_t * TILE, C.BART_D, dtype=torch.float32)
    ids = torch.tensor(token_ids[:prompt_bucket], dtype=torch.long)
    p0 = C.BART_POS_OFFSET + C.TOKENS_PER_VIEW
    out[: len(ids)] = weights.embed_tokens[ids] + weights.bart_embed_positions[p0 : p0 + len(ids)]
    return out


class XVLAPrefixProgram:
    """Persistent Stage 2 ``ttnn.generic_op`` program for one compiled ``prompt_bucket``."""

    def __init__(self, device, shared: XVLAPrefixWeightsOnDevice, preset: C.XVLACompiledPreset) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.bt = preset.bart_mt
        self.txt_t = preset.bart_txt_t
        self.naux = preset.num_cameras - 1
        assert self.bt <= 4, f"Supported bart_mt <= 4, got {self.bt}"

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
        if role & R_Q0:
            head = y * 8 + x
        elif role & R_K:
            head = (y - 2) * 8 + x
        elif role & R_V:
            head = (y - 4) * 8 + x
        else:
            head = 0
        q0x, q0y = self._noc[(head % 8, head // 8)]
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
            role, x, y, head, own_n, kg, ng,
            q0x, q0y, kx, ky, vx, vy, phx, phy, rlx, rly,
            *row, *ox, *oy,
            bank, off8, n8_p, off16, n16_p,
        ]
        return dm_args, [role]

    def build_descriptor(self, *, img_feats, txt_emb, spt_pos_dyn, x_ctx, bart_msk):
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
            addr(img_feats), addr(txt_emb), addr(sh.bart_pos0), addr(spt_pos_dyn),
            addr(x_ctx), addr(bart_msk), addr(sh.consts), addr(sh.w8_arena), addr(sh.w16_arena),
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

        # Ensure CB_IN0 is >= max(BT*32*T8, 2*32*T16=131072, 8*BT*T32) -> 139,264 B (exact multiple of T8, T16, T32!)
        in0_bytes = max(self.bt * C.BART_DT * T8, 2 * 69_632)
        if in0_bytes % 69_632 != 0:
            in0_bytes = ((in0_bytes + 69_631) // 69_632) * 69_632
        in0_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_CTX8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_AUX16, data_format=bf16, page_size=T16),
        ]
        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=ARENA_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=CB_SUM, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STO, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_XS, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_IN16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_SS, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_CTXO, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_H, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_HG, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_DP, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_RED, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_OUT16, data_format=bf16, page_size=T16),
        ]
        cbs = [
            cbd(W8_PAGES * PAGE_TILES, CB_W8, bfp8, T8),
            cbd(W16_PAGES * PAGE_TILES, CB_W16, bf16, T16),
            ttnn.CBDescriptor(total_size=in0_bytes, core_ranges=cores, format_descriptors=in0_fds),
            cbd(2 * self.bt, CB_XRES, fp32, T32),
            cbd(2 * self.bt, CB_MR, fp32, T32),
            cbd(self.bt, CB_MSK, bf16, T16),
            cbd(9, CB_CONST, bf16, T16),
            cbd(1, CB_SYNC, bf16, SYNC_BYTES),
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
        ]

        ct = [
            self.bt, self.txt_t, self.naux, f32_bits(C.BART_LN_EPS),
            *ttnn.TensorAccessorArgs(img_feats).get_compile_time_args(),
        ]
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                dm_a, tr_a = self._core_args(x, y)
                rt[x][y] = dm_a
                rt_t[x][y] = tr_a

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_XRES, CB_MR):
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
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=XP_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=XP_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=XP_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt_t, common_runtime_args=[], defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, *, img_feats, txt_emb, spt_pos_dyn, x_ctx, bart_msk) -> None:
        import ttnn

        sh = self.shared
        io = [
            img_feats, txt_emb, sh.bart_pos0, spt_pos_dyn, x_ctx, bart_msk,
            sh.consts, sh.w8_arena, sh.w16_arena,
        ]
        ttnn.generic_op(
            io,
            self.build_descriptor(
                img_feats=img_feats, txt_emb=txt_emb, spt_pos_dyn=spt_pos_dyn, x_ctx=x_ctx, bart_msk=bart_msk
            ),
        )
