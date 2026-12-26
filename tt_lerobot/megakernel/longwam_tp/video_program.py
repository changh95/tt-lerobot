# SPDX-License-Identifier: Apache-2.0
"""Stages 2 & 3 (``LW_CLEAN_PREFILL_TP`` & ``LW_VIDEO_IMAGINE_TP``) mesh host driver (``TP in {2, 4}``)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import TILE, f32_bits
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    SenderSpec,
    allocate_tp_epoch_counters,
    build_mesh_program,
    sender_specs_for_tp,
    setup_tp_fabric_connections,
    upload_replicated_mesh_tensor,
    upload_sharded_bank_striped_arena,
    upload_sharded_mesh_tensor,
)
from tt_lerobot.megakernel.longwam import config as C
from tt_lerobot.megakernel.longwam.mk_video.program import (
    ARENA_BYTES,
    B_ACTX,
    B_CTOK,
    B_CTX,
    B_CTXV,
    B_FNOISE,
    B_HV,
    B_KAC_ALL,
    B_KTMP,
    B_KV_ALL,
    B_KVC_ALL,
    B_QV,
    B_STATE,
    B_TBUF,
    B_TEXT,
    B_VAC_ALL,
    B_VCTX,
    B_VV_ALL,
    B_VVC_ALL,
    B_XNV,
    B_XT,
    B_XT16,
    B_XV,
    CB_ARENA,
    CB_CONST,
    CB_IN0,
    CB_IN08,
    CB_K,
    CB_M,
    CB_MF,
    CB_MR,
    CB_MSK,
    CB_O8,
    CB_O16,
    CB_O32,
    CB_OPD,
    CB_OPTAB,
    CB_PART,
    CB_PF,
    CB_Q,
    CB_R16,
    CB_S16,
    CB_S32,
    CB_SC,
    CB_STAT,
    CB_SYNC,
    CB_V,
    CB_W8,
    CB_W16,
    CB_X16,
    CB_X32,
    CTRL_WORDS,
    MF_EULER,
    MF_GELU,
    MF_HAS_BIAS,
    MF_IN0_BFP8,
    MF_LARGEK,
    MF_LAST_BFP8,
    MF_OUT_BFP8,
    MF_OUT_FP32,
    MF_RES_ADD,
    MF_RES_GATE,
    MF_SINGLE,
    MF_STEPMOD_GATE,
    MF_WBF16,
    MOD_STEP_STRIDE,
    NF_AFFINE,
    NF_IN_FP32,
    NF_OUT_BFP8,
    NF_RMS,
    NF_ROPE,
    NF_ROPE_FUT,
    NF_STEPMOD,
    OP_ATTN,
    OP_CAST_16_32,
    OP_CAST_32_16,
    OP_COPY_32,
    OP_COPY_CTX,
    OP_MM,
    OP_NORM,
    OPD_BYTES,
    OPTAB_BYTES,
    PIECE,
    SYNC_BYTES,
    T8,
    T16,
    T32,
    pack_pair_striped_regions,
)
from tt_lerobot.megakernel.longwam.preprocess import (
    build_clean_causal_mask_tiles,
    build_context_cross_mask_tiles,
    build_future_causal_mask_tiles,
    build_video_3d_rope_tables,
)
from tt_lerobot.megakernel.longwam.weights import LongWAMFoldedWeights, row_bcast_tiles
from .config import LongWAMTPCompiledPreset
from .vae_program import make_shared_constants_mesh
from .weights import shard_video_layer_bfp8_arena

KDIR = Path(__file__).resolve().parent / "kernels"
LV_VID_TP_KERNELS = {r: str(KDIR / f"lv_vid_tp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

MF_TP_AR = 8192
NF_TP_RMS = 128
NF_TP_RMS_QK = 256
CB_PEER = 28
CB_ARLOC = 29


class LongWAMTPVideoWeightsOnDevice:
    """Shared Stages 2 & 3 TP-sharded swizzled 8-bank bfp8 arenas, head-sharded KV caches, & epoch counters."""

    def __init__(
        self,
        mesh: Any,
        weights: LongWAMFoldedWeights,
        registry: MeshPersistentBufferRegistry,
        *,
        tp_size: int = 2,
        ncol: int = 11,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.mesh = mesh
        self.weights = weights
        self.tp_size = int(tp_size)
        self.ncol = int(ncol)
        self.d_tp = C.V_DT // self.tp_size
        self.f_tp = C.V_FT // self.tp_size
        self.h_tp = C.V_HEADS // self.tp_size
        self.rms_ng = self.d_tp // 12  # 4 (TP=2), 2 (TP=4) -> 2*rms_ng <= 8 <= NCOL (fused norm_k||norm_q!)
        self.rms_tg = 12
        assert self.rms_ng * self.rms_tg == self.d_tp and self.rms_tg % 4 == 0

        # Row-9 senders strictly disjoint from OP_NORM (lin<=103), OP_ATTN (y<=7), & HUB (ncol-1, 9)!
        sender_x0 = (self.ncol - 3) if self.tp_size == 2 else (self.ncol - 5)
        self.sender_specs: List[SenderSpec] = sender_specs_for_tp(self.tp_size, wf_y=9, x0=sender_x0)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.tp_counters = registry.register(
            "lvv_tp/counters",
            allocate_tp_epoch_counters(mesh, self.sender_specs),
            require_uniform=True,
        )

        # Per-chip vec builders (identical tile counts across all chips so VEC offsets are uniform!)
        vec_chunks_per_chip: List[List[torch.Tensor]] = [[] for _ in range(self.tp_size)]
        cur_vec = 0

        def add_vec_rep(v: torch.Tensor) -> int:
            nonlocal cur_vec
            off = cur_vec
            tiles = row_bcast_tiles(v.to(torch.bfloat16))
            for c in range(self.tp_size):
                vec_chunks_per_chip[c].append(tiles)
            cur_vec += tiles.shape[0]
            return off

        def add_vec_sharded(per_chip_vecs: List[torch.Tensor]) -> int:
            nonlocal cur_vec
            off = cur_vec
            n0 = None
            for c in range(self.tp_size):
                tiles = row_bcast_tiles(per_chip_vecs[c].to(torch.bfloat16))
                if n0 is None:
                    n0 = tiles.shape[0]
                else:
                    assert tiles.shape[0] == n0
                vec_chunks_per_chip[c].append(tiles)
            cur_vec += int(n0)
            return off

        ops: List[Tuple[int, ...]] = []

        def emit(
            kind: int, flags: int = 0, m_t: int = 0, k_t: int = 0, n_t: int = 0,
            src_buf: int = 0, dst0_buf: int = 0, dst1_buf: int = 0, dst2_buf: int = 0,
            dst0_r0: int = 0, dst1_r0: int = 0, dst2_r0: int = 0, split_nt: int = 0,
            w_arena_id: int = 0, w_off: int = 0, vec0_off: int = 0, vec1_off: int = 0,
            src_r0: int = 0, aux0: int = 0, aux1: int = 0, aux2: int = 0,
        ) -> None:
            ops.append((
                kind, flags, m_t, k_t, n_t,
                src_buf, dst0_buf, dst1_buf, dst2_buf,
                dst0_r0, dst1_r0, dst2_r0, split_nt,
                w_arena_id, w_off, vec0_off, vec1_off,
                src_r0, aux0, aux1, aux2,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ))

        # ---- Arena 30: Misc bf16 (replicated across chips) ----
        misc_specs = [
            (weights.proprio_w, 1, False),
            (weights.v_text0_w, PIECE, False),
            (weights.v_text2_w, PIECE, False),
            (weights.a_text0_w, PIECE, False),
            (weights.a_text2_w, PIECE, False),
            (weights.v_patch_w, C.V_PT, False),
            (weights.v_proj_out_w, PIECE, False),
        ]
        misc_arena, misc_offs = pack_pair_striped_regions(misc_specs, dtype=torch.bfloat16, tile_bytes=T16)
        self.w_misc = registry.register(
            "lvv_tp/w_misc",
            upload_sharded_bank_striped_arena(mesh, [misc_arena] * self.tp_size, dtype=ttnn.bfloat16),
            require_uniform=True,
        )
        del misc_arena
        self.wpatch_off = misc_offs[5]
        self.wpout_off = misc_offs[6]

        b_prop = add_vec_rep(weights.proprio_b)
        b_vt0 = add_vec_rep(weights.v_text0_b)
        b_vt2 = add_vec_rep(weights.v_text2_b)
        b_at0 = add_vec_rep(weights.a_text0_b)
        b_at2 = add_vec_rep(weights.a_text2_b)
        self.bpatch_off = add_vec_rep(weights.v_patch_b)
        self.bpout_off = add_vec_rep(weights.v_proj_out_b)

        h_tp_dim = self.d_tp * TILE
        f_tp_dim = self.f_tp * TILE

        # ---- Arena 31: 30 Video layers' Cross-Attn K|V (Column-Parallel bfp8, 2x/4x smaller!) ----
        vckv_arenas: List[torch.Tensor] = []
        vckv_offs: List[int] = []
        for c in range(self.tp_size):
            h0, h1 = c * h_tp_dim, (c + 1) * h_tp_dim
            specs = [
                (torch.cat([lay.ca_k_w[:, h0:h1], lay.ca_v_w[:, h0:h1]], dim=1), PIECE, False)
                for lay in weights.video_layers
            ]
            ar_c, offs_c = pack_pair_striped_regions(specs, dtype=torch.bfloat16, tile_bytes=T8)
            vckv_arenas.append(ar_c)
            if c == 0:
                vckv_offs = offs_c
            else:
                assert offs_c == vckv_offs
        self.w_vckv = registry.register(
            "lvv_tp/w_vckv",
            upload_sharded_bank_striped_arena(mesh, vckv_arenas, dtype=ttnn.bfloat8_b),
            require_uniform=True,
        )
        del vckv_arenas

        vckv_b_offs, vckv_nk_offs = [], []
        for lay in weights.video_layers:
            vckv_b_offs.append(
                add_vec_sharded([
                    torch.cat([lay.ca_k_b[c * h_tp_dim : (c + 1) * h_tp_dim],
                               lay.ca_v_b[c * h_tp_dim : (c + 1) * h_tp_dim]], dim=0)
                    for c in range(self.tp_size)
                ])
            )
            vckv_nk_offs.append(
                add_vec_sharded([lay.ca_norm_k_w[c * h_tp_dim : (c + 1) * h_tp_dim] for c in range(self.tp_size)])
            )

        # ---- Arena 32: 30 Action layers' Cross-Attn K|V (Column-Parallel bfp8, 2x/4x smaller!) ----
        ackv_arenas: List[torch.Tensor] = []
        ackv_offs: List[int] = []
        for c in range(self.tp_size):
            h0, h1 = c * h_tp_dim, (c + 1) * h_tp_dim
            specs = [
                (torch.cat([alay.ca_k_w[:, h0:h1], alay.ca_v_w[:, h0:h1]], dim=1), PIECE, False)
                for alay in weights.action_layers
            ]
            ar_c, offs_c = pack_pair_striped_regions(specs, dtype=torch.bfloat16, tile_bytes=T8)
            ackv_arenas.append(ar_c)
            if c == 0:
                ackv_offs = offs_c
            else:
                assert offs_c == ackv_offs
        self.w_ackv = registry.register(
            "lvv_tp/w_ackv",
            upload_sharded_bank_striped_arena(mesh, ackv_arenas, dtype=ttnn.bfloat8_b),
            require_uniform=True,
        )
        del ackv_arenas

        ackv_b_offs, ackv_nk_offs = [], []
        for alay in weights.action_layers:
            ackv_b_offs.append(
                add_vec_sharded([
                    torch.cat([alay.ca_k_b[c * h_tp_dim : (c + 1) * h_tp_dim],
                               alay.ca_v_b[c * h_tp_dim : (c + 1) * h_tp_dim]], dim=0)
                    for c in range(self.tp_size)
                ])
            )
            ackv_nk_offs.append(
                add_vec_sharded([alay.ca_norm_k_w[c * h_tp_dim : (c + 1) * h_tp_dim] for c in range(self.tp_size)])
            )

        # ---- Uniform per-layer sharded VEC block (matches IV_* in lv_vid_tp_defs.hpp!) ----
        self.vbase_img = cur_vec
        iv_stride = 7 * self.d_tp + 5 * C.V_DT + self.f_tp
        for lay in weights.video_layers:
            b0 = cur_vec
            add_vec_sharded([
                torch.cat([
                    lay.sa_q_b[c * h_tp_dim : (c + 1) * h_tp_dim],
                    lay.sa_k_b[c * h_tp_dim : (c + 1) * h_tp_dim],
                    lay.sa_v_b[c * h_tp_dim : (c + 1) * h_tp_dim],
                ], dim=0)
                for c in range(self.tp_size)
            ])
            add_vec_sharded([lay.sa_norm_q_w[c * h_tp_dim : (c + 1) * h_tp_dim] for c in range(self.tp_size)])
            add_vec_sharded([lay.sa_norm_k_w[c * h_tp_dim : (c + 1) * h_tp_dim] for c in range(self.tp_size)])
            add_vec_rep(lay.sa_o_b)
            add_vec_rep(lay.norm2_w)
            add_vec_rep(lay.norm2_b)
            add_vec_sharded([lay.ca_q_b[c * h_tp_dim : (c + 1) * h_tp_dim] for c in range(self.tp_size)])
            add_vec_sharded([lay.ca_norm_q_w[c * h_tp_dim : (c + 1) * h_tp_dim] for c in range(self.tp_size)])
            add_vec_rep(lay.ca_o_b)
            add_vec_sharded([lay.ffn0_b[c * f_tp_dim : (c + 1) * f_tp_dim] for c in range(self.tp_size)])
            add_vec_rep(lay.ffn2_b)
            assert cur_vec - b0 == iv_stride, (cur_vec - b0, iv_stride)

        clean_mod_offs: List[Tuple[int, ...]] = [
            tuple(add_vec_rep(lay.mod_t0[i]) for i in range(6)) for lay in weights.video_layers
        ]

        # ---- Stage 2 Clean Prefill TP Op Table ----
        # 1. Replicated context prep
        emit(OP_COPY_CTX, m_t=4, n_t=128, src_buf=B_TEXT, dst0_buf=B_CTX)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=1, k_t=1, n_t=128, src_buf=B_STATE, dst0_buf=B_CTX, dst0_r0=4,
             w_arena_id=30, w_off=misc_offs[0], vec0_off=b_prop)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_GELU, m_t=5, k_t=128, n_t=96, src_buf=B_CTX, dst0_buf=B_TBUF,
             w_arena_id=30, w_off=misc_offs[1], vec0_off=b_vt0)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=5, k_t=96, n_t=96, src_buf=B_TBUF, dst0_buf=B_VCTX,
             w_arena_id=30, w_off=misc_offs[2], vec0_off=b_vt2)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_GELU, m_t=5, k_t=128, n_t=32, src_buf=B_CTX, dst0_buf=B_TBUF,
             w_arena_id=30, w_off=misc_offs[3], vec0_off=b_at0)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=5, k_t=32, n_t=32, src_buf=B_TBUF, dst0_buf=B_ACTX,
             w_arena_id=30, w_off=misc_offs[4], vec0_off=b_at2)

        # 2. Precompute 30L head-sharded Video Cross-KV (60-core exact full-width NF_TP_RMS!)
        ctx_rms_ng = self.d_tp // 4  # 12 (TP=2: 60 cores!), 6 (TP=4: 30 cores!)
        for l in range(C.V_LAYERS):
            emit(OP_MM, MF_HAS_BIAS | MF_LAST_BFP8, m_t=5, k_t=96, n_t=2 * self.d_tp, src_buf=B_VCTX,
                 dst0_buf=B_TBUF, dst1_buf=B_VVC_ALL, dst0_r0=0, dst1_r0=l * 5, split_nt=self.d_tp,
                 w_arena_id=31, w_off=vckv_offs[l], vec0_off=vckv_b_offs[l])
            emit(OP_NORM, NF_RMS | NF_OUT_BFP8 | NF_TP_RMS, m_t=5, k_t=self.d_tp, n_t=self.d_tp,
                 src_buf=B_TBUF, dst0_buf=B_KVC_ALL, dst0_r0=l * 5,
                 vec0_off=vckv_nk_offs[l], aux0=ctx_rms_ng, aux1=4)

        # 3. Precompute 30L head-sharded Action Cross-KV (60-core exact full-width NF_TP_RMS!)
        for l in range(C.A_LAYERS):
            emit(OP_MM, MF_HAS_BIAS | MF_LAST_BFP8, m_t=5, k_t=32, n_t=2 * self.d_tp, src_buf=B_ACTX,
                 dst0_buf=B_TBUF, dst1_buf=B_VAC_ALL, dst0_r0=0, dst1_r0=l * 5, split_nt=self.d_tp,
                 w_arena_id=32, w_off=ackv_offs[l], vec0_off=ackv_b_offs[l])
            emit(OP_NORM, NF_RMS | NF_OUT_BFP8 | NF_TP_RMS, m_t=5, k_t=self.d_tp, n_t=self.d_tp,
                 src_buf=B_TBUF, dst0_buf=B_KAC_ALL, dst0_r0=l * 5,
                 vec0_off=ackv_nk_offs[l], aux0=ctx_rms_ng, aux1=4)

        # 4. Copy clean_tokens -> B_XV (replicated [13, 96] bf16)
        emit(OP_COPY_CTX, m_t=C.CLEAN_MT, n_t=C.V_DT, src_buf=B_CTOK, dst0_buf=B_XV)

        # ---- Arenas 0..29: 30 TP-sharded Wan2.2-5B Video DiT layers (2.31 GB/chip on TP=2!) ----
        self.w_video: List[Any] = []
        piece_o = 8 if self.tp_size == 4 else PIECE
        pb8_2, pb8_1, pb8_o = 2 * PIECE * T8, PIECE * T8, piece_o * T8
        sl_qkv = (3 * (self.d_tp // 2) * 6) // 8
        sl_o = (96 * 3) // 8
        sl_caq = (self.d_tp * 6) // 8
        sl_ff0 = ((self.f_tp // 2) * 6) // 8
        exp_loffs = [
            0,
            sl_qkv * pb8_2,
            sl_qkv * pb8_2 + sl_o * pb8_o,
            sl_qkv * pb8_2 + sl_o * pb8_o + sl_caq * pb8_1,
            sl_qkv * pb8_2 + 2 * sl_o * pb8_o + sl_caq * pb8_1,
            sl_qkv * pb8_2 + 2 * sl_o * pb8_o + sl_caq * pb8_1 + sl_ff0 * pb8_2,
        ]

        for l, lay in enumerate(weights.video_layers):
            per_chip = []
            loffs = []
            for c in range(self.tp_size):
                ar_c, offs_c = shard_video_layer_bfp8_arena(lay, c, self.tp_size)
                per_chip.append(ar_c)
                if c == 0:
                    loffs = offs_c
                    assert loffs == exp_loffs, (loffs, exp_loffs)
            self.w_video.append(
                registry.register(
                    f"lvv_tp/wv_{l}",
                    upload_sharded_bank_striped_arena(mesh, per_chip, dtype=ttnn.bfloat8_b),
                    require_uniform=True,
                )
            )
            del per_chip

            vb = self.vbase_img + l * iv_stride
            m0 = clean_mod_offs[l]
            kv_r0 = l * C.TOTAL_VIDEO_KV_MT
            vc_r0 = l * C.CONTEXT_MT

            emit(OP_NORM, NF_AFFINE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                 vec0_off=m0[0], vec1_off=m0[1], aux0=8, aux1=12)
            emit(OP_MM, MF_IN0_BFP8 | MF_HAS_BIAS | MF_LAST_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=3 * self.d_tp,
                 src_buf=B_XNV, dst0_buf=B_QV, dst1_buf=B_KTMP, dst2_buf=B_VV_ALL, dst2_r0=kv_r0, split_nt=self.d_tp,
                 w_arena_id=l, w_off=loffs[0], vec0_off=vb + 0)
            if l == C.V_LAYERS - 1:
                emit(OP_NORM, NF_RMS | NF_ROPE | NF_OUT_BFP8 | NF_TP_RMS, m_t=C.CLEAN_MT, k_t=self.d_tp, n_t=self.d_tp,
                     src_buf=B_KTMP, dst0_buf=B_KV_ALL, dst0_r0=kv_r0,
                     vec0_off=vb + 4 * self.d_tp, aux0=self.rms_ng, aux1=self.rms_tg)
                break

            # Fused parallel norm_k (B_KTMP -> B_KV_ALL bfp8, link 0) || norm_q (B_QV -> B_QV bf16, link 1)!
            emit(OP_NORM, NF_RMS | NF_ROPE | NF_OUT_BFP8 | NF_TP_RMS | NF_TP_RMS_QK,
                 m_t=C.CLEAN_MT, k_t=self.d_tp, n_t=self.d_tp,
                 src_buf=B_KTMP, dst0_buf=B_KV_ALL, dst1_buf=B_QV, dst2_buf=B_QV, dst0_r0=kv_r0,
                 vec0_off=vb + 4 * self.d_tp, vec1_off=vb + 3 * self.d_tp, aux0=self.rms_ng, aux1=self.rms_tg)
            emit(OP_ATTN, 0, m_t=C.CLEAN_MT, k_t=C.CLEAN_MT, n_t=self.d_tp, src_buf=B_QV,
                 dst0_buf=B_KV_ALL, dst1_buf=B_VV_ALL, dst2_buf=B_CTXV, dst0_r0=kv_r0, dst1_r0=kv_r0, aux0=1)
            emit(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE | MF_TP_AR,
                 m_t=C.CLEAN_MT, k_t=self.d_tp, n_t=96, src_buf=B_CTXV, dst0_buf=B_XV,
                 w_arena_id=l, w_off=loffs[1], vec0_off=vb + 5 * self.d_tp, vec1_off=m0[2])
            emit(OP_NORM, NF_AFFINE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                 vec0_off=vb + 5 * self.d_tp + 96, vec1_off=vb + 5 * self.d_tp + 192, aux0=8, aux1=12)
            emit(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS, m_t=C.CLEAN_MT, k_t=96, n_t=self.d_tp,
                 src_buf=B_XNV, dst0_buf=B_QV, w_arena_id=l, w_off=loffs[2], vec0_off=vb + 5 * self.d_tp + 288)
            emit(OP_NORM, NF_RMS | NF_TP_RMS, m_t=C.CLEAN_MT, k_t=self.d_tp, n_t=self.d_tp,
                 src_buf=B_QV, dst0_buf=B_KTMP, vec0_off=vb + 6 * self.d_tp + 288,
                 aux0=(8 if self.tp_size == 2 else self.rms_ng), aux1=(6 if self.tp_size == 2 else self.rms_tg))
            emit(OP_ATTN, 0, m_t=C.CLEAN_MT, k_t=C.CONTEXT_MT, n_t=self.d_tp, src_buf=B_KTMP,
                 dst0_buf=B_KVC_ALL, dst1_buf=B_VVC_ALL, dst2_buf=B_CTXV, dst0_r0=vc_r0, dst1_r0=vc_r0, aux0=0)
            emit(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS | MF_RES_ADD | MF_TP_AR,
                 m_t=C.CLEAN_MT, k_t=self.d_tp, n_t=96, src_buf=B_CTXV, dst0_buf=B_XV,
                 w_arena_id=l, w_off=loffs[3], vec0_off=vb + 7 * self.d_tp + 288)
            emit(OP_NORM, NF_AFFINE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                 vec0_off=m0[3], vec1_off=m0[4], aux0=8, aux1=12)
            emit(OP_MM, MF_IN0_BFP8 | MF_HAS_BIAS | MF_GELU | MF_OUT_BFP8,
                 m_t=C.CLEAN_MT, k_t=96, n_t=self.f_tp, src_buf=B_XNV, dst0_buf=B_HV,
                 w_arena_id=l, w_off=loffs[4], vec0_off=vb + 7 * self.d_tp + 384)
            emit(OP_MM, MF_LARGEK | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE | MF_TP_AR,
                 m_t=C.CLEAN_MT, k_t=self.f_tp, n_t=96, src_buf=B_HV, dst0_buf=B_XV,
                 w_arena_id=l, w_off=loffs[5], vec0_off=vb + 7 * self.d_tp + 384 + self.f_tp, vec1_off=m0[5])

        gc.collect()
        self.n_ops_clean = len(ops)
        assert self.n_ops_clean <= 560, self.n_ops_clean

        vec_shards = [
            torch.cat(vec_chunks_per_chip[c], dim=0).reshape(1, -1, TILE).to(torch.bfloat16).contiguous()
            for c in range(self.tp_size)
        ]
        self.vec = registry.register(
            "lvv_tp/vec",
            upload_sharded_mesh_tensor(mesh, vec_shards, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram),
            require_uniform=True,
        )
        del vec_shards, vec_chunks_per_chip

        self.step_mod = registry.register(
            "lvv_tp/step_mod",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([(C.MAX_IMAGINE_STEPS + 1) * MOD_STEP_STRIDE * C.V_DT * TILE, TILE]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram,
            ),
            require_uniform=True,
        )

        cos_c, sin_c, cos_f, sin_f = build_video_3d_rope_tables()

        def pack_rope(cos_t, sin_t, mt):
            ct = cos_t.reshape(mt, TILE, 2, TILE).permute(0, 2, 1, 3).reshape(mt * 2 * TILE, TILE)
            st = sin_t.reshape(mt, TILE, 2, TILE).permute(0, 2, 1, 3).reshape(mt * 2 * TILE, TILE)
            return torch.cat([ct, st], dim=0).to(torch.bfloat16).contiguous()

        def up_rep(name: str, ten: torch.Tensor, dt, lay):
            return registry.register(
                name,
                upload_replicated_mesh_tensor(mesh, ten, dtype=dt, layout=lay, memory_config=dram),
                require_uniform=True,
            )

        self.rope_clean = up_rep("lvv_tp/rope_clean", pack_rope(cos_c, sin_c, C.CLEAN_MT), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.rope_fut = up_rep("lvv_tp/rope_fut", pack_rope(cos_f, sin_f, C.FUTURE_MT), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.msk_cross = up_rep("lvv_tp/msk_cross", build_context_cross_mask_tiles().reshape(-1, TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.msk_clean = up_rep("lvv_tp/msk_clean", build_clean_causal_mask_tiles().reshape(-1, TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.msk_fut = up_rep("lvv_tp/msk_fut", build_future_causal_mask_tiles().reshape(-1, TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = up_rep("lvv_tp/optab", optab_t, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.ctrl_img = up_rep("lvv_tp/ctrl_img", torch.zeros(1, CTRL_WORDS, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.consts = consts if consts is not None else registry.register(
            "lvv_tp/consts", make_shared_constants_mesh(mesh), require_uniform=True
        )

        def sc(name: str, shape: List[int], dt):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, mesh, dram),
                require_uniform=True,
            )

        self.xt = sc("lvv_tp/xt", [C.FUTURE_MT * TILE, C.V_PATCH_DIM], ttnn.float32)
        self.xt16 = sc("lvv_tp/xt16", [C.FUTURE_MT * TILE, C.V_PATCH_DIM], ttnn.bfloat16)
        self.ctx = sc("lvv_tp/ctx", [C.CONTEXT_MT * TILE, 128 * TILE], ttnn.bfloat16)
        self.v_ctx = sc("lvv_tp/v_ctx", [C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.a_ctx = sc("lvv_tp/a_ctx", [C.CONTEXT_MT * TILE, 32 * TILE], ttnn.bfloat16)
        self.x_v = sc("lvv_tp/x_v", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.xn_v = sc("lvv_tp/xn_v", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.q_v = sc("lvv_tp/q_v", [C.CLEAN_MT * TILE, self.d_tp * TILE], ttnn.bfloat16)
        self.k_tmp = sc("lvv_tp/k_tmp", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.ctx_v = sc("lvv_tp/ctx_v", [C.CLEAN_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)
        self.h_v = sc("lvv_tp/h_v", [C.CLEAN_MT * TILE, self.f_tp * TILE], ttnn.bfloat8_b)
        self.tbuf = sc("lvv_tp/tbuf", [C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat16)

        # Head-sharded bfp8 KV caches exported Stage 2 -> Stage 3 -> Stage 4 (ZERO KV comm!)
        self.k_v_all = sc("lvv_tp/k_v_all", [C.V_LAYERS * C.TOTAL_VIDEO_KV_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)
        self.v_v_all = sc("lvv_tp/v_v_all", [C.V_LAYERS * C.TOTAL_VIDEO_KV_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)
        self.k_vc_all = sc("lvv_tp/k_vc_all", [C.V_LAYERS * C.CONTEXT_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)
        self.v_vc_all = sc("lvv_tp/v_vc_all", [C.V_LAYERS * C.CONTEXT_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)
        self.k_ac_all = sc("lvv_tp/k_ac_all", [C.A_LAYERS * C.CONTEXT_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)
        self.v_ac_all = sc("lvv_tp/v_ac_all", [C.A_LAYERS * C.CONTEXT_MT * TILE, self.d_tp * TILE], ttnn.bfloat8_b)

        self._img_sched_cache: Dict[Tuple[int, float, float], Tuple[Any, Any]] = {}
        self._loaded_img_sched: Optional[Tuple[int, float, float]] = None
        self.upload_s = time.perf_counter() - t0

    def ensure_imagine_schedule(
        self,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        imagine_sigma: float = C.DEFAULT_IMAGINE_SIGMA,
        flow_shift: float = C.DEFAULT_FLOW_SHIFT,
    ) -> None:
        import ttnn

        ns = int(imagine_steps)
        sig = round(float(imagine_sigma), 6)
        sh = round(float(flow_shift), 6)
        if not 0 <= ns <= C.MAX_IMAGINE_STEPS:
            raise ValueError(f"imagine_steps={ns} outside [0, {C.MAX_IMAGINE_STEPS}]")
        key = (ns, sig, sh)
        if self._loaded_img_sched == key:
            return
        if key not in self._img_sched_cache:
            bmod, omod, deltas = self.weights.precompute_video_imagine_mod(ns, sig, sh)
            full = torch.zeros(C.MAX_IMAGINE_STEPS + 1, MOD_STEP_STRIDE, C.V_DT, TILE, TILE, dtype=torch.bfloat16)
            for s in range(ns + 1):
                bm_s = bmod[s].to(torch.bfloat16).reshape(C.V_LAYERS * 6, C.V_DT, 1, TILE).expand(-1, -1, TILE, -1)
                full[s, : C.V_LAYERS * 6] = bm_s
                if s < ns:
                    om_s = omod[s].to(torch.bfloat16).reshape(2, C.V_DT, 1, TILE).expand(-1, -1, TILE, -1)
                    full[s, C.V_LAYERS * 6 : MOD_STEP_STRIDE] = om_s
            ht_mod = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ctrl = torch.zeros(CTRL_WORDS, dtype=torch.int64)
            ctrl[0] = ns
            for s in range(ns):
                ctrl[1 + s] = f32_bits(float(deltas[s].item()))
            ht_ctrl = ttnn.from_torch(
                ctrl.to(torch.uint32).view(torch.int32).reshape(1, CTRL_WORDS).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._img_sched_cache[key] = (ht_mod, ht_ctrl)

        ht_mod, ht_ctrl = self._img_sched_cache[key]
        ttnn.copy_host_to_device_tensor(ht_mod, self.step_mod)
        ttnn.copy_host_to_device_tensor(ht_ctrl, self.ctrl_img)
        self._loaded_img_sched = key


class LongWAMTPVideoStageProgram:
    """Persistent Stage 2 (``is_imagine=False``) or Stage 3 (``is_imagine=True``) multi-chip TP mesh program."""

    def __init__(
        self,
        mesh: Any,
        shared: LongWAMTPVideoWeightsOnDevice,
        preset: LongWAMTPCompiledPreset,
        registry: MeshPersistentBufferRegistry,
        *,
        is_imagine: bool,
        corexy: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.shared = shared
        self.preset = preset
        self.tp_size = preset.tp_size
        self.is_imagine = bool(is_imagine)
        self.ncol = preset.grid_x
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

        if corexy is not None:
            self.corexy = corexy
        else:
            xy_bytes = torch.zeros(256, dtype=torch.uint8)
            for y in range(10):
                for x in range(self.ncol):
                    lin = y * self.ncol + x
                    nx, ny = self._noc[(x, y)]
                    xy_bytes[lin] = nx
                    xy_bytes[128 + lin] = ny
            self.corexy = registry.register(
                f"lvv_tp/corexy_{int(self.is_imagine)}",
                upload_replicated_mesh_tensor(
                    mesh,
                    xy_bytes.view(torch.uint32).reshape(1, 64).contiguous(),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                require_uniform=True,
            )
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_mesh_descriptor(self, clean_tokens: Any, text_context: Any, state_norm: Any, future_noise: Any) -> Any:
        import ttnn

        sh = self.shared
        common = [
            int(clean_tokens.buffer_address()),
            int(text_context.buffer_address()),
            int(state_norm.buffer_address()),
            int(future_noise.buffer_address()),
            int(sh.xt.buffer_address()),
            int(sh.xt16.buffer_address()),
            int(sh.ctx.buffer_address()),
            int(sh.v_ctx.buffer_address()),
            int(sh.a_ctx.buffer_address()),
            int(sh.x_v.buffer_address()),
            int(sh.xn_v.buffer_address()),
            int(sh.q_v.buffer_address()),
            int(sh.k_tmp.buffer_address()),
            int(sh.ctx_v.buffer_address()),
            int(sh.h_v.buffer_address()),
            int(sh.tbuf.buffer_address()),
            int(sh.k_v_all.buffer_address()),
            int(sh.v_v_all.buffer_address()),
            int(sh.k_vc_all.buffer_address()),
            int(sh.v_vc_all.buffer_address()),
            int(sh.k_ac_all.buffer_address()),
            int(sh.v_ac_all.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.step_mod.buffer_address()),
            int(sh.rope_clean.buffer_address()),
            int(sh.rope_fut.buffer_address()),
            int(sh.msk_cross.buffer_address()),
            int(sh.msk_clean.buffer_address()),
            int(sh.msk_fut.buffer_address()),
            int(sh.consts.buffer_address()),
            int(sh.optab.buffer_address()),
            int(sh.ctrl_img.buffer_address()),
            int(self.corexy.buffer_address()),
            *[int(a.buffer_address()) for a in sh.w_video],
            int(sh.w_misc.buffer_address()),
            int(sh.w_vckv.buffer_address()),
            int(sh.w_ackv.buffer_address()),
        ]
        assert len(common) == 66, len(common)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cid in (CB_S32, CB_PART, CB_X32, CB_MR, CB_MF):
            modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PART, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_O32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MR, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MSK, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_IN08, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_R16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_PEER, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARLOC, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=ttnn.bfloat16, page_size=ARENA_BYTES),
        ]
        optab_sz = 128 if self.is_imagine else OPTAB_BYTES
        cbs = [
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
            ttnn.CBDescriptor(
                total_size=4 * T16, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_CONST, data_format=ttnn.bfloat16, page_size=T16)],
            ),
            ttnn.CBDescriptor(
                total_size=4 * OPD_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OPD, data_format=ttnn.uint32, page_size=OPD_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=SYNC_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_SYNC, data_format=ttnn.uint32, page_size=SYNC_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=optab_sz, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OPTAB, data_format=ttnn.uint32, page_size=optab_sz)],
            ),
        ]

        acc_ct = list(ttnn.TensorAccessorArgs(sh.x_v).get_compile_time_args())
        spec_by_xy = {(sp.core_x, sp.core_y): sp for sp in sh.sender_specs}
        cnt_addr = int(sh.tp_counters.buffer_address())

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        nocx = [self._noc[(xx, 0)][0] if xx < self.ncol else 0 for xx in range(12)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]

        fid_map = {2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}
        defines = [
            *list(ttnn.get_fabric_kernel_defines()),
            ("FT_STATEFUL_NONBLOCK", "1"),
            ("LW_NCOL", str(self.ncol)),
            ("LW_TP_SIZE", str(self.tp_size)),
            ("LW_IS_IMAGINE", "1" if self.is_imagine else "0"),
            ("LW_MM_FID", str(self.preset.mm_fidelity)),
            ("LW_ATT_FID", str(self.preset.att_fidelity)),
        ]
        import os
        if os.environ.get("LW_PROF", "0") == "1":
            defines.append(("LW_PROF", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor

        entries: Dict[int, Any] = {}
        for c in range(self.tp_size):
            ct = [
                sh.n_ops_clean,
                f32_bits(C.V_EPS),
                f32_bits(1.0 / float(C.V_HIDDEN)),
                sh.vbase_img,
                sh.bpatch_off,
                sh.bpout_off,
                sh.wpatch_off,
                sh.wpout_off,
                int(c),
                *acc_ct,
            ]
            rt_n = ttnn.RuntimeArgs()
            rt_b = ttnn.RuntimeArgs()
            rt_t = ttnn.RuntimeArgs()
            for x in range(self.ncol):
                wfx = self._noc[(x, 4)][0]
                wf0y = self._noc[(x, 4)][1]
                wf1y = self._noc[(x, 9)][1]
                colx = self._noc[(x, 0)][0]
                for y in range(10):
                    rowx0 = self._noc[(0, y)][0]
                    rowx1 = self._noc[(self.ncol - 1, y)][0]
                    rowy = self._noc[(x, y)][1]
                    sp = spec_by_xy.get((x, y))
                    if sp is not None:
                        psp = sh.sender_specs[sp.peer_sender_idx]
                        px, py = self._noc[(psp.core_x, psp.core_y)]
                    else:
                        px, py = 0, 0
                    ca = [
                        x, y, y * self.ncol + x,
                        wfx, wf0y, wf1y,
                        hubx, huby, colx, rowy, min(rowx0, rowx1), max(rowx0, rowx1),
                        min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                        *nocx, *nocy,
                        cnt_addr, px, py,
                    ]
                    rt_n[x][y] = list(ca)
                    rt_b[x][y] = list(ca)
                    rt_t[x][y] = [y * self.ncol + x]

            cc = ttnn.ComputeConfigDescriptor(
                math_fidelity=fid_map[self.preset.mm_fidelity],
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
                math_approx_mode=False,
            )
            cc.unpack_to_dest_mode = modes
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=LV_VID_TP_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_n, common_runtime_args=common, defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LV_VID_TP_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_b, common_runtime_args=common, defines=defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=LV_VID_TP_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                    compile_time_args=ct, runtime_args=rt_t, common_runtime_args=[], defines=defines,
                    config=cc,
                ),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
            pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            fab_map = setup_tp_fabric_connections(self.mesh, c, self.tp_size, pd, sh.sender_specs)
            for (fx, fy), fargs in fab_map.items():
                pd.kernels[1].runtime_args[fx][fy].extend(fargs)
            entries[c] = pd

        mpd = build_mesh_program(entries, self.tp_size)
        self._desc[key] = mpd
        return mpd

    def run(self, clean_tokens: Any, text_context: Any, state_norm: Any, future_noise: Any):
        import ttnn

        sh = self.shared
        io = [
            clean_tokens, text_context, state_norm, future_noise,
            sh.xt, sh.xt16, sh.ctx, sh.v_ctx, sh.a_ctx,
            sh.x_v, sh.xn_v, sh.q_v, sh.k_tmp, sh.ctx_v, sh.h_v, sh.tbuf,
            sh.k_v_all, sh.v_v_all, sh.k_vc_all, sh.v_vc_all, sh.k_ac_all, sh.v_ac_all,
            sh.vec, sh.step_mod, sh.rope_clean, sh.rope_fut,
            sh.msk_cross, sh.msk_clean, sh.msk_fut,
            sh.consts, sh.optab, sh.ctrl_img, self.corexy, sh.tp_counters,
            *sh.w_video, sh.w_misc, sh.w_vckv, sh.w_ackv,
        ]
        ttnn.generic_op(io, self.build_mesh_descriptor(clean_tokens, text_context, state_norm, future_noise))
        return sh.k_v_all, sh.v_v_all, sh.k_ac_all, sh.v_ac_all
