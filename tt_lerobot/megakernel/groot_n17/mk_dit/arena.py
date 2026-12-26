# SPDX-License-Identifier: Apache-2.0
"""Host weight packing, compact biases, and runtime AdaLN/b2_step tables for Stage 3 (GR00T_DIT)."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

from ..config import (
    ACTION_DIM_PAD,
    ACTION_HORIZON,
    DIT_HEAD_DIM,
    DIT_HEAD_DIM_PAD,
    DIT_HEADS,
    DIT_M_LOGICAL,
    DIT_M_PAD,
    DIT_TEMB_DIM,
    DIT_WIDTH,
    MAX_ACTION_DIM,
    MAX_STATE_DIM,
    PREFIX_ACTION_HEAD,
    PREFIX_DIT,
    STATE_DIM_PAD,
    TAU_DIM,
    TIMESTEP_BUCKETS,
)
from . import geometry as G

TILE = 32
N_DRAM_BANKS = 8


def tile_grid(wt: torch.Tensor) -> torch.Tensor:
    k, n = wt.shape
    return wt.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3).contiguous()


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    n = v.numel() // TILE
    return v.float().reshape(n, 1, TILE).expand(n, TILE, TILE).contiguous()


def _pad_last(t: torch.Tensor, target: int) -> torch.Tensor:
    if t.shape[-1] == target:
        return t
    return F.pad(t, (0, target - t.shape[-1]))


def _pad_first(t: torch.Tensor, target: int) -> torch.Tensor:
    if t.shape[0] == target:
        return t
    return F.pad(t, (0, 0, 0, target - t.shape[0]))


def _pad_head_out(w_out_in: torch.Tensor, b_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    extra = DIT_HEAD_DIM_PAD - DIT_HEAD_DIM
    w = F.pad(w_out_in.float().reshape(DIT_HEADS, DIT_HEAD_DIM, -1), (0, 0, 0, extra)).reshape(DIT_HEADS * DIT_HEAD_DIM_PAD, -1)
    b = F.pad(b_out.float().reshape(DIT_HEADS, DIT_HEAD_DIM), (0, extra)).reshape(DIT_HEADS * DIT_HEAD_DIM_PAD)
    return w, b


def _pad_head_in(w_out_in: torch.Tensor) -> torch.Tensor:
    extra = DIT_HEAD_DIM_PAD - DIT_HEAD_DIM
    return F.pad(w_out_in.float().reshape(-1, DIT_HEADS, DIT_HEAD_DIM), (0, extra)).reshape(-1, DIT_HEADS * DIT_HEAD_DIM_PAD)


def sinusoidal_tau_encoding(t_bucket: int, dim: int = TAU_DIM, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    log_scale = math.log(max_period) / half
    exponent = -torch.arange(half, dtype=torch.float32) * log_scale
    freqs = float(t_bucket) * torch.exp(exponent)
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=0)


def timestep_projection(t_bucket: int, dim: int = DIT_TEMB_DIM, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / (half - 1)
    emb = float(t_bucket) * torch.exp(exponent)
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=0)  # flip_sin_to_cos=True


class DiTWeightsHost:
    """Extracted fp32 DiT + encoder/decoder weights for one embodiment slot, ready to pack & update step schedules."""

    def __init__(self, weights_reader: Callable[[str], torch.Tensor], slot_reader: Callable[[str], torch.Tensor]):
        rd, sl = weights_reader, slot_reader
        ah = PREFIX_ACTION_HEAD
        dp = PREFIX_DIT
        scale = float(DIT_HEAD_DIM) ** -0.5

        # StateEncoder (embodiment W is [in, out] - NOT transposed!)
        self.se_w1 = _pad_first(sl(ah + "state_encoder.layer1.W").float(), STATE_DIM_PAD)  # [160, 1024]
        self.se_b1 = sl(ah + "state_encoder.layer1.b").float()  # [1024]
        self.se_w2 = sl(ah + "state_encoder.layer2.W").float()  # [1024, 1536]
        self.se_b2 = sl(ah + "state_encoder.layer2.b").float()  # [1536]

        # ActionEncoder
        self.ae_w1 = _pad_first(sl(ah + "action_encoder.W1.W").float(), ACTION_DIM_PAD)  # [160, 1536]
        self.ae_b1 = sl(ah + "action_encoder.W1.b").float()  # [1536]
        ae_w2 = sl(ah + "action_encoder.W2.W").float()  # [3072, 1536]
        self.ae_w2a = ae_w2[:DIT_WIDTH].contiguous()    # [1536, 1536]
        self.ae_w2b = ae_w2[DIT_WIDTH:].contiguous()    # [1536, 1536]
        self.ae_b2 = sl(ah + "action_encoder.W2.b").float()  # [1536]
        self.ae_w3 = sl(ah + "action_encoder.W3.W").float()  # [1536, 1536]
        self.ae_b3 = sl(ah + "action_encoder.W3.b").float()  # [1536]

        # Position embedding [40, 1536] placed at rows 1..40 of [64, 1536]
        pe = rd(ah + "position_embedding.weight").float()[:ACTION_HORIZON]
        self.pos_emb = torch.zeros(DIT_M_PAD, DIT_WIDTH, dtype=torch.float32)
        self.pos_emb[1 : 1 + ACTION_HORIZON] = pe

        # Timestep encoder + AdaLN projections (kept on host for dynamic num_steps = 1..16!)
        self.te_w1 = rd(dp + "timestep_encoder.timestep_embedder.linear_1.weight").float()
        self.te_b1 = rd(dp + "timestep_encoder.timestep_embedder.linear_1.bias").float()
        self.te_w2 = rd(dp + "timestep_encoder.timestep_embedder.linear_2.weight").float()
        self.te_b2 = rd(dp + "timestep_encoder.timestep_embedder.linear_2.bias").float()
        self.po1_w = rd(dp + "proj_out_1.weight").float()
        self.po1_b = rd(dp + "proj_out_1.bias").float()
        self.po2_w = rd(dp + "proj_out_2.weight").float()  # [1024, 1536]
        self.po2_b = rd(dp + "proj_out_2.bias").float()    # [1024]

        # ActionDecoder
        self.dec_w1 = sl(ah + "action_decoder.layer1.W").float()  # [1024, 1024]
        self.dec_b1 = sl(ah + "action_decoder.layer1.b").float()  # [1024]
        self.dec_w2 = _pad_last(sl(ah + "action_decoder.layer2.W").float(), ACTION_DIM_PAD)  # [1024, 160]
        self.dec_b2 = _pad_last(sl(ah + "action_decoder.layer2.b").float(), ACTION_DIM_PAD)  # [160]

        # 32 AlternateVLDiT blocks (scale 48^-0.5 folded into to_q!)
        self.blocks: List[Dict[str, torch.Tensor]] = []
        for l in range(G.N_BLOCKS):
            p = f"{dp}transformer_blocks.{l}."
            wq, bq = _pad_head_out(rd(p + "attn1.to_q.weight") * scale, rd(p + "attn1.to_q.bias") * scale)
            wo = _pad_head_in(rd(p + "attn1.to_out.0.weight"))
            bo = rd(p + "attn1.to_out.0.bias").float()
            entry: Dict[str, torch.Tensor] = {
                "ada_w": rd(p + "norm1.linear.weight").float(),
                "ada_b": rd(p + "norm1.linear.bias").float(),
                "wq": wq,
                "bq": bq,
                "wo": wo,
                "bo": bo,
                "ff1_w": rd(p + "ff.net.0.proj.weight").float(),
                "ff1_b": rd(p + "ff.net.0.proj.bias").float(),
                "ff2_w": rd(p + "ff.net.2.weight").float(),
                "ff2_b": rd(p + "ff.net.2.bias").float(),
            }
            if (l & 1) == 1:
                wk, bk = _pad_head_out(rd(p + "attn1.to_k.weight"), rd(p + "attn1.to_k.bias"))
                wv, bv = _pad_head_out(rd(p + "attn1.to_v.weight"), rd(p + "attn1.to_v.bias"))
                entry["wk"], entry["bk"] = wk, bk
                entry["wv"], entry["bv"] = wv, bv
            self.blocks.append(entry)

    def build_w8_arena(self) -> Tuple[torch.Tensor, Dict[int, Tuple[int, int, int]]]:
        """Build 100.000% 8-bank balanced per-worker continuous bfp8 weight stream ``[8, T_bank, 32, 32]``."""
        bf = torch.bfloat16
        t_ae_w2a = tile_grid(self.ae_w2a.to(bf))  # [48, 48]
        t_ae_w3 = tile_grid(self.ae_w3.to(bf))    # [48, 48]
        t_po2 = tile_grid(self.po2_w.t().to(bf))  # [48, 32]
        t_dec1 = tile_grid(self.dec_w1.to(bf))    # [32, 32]

        blk_tiles = []
        for l, b in enumerate(self.blocks):
            d = {
                "wq": tile_grid(b["wq"].t().to(bf)),        # [48, 64]
                "wo": tile_grid(b["wo"].t().to(bf)),        # [64, 48]
                "ff1": tile_grid(b["ff1_w"].t().to(bf)),    # [48, 192]
                "ff2": tile_grid(b["ff2_w"].t().to(bf)),    # [192, 48]
            }
            if (l & 1) == 1:
                d["wk"] = tile_grid(b["wk"].t().to(bf))
                d["wv"] = tile_grid(b["wv"].t().to(bf))
            blk_tiles.append(d)

        bank_streams: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        bank_pages = [0] * N_DRAM_BANKS
        core_plan: Dict[int, Tuple[int, int, int]] = {}

        for wid in range(96):
            chunks: List[torch.Tensor] = []
            if wid < 48:
                chunks.append(t_ae_w2a[:, wid])
                chunks.append(t_ae_w3[:, wid])
            for l, bt in enumerate(blk_tiles):
                is_even = (l & 1) == 0
                if is_even:
                    if wid < 64:
                        chunks.append(bt["wq"][:, wid])
                else:
                    if wid < 32:
                        chunks.append(bt["wq"][:, 2 * wid : 2 * wid + 2].reshape(-1, TILE, TILE))
                    elif wid < 64:
                        h = wid - 32
                        chunks.append(bt["wk"][:, 2 * h : 2 * h + 2].reshape(-1, TILE, TILE))
                    else:
                        h = wid - 64
                        chunks.append(bt["wv"][:, 2 * h : 2 * h + 2].reshape(-1, TILE, TILE))
                if wid < 48:
                    chunks.append(bt["wo"][:, wid])
                # FF1: 2 cols (ct=2, rt=2!)
                chunks.append(bt["ff1"][:, 2 * wid : 2 * wid + 2].reshape(-1, TILE, TILE))
                # FF2 K-split=2: 0..47 -> k=0..95, col=wid; 48..95 -> k=96..191, col=wid-48
                if wid < 48:
                    chunks.append(bt["ff2"][: G.F_HALF, wid])
                else:
                    chunks.append(bt["ff2"][G.F_HALF :, wid - 48])
            if wid < 32:
                chunks.append(t_po2[:, wid])
                chunks.append(t_dec1[:, wid])

            stream = torch.cat(chunks, dim=0).contiguous()
            np_step = G.worker_pages_per_step(wid)
            assert stream.shape[0] == np_step * G.PAGE_TILES, (wid, stream.shape[0], np_step * G.PAGE_TILES)
            bank = wid % N_DRAM_BANKS
            off = bank_pages[bank] * G.PAGE_TILES * G.T8
            bank_streams[bank].append(stream)
            bank_pages[bank] += np_step
            core_plan[wid] = (bank, off, np_step)

        assert len(set(bank_pages)) == 1, f"Expected exact 8-bank balance, got {bank_pages}"
        arena = torch.stack([torch.cat(bank_streams[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
        return arena, core_plan

    def build_compact_biases(self) -> torch.Tensor:
        """Compact per-worker ``[96 * BIAS_TILES * 32, 32]`` bf16 bias table in exact TRISC consumption order."""
        rows_per_worker = G.BIAS_TILES * TILE  # 192
        out = torch.zeros(96, rows_per_worker, TILE, dtype=torch.bfloat16)
        se_b1 = self.se_b1.reshape(-1, TILE).to(torch.bfloat16)
        se_b2 = self.se_b2.reshape(-1, TILE).to(torch.bfloat16)
        ae_b1 = self.ae_b1.reshape(-1, TILE).to(torch.bfloat16)
        ae_b3 = self.ae_b3.reshape(-1, TILE).to(torch.bfloat16)
        po2_b = self.po2_b.reshape(-1, TILE).to(torch.bfloat16)
        dec1_b = self.dec_b1.reshape(-1, TILE).to(torch.bfloat16)

        for wid in range(96):
            bi = 0
            if wid < 48:
                out[wid, bi] = ae_b1[wid]; bi += 1
                out[wid, bi] = ae_b3[wid]; bi += 1
                out[wid, G.BIAS_SE2] = se_b2[wid]
                if wid < 32:
                    out[wid, G.BIAS_SE1] = se_b1[wid]
            for l, b in enumerate(self.blocks):
                is_even = (l & 1) == 0
                bq = b["bq"].reshape(-1, TILE).to(torch.bfloat16)
                bo = b["bo"].reshape(-1, TILE).to(torch.bfloat16)
                bf1 = b["ff1_b"].reshape(-1, TILE).to(torch.bfloat16)
                bf2 = b["ff2_b"].reshape(-1, TILE).to(torch.bfloat16)
                if is_even:
                    if wid < 64:
                        out[wid, bi] = bq[wid]; bi += 1
                else:
                    if wid < 32:
                        out[wid, bi] = bq[2 * wid]; bi += 1
                        out[wid, bi] = bq[2 * wid + 1]; bi += 1
                    elif wid < 64:
                        bk = b["bk"].reshape(-1, TILE).to(torch.bfloat16)
                        h = wid - 32
                        out[wid, bi] = bk[2 * h]; bi += 1
                        out[wid, bi] = bk[2 * h + 1]; bi += 1
                    else:
                        bv = b["bv"].reshape(-1, TILE).to(torch.bfloat16)
                        h = wid - 64
                        out[wid, bi] = bv[2 * h]; bi += 1
                        out[wid, bi] = bv[2 * h + 1]; bi += 1
                if wid < 48:
                    out[wid, bi] = bo[wid]; bi += 1
                out[wid, bi] = bf1[2 * wid]; bi += 1
                out[wid, bi] = bf1[2 * wid + 1]; bi += 1
                if wid < 48:
                    out[wid, bi] = bf2[wid]; bi += 1
            if wid < 32:
                out[wid, bi] = po2_b[wid]; bi += 1
                out[wid, bi] = dec1_b[wid]; bi += 1
            assert bi <= G.BIAS_SE1, (wid, bi)
        return out.reshape(96 * rows_per_worker, TILE).contiguous()

    def build_adaln_compact(self, num_steps: int) -> torch.Tensor:
        """Compute compact per-Owner ``[48 * ADA_TILES * 32, 32]`` bf16 schedule for runtime ``num_steps in 1..16``.

        For each step ``s = 0..num_steps-1`` (``t_bucket = int((s / num_steps) * 1000)``):
          - ``s*67 + 0``: ``b2_step[s] = tau(t_bucket) @ W2b + b2``
          - ``s*67 + 1 + 2*l + {0, 1}``: ``(1 + scale, shift)`` from ``norm1.linear(silu(temb)).chunk(2)`` (scale FIRST!)
          - ``s*67 + 65, 66``: ``(1 + scale, shift)`` from ``proj_out_1(silu(temb)).chunk(2)`` (shift FIRST!)
        """
        if not 1 <= int(num_steps) <= G.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{G.MAX_NUM_STEPS}")
        total_rows = G.ADA_TILES * TILE  # 1088 >= 16 * 67 = 1072
        vecs = torch.zeros(total_rows, DIT_WIDTH, dtype=torch.bfloat16)
        for s in range(num_steps):
            t_bucket = int((float(s) / float(num_steps)) * TIMESTEP_BUCKETS)
            base = s * G.ADA_VECS_STEP
            # ActionEncoder W2 combined step bias
            tau = sinusoidal_tau_encoding(t_bucket)
            b2_s = tau @ self.ae_w2b + self.ae_b2
            vecs[base + 0] = b2_s.to(torch.bfloat16)
            # DiT timestep embedding
            proj = timestep_projection(t_bucket)
            temb = F.linear(F.silu(F.linear(proj, self.te_w1, self.te_b1)), self.te_w2, self.te_b2)
            st = F.silu(temb)
            for l, b in enumerate(self.blocks):
                sc, sh = F.linear(st, b["ada_w"], b["ada_b"]).chunk(2, dim=-1)  # scale FIRST!
                vecs[base + 1 + 2 * l + 0] = (1.0 + sc).to(torch.bfloat16)
                vecs[base + 1 + 2 * l + 1] = sh.to(torch.bfloat16)
            # Output head: shift FIRST!
            h_sh, h_sc = F.linear(st, self.po1_w, self.po1_b).chunk(2, dim=-1)
            vecs[base + 65] = (1.0 + h_sc).to(torch.bfloat16)
            vecs[base + 66] = h_sh.to(torch.bfloat16)
        # Reorder [total_rows, 48, 32] -> [48, total_rows, 32] -> [48 * total_rows, 32]
        return vecs.reshape(total_rows, G.D_T, TILE).permute(1, 0, 2).contiguous().reshape(G.D_T * total_rows, TILE)


def const_tiles() -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE, dtype=torch.float32)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    t[G.C_ZERO] = 0.0
    for q in range(4):
        t[G.C_L0 + q, :, q] = 1.0
        t[G.C_B0 + q, q, :] = 1.0 / float(DIT_WIDTH)
    t[G.C_ACT_R0, 1:, :] = 1.0
    t[G.C_ACT_R1, :9, :] = 1.0  # rows 32..40 = local rows 0..8 of tile r=1!
    t[G.C_ROW0, 0, :] = 1.0
    return t.reshape(G.N_CONST * TILE, TILE).to(torch.bfloat16).contiguous()


def self_attn_mask_tensor() -> torch.Tensor:
    """Constant ``[64, 64]`` bf16 DiT self-attention mask (valid keys 0..40, masked keys 41..63)."""
    m = torch.zeros(DIT_M_PAD, DIT_M_PAD, dtype=torch.float32)
    m[:, DIT_M_LOGICAL:] = -1e9
    return m.to(torch.bfloat16).contiguous()


def action_output_mask_tensor() -> torch.Tensor:
    """Constant ``[64, 160]`` bf16 Euler mask (rows 1..40, cols 0..131 = 1.0; padding = 0.0)."""
    m = torch.zeros(DIT_M_PAD, ACTION_DIM_PAD, dtype=torch.float32)
    m[1 : 1 + ACTION_HORIZON, :MAX_ACTION_DIM] = 1.0
    return m.to(torch.bfloat16).contiguous()
