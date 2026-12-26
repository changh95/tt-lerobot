# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (EXPERT) persistent ``ttnn.generic_op``: 8-bank bfp8 48-core DiT-B + folded LN2 + 64B ctrl_buf runtime N=1..16."""

from __future__ import annotations

import math
import os
import re
import struct
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import N_DRAM_BANKS, upload_bank_striped_arena

from ..config import (
    ACTION_DIM,
    CHUNK_SIZE,
    DIT_BLK_EPS,
    DIT_HEAD_DIM,
    DIT_INNER,
    DIT_LAYERS,
    DIT_OUT_EPS,
    MAX_NUM_STEPS,
    TEMB_CHANNELS,
    TIMESTEP_BUCKETS,
)
from ..mk_vision.arena import _round_bfp8
from ..preprocess import act_row_mask, dit_self_mask, state_row_mask
from ..weights import PREFIX_HEAD

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "me_defs.hpp")
KERNELS = {r: os.path.join(KDIR, f"me_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}


def _parse_defs(path: str = DEFS_PATH) -> Dict[str, int]:
    out = {}
    pat = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z0-9_]+)\s*=\s*([0-9]+)\s*;")
    with open(path) as f:
        for line in f:
            m = pat.match(line)
            if m:
                out[m.group(1)] = int(m.group(2))
    return out


G = _parse_defs()
TILE = 32
T8, T16, T32 = 1088, 2048, 4096
ATT_SCALE = DIT_HEAD_DIM ** -0.5  # 1/8 exact


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _col_tiles(w: torch.Tensor, col: int) -> torch.Tensor:
    return w[:, col * TILE : (col + 1) * TILE].reshape(-1, TILE, TILE)


def _bias_tile(b: torch.Tensor, col: int) -> torch.Tensor:
    t = torch.zeros(1, TILE, TILE, dtype=torch.float32)
    t[0, 0] = b[col * TILE : (col + 1) * TILE].float()
    return t


def _ln_tile(w_bfp8: torch.Tensor, b: torch.Tensor, col: int) -> torch.Tensor:
    """Extra K-tile for folded LN2 consumer: row 0 = colsum(_round_bfp8(W)), row 1 = bias."""
    t = torch.zeros(1, TILE, TILE, dtype=torch.float32)
    t[0, 0] = w_bfp8[:, col * TILE : (col + 1) * TILE].sum(0)
    t[0, 1] = b[col * TILE : (col + 1) * TILE].float()
    return t


def _interleave_cols(
    w0: torch.Tensor, b0: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, col0: int, col1: int
) -> torch.Tensor:
    t0 = _col_tiles(w0, col0)
    t1 = _col_tiles(w1, col1)
    k = t0.shape[0]
    inter = torch.stack([t0, t1], dim=1).reshape(2 * k, TILE, TILE)
    return torch.cat([inter, _bias_tile(b0, col0), _bias_tile(b1, col1)], dim=0)


def _interleave_ln_cols(
    w: torch.Tensor, w_bfp8: torch.Tensor, b: torch.Tensor, col0: int, col1: int
) -> torch.Tensor:
    t0 = _col_tiles(w, col0)
    t1 = _col_tiles(w, col1)
    k = t0.shape[0]
    inter = torch.stack([t0, t1], dim=1).reshape(2 * k, TILE, TILE)
    return torch.cat([inter, _ln_tile(w_bfp8, b, col0), _ln_tile(w_bfp8, b, col1)], dim=0)


def _pack_pages_tiles(parts: List[torch.Tensor]) -> Tuple[torch.Tensor, int, int]:
    if not parts:
        return torch.zeros(0, TILE, TILE, dtype=torch.float32), 0, 0
    x = torch.cat(parts, dim=0).float()
    nt = x.shape[0]
    np_ = -(-nt // G["PAGE_TILES"])
    pad = np_ * G["PAGE_TILES"] - nt
    if pad:
        x = torch.cat([x, torch.zeros(pad, TILE, TILE, dtype=torch.float32)], dim=0)
    return x, np_, pad


def _timestep_projection(t: torch.Tensor, channels: int = TEMB_CHANNELS, max_period: float = 10000.0) -> torch.Tensor:
    half = channels // 2
    exponent = -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / (half - 1)
    emb = t.reshape(-1)[:, None].float() * torch.exp(exponent)[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half:], emb[:, :half]], dim=-1)


def _sinusoidal_encoding(t: torch.Tensor, dim: int = DIT_INNER) -> torch.Tensor:
    half = dim // 2
    exponent = -torch.arange(half, dtype=torch.float32) * (math.log(10000.0) / half)
    freqs = t.reshape(-1)[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


class ExpertMK:
    """16-layer DiT-B action head on 8x6 = 48 Blackhole cores (0.00% bank imbalance, folded LN2, zero-recapture N=1..16)."""

    def __init__(
        self,
        device,
        rd: Callable[[str], torch.Tensor],
        has_state: bool,
        *,
        slots: int = 64,
        fidelity: str = "HiFi2",
        mlp_fidelity: str = "LoFi",
        prefix: str = PREFIX_HEAD,
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.has_state = bool(has_state)
        self.slots = int(slots)
        self.fidelity = str(fidelity)
        self.mlp_fidelity = str(mlp_fidelity)

        g = device.compute_with_storage_grid_size()
        assert int(g.x) >= G["GX"] and int(g.y) >= G["GY"]

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(G["GX"]):
            for y in range(G["GY"]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        f = lambda k: rd(prefix + k).float()
        lin = lambda k: (f(k + ".weight"), f(k + ".bias"))
        z1 = torch.zeros(1, TILE, TILE, dtype=torch.float32)

        self._t1 = lin("model.timestep_encoder.timestep_embedder.linear_1")
        self._t2 = lin("model.timestep_encoder.timestep_embedder.linear_2")
        self._ada = [lin(f"model.transformer_blocks.{i}.norm1.linear") for i in range(DIT_LAYERS)]
        self._proj_out_1 = lin("model.proj_out_1")
        self._enc1 = lin("action_encoder.layer1")
        self._enc2 = lin("action_encoder.layer2")

        w1, _ = self._enc1
        w2, _ = self._enc2
        enc_w = torch.zeros(TILE, DIT_INNER, dtype=torch.float32)
        enc_w[:ACTION_DIM] = (w2[:, :DIT_INNER] @ w1).t()
        enc3_w, enc3_b = f("action_encoder.layer3.weight").t(), f("action_encoder.layer3.bias")

        po2_w, po2_b = f("model.proj_out_2.weight").t(), f("model.proj_out_2.bias")
        d1_w, d1_b = f("action_decoder.layer1.weight").t(), f("action_decoder.layer1.bias")
        w_pd1 = po2_w @ d1_w
        b_pd1 = po2_b @ d1_w + d1_b

        d2_w_raw, d2_b_raw = f("action_decoder.layer2.weight"), f("action_decoder.layer2.bias")
        d2_w = torch.zeros(d2_w_raw.shape[1], TILE, dtype=torch.float32)
        d2_w[:, : d2_w_raw.shape[0]] = d2_w_raw.t()
        d2_b = torch.zeros(TILE, dtype=torch.float32)
        d2_b[: d2_b_raw.shape[0]] = d2_b_raw

        if self.has_state:
            s1_w_raw, s1_b = f("state_encoder.layer1.weight"), f("state_encoder.layer1.bias")
            s1_w = torch.zeros(TILE, s1_w_raw.shape[0], dtype=torch.float32)
            s1_w[: s1_w_raw.shape[1]] = s1_w_raw.t()
            s2_w, s2_b = f("state_encoder.layer2.weight").t(), f("state_encoder.layer2.bias")
        else:
            s1_w = s1_b = s2_w = s2_b = None

        cross_kv = []
        blocks_w = []
        for l in range(DIT_LAYERS):
            b = f"model.transformer_blocks.{l}."
            wq = f(b + "attn1.to_q.weight").t() * ATT_SCALE
            bq = f(b + "attn1.to_q.bias") * ATT_SCALE
            wk, bk = f(b + "attn1.to_k.weight").t(), f(b + "attn1.to_k.bias")
            wv, bv = f(b + "attn1.to_v.weight").t(), f(b + "attn1.to_v.bias")
            if (l & 1) == 0:
                cross_kv.append((wk, bk, wv, bv))
            wo, bo = f(b + "attn1.to_out.0.weight").t(), f(b + "attn1.to_out.0.bias")
            ff0w, ff0b = f(b + "ff.net.0.proj.weight").t(), f(b + "ff.net.0.proj.bias")
            ff0w_q = _round_bfp8(ff0w)
            ff2w, ff2b = f(b + "ff.net.2.weight").t(), f(b + "ff.net.2.bias")
            blocks_w.append((wq, bq, wk, bk, wv, bv, wo, bo, ff0w, ff0w_q, ff0b, ff2w, ff2b))

        # 1) Call prologue arena
        call_bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        call_bank_p = [0] * N_DRAM_BANKS
        self.call_meta: List[Tuple[int, int, int]] = []
        for c in range(G["NCORES"]):
            bank = c & (N_DRAM_BANKS - 1)
            kv = c // G["DT"]
            col = c % G["DT"]
            parts: List[torch.Tensor] = []
            for p in range(4):
                b0, b1 = 2 * p, 2 * p + 1
                w0, bb0 = (cross_kv[b0][0], cross_kv[b0][1]) if kv == 0 else (cross_kv[b0][2], cross_kv[b0][3])
                w1_, bb1 = (cross_kv[b1][0], cross_kv[b1][1]) if kv == 0 else (cross_kv[b1][2], cross_kv[b1][3])
                parts.append(_interleave_cols(w0, bb0, w1_, bb1, col, col))
            if self.has_state and c < G["HID_T"]:
                parts.append(torch.cat([_col_tiles(s1_w, c), _bias_tile(s1_b, c)], dim=0))
            if self.has_state and c < G["DT"]:
                parts.append(torch.cat([_col_tiles(s2_w, c), _bias_tile(s2_b, c), z1], dim=0))
            packed, np_, pad = _pack_pages_tiles(parts)
            call_bank_chunks[bank].append(packed)
            self.call_meta.append((call_bank_p[bank], np_, pad))
            call_bank_p[bank] += np_
        max_call_p = max(call_bank_p)
        call_8 = torch.zeros(N_DRAM_BANKS, max_call_p * G["PAGE_TILES"], TILE, TILE, dtype=torch.float32)
        for b_id in range(N_DRAM_BANKS):
            cat_b = torch.cat(call_bank_chunks[b_id], dim=0)
            call_8[b_id, : cat_b.shape[0]] = cat_b

        # 2) Shared 16L DiT-B step arena (with folded LN2 colsum tiles for FF0!)
        dit_bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        dit_bank_p = [0] * N_DRAM_BANKS
        self.dit_meta: List[Tuple[int, int, int]] = []
        for c in range(G["NCORES"]):
            is_own = c < G["DT"]
            n = c % G["DT"]
            bank = c & (N_DRAM_BANKS - 1)
            parts = []
            if is_own:
                parts.append(torch.cat([_col_tiles(enc_w, n), z1], dim=0))
                parts.append(torch.cat([_col_tiles(enc3_w, n), _bias_tile(enc3_b, n), z1], dim=0))
            for l in range(DIT_LAYERS):
                wq, bq, wk, bk, wv, bv, wo, bo, ff0w, ff0w_q, ff0b, ff2w, ff2b = blocks_w[l]
                if (l & 1) == 0:
                    if is_own:
                        parts.append(torch.cat([_col_tiles(wq, n), _bias_tile(bq, n), z1], dim=0))
                else:
                    if is_own:
                        parts.append(_interleave_cols(wq, bq, wk, bk, n, n))
                    else:
                        parts.append(torch.cat([_col_tiles(wv, n), _bias_tile(bv, n), z1], dim=0))
                if is_own:
                    parts.append(torch.cat([_col_tiles(wo, n), _bias_tile(bo, n), z1], dim=0))
                # ff0 with folded LN2 colsum extra K-tile!
                parts.append(_interleave_ln_cols(ff0w, ff0w_q, ff0b, 2 * c, 2 * c + 1))
                g_id = 0 if is_own else 1
                k0 = g_id * G["KG_T"]
                w_slice = _col_tiles(ff2w, n)[k0 : k0 + G["KG_T"]]
                if g_id == 0:
                    parts.append(torch.cat([w_slice, _bias_tile(ff2b, n), z1], dim=0))
                else:
                    parts.append(w_slice)
            if c < G["HID_T"]:
                parts.append(torch.cat([_col_tiles(w_pd1, c), _bias_tile(b_pd1, c), z1], dim=0))
            if c == G["DT"] - 1:
                parts.append(torch.cat([_col_tiles(d2_w, 0), _bias_tile(d2_b, 0), z1], dim=0))
            packed, np_, pad = _pack_pages_tiles(parts)
            dit_bank_chunks[bank].append(packed)
            self.dit_meta.append((dit_bank_p[bank], np_, pad))
            dit_bank_p[bank] += np_
        max_dit_p = max(dit_bank_p)
        dit_8 = torch.zeros(N_DRAM_BANKS, max_dit_p * G["PAGE_TILES"], TILE, TILE, dtype=torch.float32)
        for b_id in range(N_DRAM_BANKS):
            cat_b = torch.cat(dit_bank_chunks[b_id], dim=0)
            dit_8[b_id, : cat_b.shape[0]] = cat_b

        # 3) Constants (C_L0..L3 strictly inside cols 0..15 = Faces 0 & 2 for 2 KB half-tile stats!)
        ct = torch.zeros(G["N_CONST"], TILE, TILE, dtype=torch.float32)
        ct[G["C_ONES"]] = 1.0
        ct[G["C_IDENT"]] = torch.eye(TILE)
        ct[G["C_E0"]][:, 0] = 1.0
        for q in range(4):
            ct[G["C_L0"] + q][:, 4 * q : 4 * q + 4] = 1.0
            ct[G["C_B0"] + q][4 * q, :] = 1.0 / float(DIT_INNER)
        ct[G["C_MASK0"]] = dit_self_mask(self.has_state)[:TILE, :TILE]
        ct[G["C_ACTM"]] = act_row_mask(TILE)
        ct[G["C_STM"]] = state_row_mask(TILE)
        act_dt = torch.zeros(TILE, TILE, dtype=torch.float32)
        act_dt[:CHUNK_SIZE, :ACTION_DIM] = 1.0
        ct[G["C_ACT_DT"]] = act_dt

        pos0 = torch.zeros(TILE, DIT_INNER, dtype=torch.float32)
        pos0[:CHUNK_SIZE] = f("position_embedding.weight")[:CHUNK_SIZE]
        future = f("future_tokens.weight").reshape(TILE, DIT_INNER)
        pos_fut = torch.cat([pos0, future], dim=0)

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.arena_call = upload_bank_striped_arena(device, call_8, dtype=ttnn.bfloat8_b)
        self.arena_dit = upload_bank_striped_arena(device, dit_8, dtype=ttnn.bfloat8_b)
        self.consts = ttnn.from_torch(
            ct.reshape(1, 1, -1, TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        self.pos = ttnn.from_torch(
            pos_fut.reshape(1, 1, 2 * TILE, DIT_INNER), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )

        self.step_mod = ttnn.from_torch(
            torch.zeros(1, 1, MAX_NUM_STEPS * (DIT_LAYERS + 1) * 2 * TILE, DIT_INNER),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
        )
        self.enc_bias = ttnn.from_torch(
            torch.zeros(1, 1, MAX_NUM_STEPS * TILE, DIT_INNER),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
        )
        self.ctrl_buf = ttnn.from_torch(
            torch.zeros((1, 16), dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
        )

        self.call_arena_bytes = sum(call_bank_p) * G["PAGE_TILES"] * T8
        self.step_arena_bytes = sum(dit_bank_p) * G["PAGE_TILES"] * T8
        self._sched_cache: Dict[int, Tuple[object, object, object]] = {}
        self._loaded_steps: int = -1
        self._desc: Dict[Tuple, object] = {}
        if timings is not None:
            timings["mk_expert_init_s"] = time.perf_counter() - t0

    def _compute_schedule(self, num_steps: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = int(num_steps)
        step_mod = torch.zeros(MAX_NUM_STEPS, DIT_LAYERS + 1, 2, TILE, DIT_INNER, dtype=torch.float32)
        enc_bias = torch.zeros(MAX_NUM_STEPS, TILE, DIT_INNER, dtype=torch.float32)
        w1, b1 = self._enc1
        w2, b2 = self._enc2
        base_b = w2[:, :DIT_INNER] @ b1
        for k in range(n):
            tb = int((k / float(n)) * TIMESTEP_BUCKETS)
            proj = _timestep_projection(torch.tensor([tb]), TEMB_CHANNELS)
            temb = F.linear(F.silu(F.linear(proj, *self._t1)), *self._t2)[0]
            st = F.silu(temb)
            for i in range(DIT_LAYERS):
                scale, shift = F.linear(st, *self._ada[i]).chunk(2, dim=-1)
                step_mod[k, i, 0] = (1.0 + scale)[None, :]
                step_mod[k, i, 1] = shift[None, :]
            shift_o, scale_o = F.linear(st, *self._proj_out_1).chunk(2, dim=-1)
            step_mod[k, DIT_LAYERS, 0] = (1.0 + scale_o)[None, :]
            step_mod[k, DIT_LAYERS, 1] = shift_o[None, :]
            sin_t = _sinusoidal_encoding(torch.tensor([tb]), DIT_INNER)[0]
            atb = F.linear(sin_t, w2[:, DIT_INNER:], b2)
            enc_bias[k] = (base_b + atb)[None, :]

        ctrl = torch.zeros((1, 16), dtype=torch.int32)
        ctrl[0, 0] = n
        dt_u32 = f32_bits(1.0 / float(n))
        ctrl[0, 1] = dt_u32 if dt_u32 < (1 << 31) else (dt_u32 - (1 << 32))
        return (
            step_mod.reshape(1, 1, -1, DIT_INNER).contiguous(),
            enc_bias.reshape(1, 1, -1, DIT_INNER).contiguous(),
            ctrl,
        )

    def ensure_runtime_steps(self, num_steps: int) -> None:
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside [1, {MAX_NUM_STEPS}]")
        if self._loaded_steps == n:
            return
        if n not in self._sched_cache:
            sm, eb, ctrl = self._compute_schedule(n)
            self._sched_cache[n] = (
                ttnn.from_torch(sm, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(eb, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            )
        h_sm, h_eb, h_ctrl = self._sched_cache[n]
        ttnn.copy_host_to_device_tensor(h_sm, self.step_mod)
        ttnn.copy_host_to_device_tensor(h_eb, self.enc_bias)
        ttnn.copy_host_to_device_tensor(h_ctrl, self.ctrl_buf)
        self._loaded_steps = n

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [self.arena_call, self.arena_dit, self.consts, self.pos, self.step_mod, self.enc_bias, self.ctrl_buf]

    def program(self, cond, noise, state, out):
        import ttnn

        a0, a1 = self.noc((0, 0)), self.noc((7, 5))
        o0, o1 = self.noc((0, 0)), self.noc((7, 2))
        g10, g11 = self.noc((0, 3)), self.noc((7, 5))
        d10, d11 = self.noc((0, 0)), self.noc((7, 3))
        hub = self.noc((7, 2))
        hx = self.noc((7, 5))

        common = [0] * G["N_COMMON_ARGS"]
        common[G["C_ALL_X0"] : G["C_ALL_Y1"] + 1] = [a0[0], a0[1], a1[0], a1[1]]
        common[G["C_OWN_X0"] : G["C_OWN_Y1"] + 1] = [o0[0], o0[1], o1[0], o1[1]]
        common[G["C_G1_X0"] : G["C_G1_Y1"] + 1] = [g10[0], g10[1], g11[0], g11[1]]
        common[G["C_D1_X0"] : G["C_D1_Y1"] + 1] = [d10[0], d10[1], d11[0], d11[1]]
        common[G["C_HUB_X"]], common[G["C_HUB_Y"]] = hub
        common[G["C_HX_X"]], common[G["C_HX_Y"]] = hx
        common[G["C_HAS_STATE"]] = int(self.has_state)
        common[G["C_EPS_BLK"]] = f32_bits(DIT_BLK_EPS)
        common[G["C_EPS_OUT"]] = f32_bits(DIT_OUT_EPS)
        common[G["C_ARENA_CALL"]] = self.arena_call.buffer_address()
        common[G["C_ARENA_DIT"]] = self.arena_dit.buffer_address()
        common[G["C_CONST"]] = self.consts.buffer_address()
        common[G["C_POS"]] = self.pos.buffer_address()
        common[G["C_STEPMOD"]] = self.step_mod.buffer_address()
        common[G["C_ENCB"]] = self.enc_bias.buffer_address()
        common[G["C_CTRL"]] = self.ctrl_buf.buffer_address()
        common[G["C_COND"]] = cond.buffer_address()
        common[G["C_NOISE"]] = noise.buffer_address()
        common[G["C_STATE"]] = 0 if state is None else state.buffer_address()
        common[G["C_OUT"]] = out.buffer_address()

        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(G["GX"] - 1, G["GY"] - 1))])
        modes = [ttnn.UnpackToDestMode.Default] * 64

        def _cb(cid, dt, ps, cnt, u32=False):
            if u32:
                modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32
            return ttnn.CBDescriptor(
                total_size=ps * cnt,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            )

        modes[G["CB_A32"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cb_fl_alias = ttnn.CBDescriptor(
            total_size=G["FL_CAP"] * T8,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=G["CB_FL"], data_format=ttnn.bfloat8_b, page_size=T8),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_COND"], data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_A32"], data_format=ttnn.float32, page_size=T32),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_AP"], data_format=ttnn.float32, page_size=T32),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_S16"], data_format=ttnn.bfloat16, page_size=T16),
            ],
        )
        cbs = [
            _cb(G["CB_W"], ttnn.bfloat8_b, T8, self.slots * G["PAGE_TILES"]),
            _cb(G["CB_XN"], ttnn.bfloat8_b, T8, G["RT"] * G["DT"]),
            _cb(G["CB_O"], ttnn.bfloat8_b, T8, G["RT"] * G["DT"]),
            cb_fl_alias,
            _cb(G["CB_KV"], ttnn.bfloat16, T16, 32),
            _cb(G["CB_ST"], ttnn.float32, T32, G["DT"]),
            _cb(G["CB_CONST"], ttnn.bfloat16, T16, G["N_CONST"]),
            _cb(G["CB_XR"], ttnn.float32, T32, G["RT"], True),
            _cb(G["CB_C0"], ttnn.float32, T32, 1, True),
            _cb(G["CB_POS"], ttnn.float32, T32, 2, True),
            _cb(G["CB_MOD"], ttnn.float32, T32, 4, True),
            _cb(G["CB_SUM"], ttnn.float32, T32, 4),
            _cb(G["CB_STO"], ttnn.float32, T32, 1),
            _cb(G["CB_MR"], ttnn.float32, T32, 4, True),
            _cb(G["CB_EXT"], ttnn.bfloat16, T16, 2),
            _cb(G["CB_PT"], ttnn.float32, T32, G["RT"], True),
            _cb(G["CB_A"], ttnn.float32, T32, 1, True),
            _cb(G["CB_QL"], ttnn.bfloat16, T16, 10),
            _cb(G["CB_OUT16"], ttnn.bfloat16, T16, 4),
            _cb(G["CB_OUT32"], ttnn.float32, T32, 4),
            _cb(G["CB_FO8"], ttnn.bfloat8_b, T8, 4),
            _cb(G["CB_M"], ttnn.bfloat16, T16, 1),
            _cb(G["CB_MF"], ttnn.float32, T32, 1, True),
            _cb(G["CB_STATE"], ttnn.bfloat16, T16, 1),
            _cb(G["CB_CTRL"], ttnn.bfloat16, G["CTRL_BYTES"], 1),
            _cb(G["CB_SYNC"], ttnn.bfloat16, G["SYNC_BYTES"], 1),
        ]

        ct = [self.slots] + list(ttnn.TensorAccessorArgs(self.consts).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for c in range(G["NCORES"]):
            x, y = c % G["GX"], c // G["GX"]
            role = (
                (G["R_OWN"] if c < G["DT"] else 0)
                | (G["R_ATT"] if c < G["DT"] else 0)
                | (G["R_HUB"] if c == G["DT"] - 1 else 0)
                | (G["R_HX"] if c == G["NCORES"] - 1 else 0)
                | (G["R_D1"] if c < G["HID_T"] else 0)
            )
            n = c % G["DT"]
            h = n >> 1
            att0_xy = self.noc((h % G["GX"], h // G["GX"]))
            att1_c = G["NH"] + h
            att1_xy = self.noc((att1_c % G["GX"], att1_c // G["GX"]))
            own_xy = self.noc((n % G["GX"], n // G["GX"]))
            cp0, cnp, cpad = self.call_meta[c]
            dp0, dnp, dpad = self.dit_meta[c]
            a = [0] * G["N_RT_ARGS"]
            a[G["A_IDX"]], a[G["A_ROLE"]], a[G["A_BANK"]] = c, role, c & (N_DRAM_BANKS - 1)
            a[G["A_ATT0_X"]], a[G["A_ATT0_Y"]] = att0_xy
            a[G["A_ATT1_X"]], a[G["A_ATT1_Y"]] = att1_xy
            a[G["A_OWN_X"]], a[G["A_OWN_Y"]] = own_xy
            a[G["A_CALL_P0"]], a[G["A_CALL_NP"]], a[G["A_CALL_PAD"]] = cp0, cnp, cpad
            a[G["A_DIT_P0"]], a[G["A_DIT_NP"]], a[G["A_DIT_PAD"]] = dp0, dnp, dpad
            rt[x][y] = a

        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        defines = [("ME_FID", str(fid_map[self.fidelity])), ("ME_MLP_FID", str(fid_map[self.mlp_fidelity]))]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity),
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, cond, noise, state, out):
        import ttnn

        io = [*self.persistent(), cond, noise, out]
        if state is not None:
            io.append(state)
        ttnn.generic_op(io, self.program(cond, noise, state, out))
        return out
