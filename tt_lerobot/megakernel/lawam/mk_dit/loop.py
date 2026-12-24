# SPDX-License-Identifier: Apache-2.0
"""LaWAM DIT_LOOP persistent ``ttnn.generic_op``: 16-layer AlternateVLDiT x N Euler steps on 8x8 = 64 cores."""

from __future__ import annotations

import os
import re
import struct
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import N_DRAM_BANKS, upload_bank_striped_arena

from ..config import DIT_ACTION_HORIZON, DIT_BLK_EPS, DIT_DIM, DIT_HEAD_DIM, DIT_LAYERS, DIT_OUT_EPS, MASK_NEG
from ..reference import compute_dit_step_modulations, continuous_time_emb
from ..weights import LaWAMWeights

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "loop_defs.hpp")
KERNELS = {r: os.path.join(KDIR, f"loop_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}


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
    return w[:, col * TILE:(col + 1) * TILE].reshape(-1, TILE, TILE)


def _bias_tile(b: torch.Tensor, col: int) -> torch.Tensor:
    t = torch.zeros(1, TILE, TILE, dtype=torch.float32)
    t[0, 0] = b[col * TILE:(col + 1) * TILE].float()
    return t


def _interleave_cols(w0: torch.Tensor, b0: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, col0: int, col1: int) -> torch.Tensor:
    """Interleave K-major tiles of 2 output columns (plus their 2 bias tiles at the end) for mm_col(..., nj=2)."""
    t0 = _col_tiles(w0, col0)
    t1 = _col_tiles(w1, col1)
    k = t0.shape[0]
    inter = torch.stack([t0, t1], dim=1).reshape(2 * k, TILE, TILE)
    return torch.cat([inter, _bias_tile(b0, col0), _bias_tile(b1, col1)], dim=0)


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


class DiTLoopMK:
    """16-layer AlternateVLDiT x runtime ``num_steps`` Euler steps on an 8x8 = 64 core grid."""

    def __init__(
        self,
        device,
        weights: LaWAMWeights,
        *,
        slots: int = 64,
        action_hz: float = 20.0,
        max_steps: int = 16,
        fidelity: str = "HiFi2",
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.weights = weights
        self.slots = int(slots)
        self.max_steps = int(max_steps)
        self.fidelity = str(fidelity)

        g = device.compute_with_storage_grid_size()
        assert int(g.x) >= G["GX"] and int(g.y) >= G["GY"]

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(G["GX"]):
            for y in range(G["GY"]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        P = "model.policy_backend.flow."
        f = lambda k: weights.get(P + k).float()
        z1 = torch.zeros(1, TILE, TILE, dtype=torch.float32)

        # 1) Pack shared 16-layer DiT arena into 8-bank WIDTH_SHARDED bfloat8_b DRAM (core c -> bank c & 7)
        blocks_w = []
        for l in range(DIT_LAYERS):
            b = f"DiT.transformer_blocks.{l}."
            wq = f(b + "attn1.to_q.weight").t() * ATT_SCALE
            bq = f(b + "attn1.to_q.bias") * ATT_SCALE
            wk = f(b + "attn1.to_k.weight").t() if (l & 1) else None
            bk = f(b + "attn1.to_k.bias") if (l & 1) else None
            wv = f(b + "attn1.to_v.weight").t() if (l & 1) else None
            bv = f(b + "attn1.to_v.bias") if (l & 1) else None
            wo, bo = f(b + "attn1.to_out.0.weight").t(), f(b + "attn1.to_out.0.bias")
            ff0w, ff0b = f(b + "ff.net.0.proj.weight").t(), f(b + "ff.net.0.proj.bias")
            ff2w, ff2b = f(b + "ff.net.2.weight").t(), f(b + "ff.net.2.bias")
            blocks_w.append((wq, bq, wk, bk, wv, bv, wo, bo, ff0w, ff0b, ff2w, ff2b))

        dit_bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        dit_bank_p = [0] * N_DRAM_BANKS
        self.dit_meta = []
        for c in range(G["NCORES"]):
            is_own = c < 32
            n = c & 31
            bank = c & (N_DRAM_BANKS - 1)
            parts: List[torch.Tensor] = []
            for l in range(DIT_LAYERS):
                wq, bq, wk, bk, wv, bv, wo, bo, ff0w, ff0b, ff2w, ff2b = blocks_w[l]
                if (l & 1) == 0:
                    if is_own:
                        parts.append(torch.cat([_col_tiles(wq, n), _bias_tile(bq, n)], dim=0))
                else:
                    if is_own:
                        parts.append(_interleave_cols(wq, bq, wk, bk, n, n))
                    else:
                        parts.append(torch.cat([_col_tiles(wv, n), _bias_tile(bv, n), z1], dim=0))
                if is_own:
                    if l & 1:
                        parts.append(torch.cat([_col_tiles(wo, n), _bias_tile(bo, n), z1], dim=0))
                    else:
                        parts.append(torch.cat([_col_tiles(wo, n), _bias_tile(bo, n)], dim=0))
                # ff0: 2 f-tiles (2c, 2c+1) — starts at even tile index for ct_dim=2!
                parts.append(_interleave_cols(ff0w, ff0b, ff0w, ff0b, 2 * c, 2 * c + 1))
                # ff2: group g = c // 32 (64 K-tiles) for output col n
                g_id = c >> 5
                k0 = g_id * G["KG_T"]
                w_slice = _col_tiles(ff2w, n)[k0:k0 + G["KG_T"]]
                if g_id == 0:
                    parts.append(torch.cat([w_slice, _bias_tile(ff2b, n), z1], dim=0))
                else:
                    parts.append(w_slice)
            packed, np_, pad = _pack_pages_tiles(parts)
            dit_bank_chunks[bank].append(packed)
            self.dit_meta.append((dit_bank_p[bank], np_, pad))
            dit_bank_p[bank] += np_
        max_dit_p = max(dit_bank_p)
        dit_8 = torch.zeros(N_DRAM_BANKS, max_dit_p * G["PAGE_TILES"], TILE, TILE, dtype=torch.float32)
        for b_id in range(N_DRAM_BANKS):
            cat_b = torch.cat(dit_bank_chunks[b_id], dim=0)
            dit_8[b_id, :cat_b.shape[0]] = cat_b

        # 2) Pack all 32 embodiments into 8-bank WIDTH_SHARDED bfloat8_b DRAM (owner core c -> bank c & 7)
        ew1_all, eb1_all = f("action_encoder.W1.W"), f("action_encoder.W1.b")
        ew2_all, eb2_all = f("action_encoder.W2.W"), f("action_encoder.W2.b")
        dw1_all, db1_all = f("action_decoder.layer1.W"), f("action_decoder.layer1.b")
        dw2_all, db2_all = f("action_decoder.layer2.W"), f("action_decoder.layer2.b")
        po2w, po2b = f("DiT.proj_out_2.weight").t(), f("DiT.proj_out_2.bias")

        emb_bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        self.eenc_meta: List[Tuple[int, int, int]] = []
        self.edec_meta: List[Tuple[int, int, int]] = []
        emb_stride = 0
        for e in range(G["N_EMBOD"]):
            w_pd1 = po2w @ dw1_all[e]
            b_pd1 = po2b @ dw1_all[e] + db1_all[e]
            eb_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
            eb_off = [0] * N_DRAM_BANKS
            e_enc_m, e_dec_m = [], []
            for c in range(G["NCORES"]):
                bank = c & (N_DRAM_BANKS - 1)
                if c < 32:
                    p_enc, np_enc, pad_enc = _pack_pages_tiles([
                        _col_tiles(ew1_all[e], c), _bias_tile(eb1_all[e], c),
                        _col_tiles(ew2_all[e], c), _bias_tile(eb2_all[e], c),
                    ])
                    eb_chunks[bank].append(p_enc)
                    e_enc_m.append((eb_off[bank], np_enc, pad_enc))
                    eb_off[bank] += np_enc
                    dec_parts = [_col_tiles(w_pd1, c), _bias_tile(b_pd1, c)]
                    if c == 31:
                        dec_parts += [_col_tiles(dw2_all[e], 0), _bias_tile(db2_all[e], 0)]
                    p_dec, np_dec, pad_dec = _pack_pages_tiles(dec_parts)
                    eb_chunks[bank].append(p_dec)
                    e_dec_m.append((eb_off[bank], np_dec, pad_dec))
                    eb_off[bank] += np_dec
                else:
                    e_enc_m.append((0, 0, 0))
                    e_dec_m.append((0, 0, 0))
            stride_e = max(eb_off)
            for b_id in range(N_DRAM_BANKS):
                cat_b = torch.cat(eb_chunks[b_id], dim=0)
                need_t = stride_e * G["PAGE_TILES"]
                if cat_b.shape[0] < need_t:
                    cat_b = torch.cat([cat_b, torch.zeros(need_t - cat_b.shape[0], TILE, TILE, dtype=torch.float32)], dim=0)
                emb_bank_chunks[b_id].append(cat_b)
            if e == 0:
                self.eenc_meta = e_enc_m
                self.edec_meta = e_dec_m
                emb_stride = stride_e
            else:
                assert stride_e == emb_stride
        self.emb_stride = emb_stride
        emb_8 = torch.stack([torch.cat(emb_bank_chunks[b_id], dim=0) for b_id in range(N_DRAM_BANKS)], dim=0)

        # 3) Constants + action_time_emb [32, 1024] fp32 + step_mod buffer [max_steps * 34, 1024] fp32
        ct = torch.zeros(G["N_CONST"], TILE, TILE)
        ct[G["C_ONES"]] = 1.0
        ct[G["C_IDENT"]] = torch.eye(TILE)
        ct[G["C_E0"]][:, 0] = 1.0
        ct[G["C_L0"]][:, 0:8] = 1.0
        ct[G["C_L1"]][:, 8:16] = 1.0
        ct[G["C_B0"]][0, :] = 1.0 / float(DIT_DIM)
        ct[G["C_B1"]][8, :] = 1.0 / float(DIT_DIM)
        ct[G["C_MASK_SELF"]][:, DIT_ACTION_HORIZON:] = MASK_NEG
        ct[G["C_ACT_ROW"]][:DIT_ACTION_HORIZON, :] = 1.0

        pos32 = torch.zeros(TILE, DIT_DIM, dtype=torch.float32)
        pos32[:DIT_ACTION_HORIZON] = continuous_time_emb(action_hz, DIT_ACTION_HORIZON, DIT_DIM)

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.arena_dit = upload_bank_striped_arena(device, dit_8, dtype=ttnn.bfloat8_b)
        self.arena_emb = upload_bank_striped_arena(device, emb_8, dtype=ttnn.bfloat8_b)
        self.consts = ttnn.from_torch(ct.reshape(1, 1, -1, TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self.pos = ttnn.from_torch(pos32.reshape(1, 1, TILE, DIT_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

        # Persistent step_mod buffer sized for max_steps (updated on host whenever runtime num_steps changes — ZERO recompile!)
        self._step_mod_cache: Dict[int, torch.Tensor] = {}
        self._loaded_steps: int = -1
        self.step_mod = ttnn.from_torch(
            torch.zeros(1, 1, self.max_steps * (DIT_LAYERS + 1) * 2 * TILE, DIT_DIM),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
        )
        self._desc: Dict[Tuple, object] = {}
        if timings is not None:
            timings["mk_dit_loop_init_s"] = time.perf_counter() - t0

    def ensure_step_mod(self, num_steps: int) -> None:
        """Upload precomputed timestep AdaLN modulations for runtime ``num_steps`` into persistent ``self.step_mod``."""
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= self.max_steps:
            raise ValueError(f"num_steps={n} outside [1, {self.max_steps}]")
        if self._loaded_steps == n:
            return
        if n not in self._step_mod_cache:
            m = compute_dit_step_modulations(self.weights, n)  # [n, 17, 2, 1024]
            full = torch.zeros(self.max_steps, DIT_LAYERS + 1, 2, TILE, DIT_DIM, dtype=torch.float32)
            full[:n] = m[:, :, :, None, :].expand(-1, -1, -1, TILE, -1)
            self._step_mod_cache[n] = full.reshape(1, 1, -1, DIT_DIM).contiguous()
        ht = ttnn.from_torch(self._step_mod_cache[n], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht, self.step_mod)
        self._loaded_steps = n

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [self.arena_dit, self.arena_emb, self.consts, self.pos, self.step_mod]

    def program(self, bucket: int, kv_vlm, kv_img, vlm_mask, noise, out, *, num_steps: int = 10, embodiment_id: int = 25):
        import ttnn

        a0, a1 = self.noc((0, 0)), self.noc((7, 7))
        o0, o1 = self.noc((0, 0)), self.noc((7, 3))
        g10, g11 = self.noc((0, 4)), self.noc((7, 7))
        hub = self.noc((7, 3))
        hx = self.noc((7, 7))

        common = [0] * G["N_COMMON_ARGS"]
        common[G["C_ALL_X0"]:G["C_ALL_Y1"] + 1] = [a0[0], a0[1], a1[0], a1[1]]
        common[G["C_OWN_X0"]:G["C_OWN_Y1"] + 1] = [o0[0], o0[1], o1[0], o1[1]]
        common[G["C_G1_X0"]:G["C_G1_Y1"] + 1] = [g10[0], g10[1], g11[0], g11[1]]
        common[G["C_HUB_X"]], common[G["C_HUB_Y"]] = hub
        common[G["C_HX_X"]], common[G["C_HX_Y"]] = hx
        common[G["C_NSTEPS"]] = int(num_steps)
        common[G["C_DT"]] = f32_bits(1.0 / float(num_steps))
        common[G["C_EMBOD"]] = int(embodiment_id)
        common[G["C_VLM_M"]] = int(bucket) // 32
        common[G["C_EPS_BLK"]] = f32_bits(DIT_BLK_EPS)
        common[G["C_EPS_OUT"]] = f32_bits(DIT_OUT_EPS)
        common[G["C_EMB_STRIDE"]] = self.emb_stride
        common[G["C_ARENA_DIT"]] = self.arena_dit.buffer_address()
        common[G["C_ARENA_EMB"]] = self.arena_emb.buffer_address()
        common[G["C_CONST"]] = self.consts.buffer_address()
        common[G["C_POS"]] = self.pos.buffer_address()
        common[G["C_STEPMOD"]] = self.step_mod.buffer_address()
        common[G["C_KVVLM"]] = kv_vlm.buffer_address()
        common[G["C_KVIMG"]] = kv_img.buffer_address()
        common[G["C_VMASK"]] = vlm_mask.buffer_address()
        common[G["C_NOISE"]] = noise.buffer_address()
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
                total_size=ps * cnt, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            )

        # Shared 139,264 B alias CB: CB_FL (128 bfp8) | CB_A32 (34 fp32, u32) | CB_AP (34 fp32) | CB_S16 (68 bf16)
        modes[G["CB_A32"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cb_fl_alias = ttnn.CBDescriptor(
            total_size=G["FL_CAP"] * T8,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=G["CB_FL"], data_format=ttnn.bfloat8_b, page_size=T8),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_A32"], data_format=ttnn.float32, page_size=T32),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_AP"], data_format=ttnn.float32, page_size=T32),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_S16"], data_format=ttnn.bfloat16, page_size=T16),
            ],
        )
        # Shared 512 KB alias CB: CB_KV_IMG (256 bf16 on att cores 0..15) | CB_ST (128 fp32 on hub core 31)
        cb_kvimg_st_alias = ttnn.CBDescriptor(
            total_size=G["KV_IMG_CAP"] * T16,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=G["CB_KV_IMG"], data_format=ttnn.bfloat16, page_size=T16),
                ttnn.CBFormatDescriptor(buffer_index=G["CB_ST"], data_format=ttnn.float32, page_size=T32),
            ],
        )

        cbs = [
            _cb(G["CB_W"], ttnn.bfloat8_b, T8, self.slots * G["PAGE_TILES"]),
            _cb(G["CB_XN"], ttnn.bfloat8_b, T8, G["DT"]),
            _cb(G["CB_O"], ttnn.bfloat8_b, T8, G["DT"]),
            cb_fl_alias,
            _cb(G["CB_KV_VLM"], ttnn.bfloat16, T16, G["KV_VLM_CAP"]),
            cb_kvimg_st_alias,
            _cb(G["CB_VMASK"], ttnn.bfloat16, T16, G["VLM_HALF_MAX"]),
            _cb(G["CB_CONST"], ttnn.bfloat16, T16, G["N_CONST"]),
            _cb(G["CB_XR"], ttnn.float32, T32, 1, True),
            _cb(G["CB_POS"], ttnn.float32, T32, 1, True),
            _cb(G["CB_MOD"], ttnn.float32, T32, 4, True),
            _cb(G["CB_SUM"], ttnn.float32, T32, 2),
            _cb(G["CB_STO"], ttnn.float32, T32, 1),
            _cb(G["CB_AM"], ttnn.float32, T32, 4, True),
            _cb(G["CB_MR"], ttnn.float32, T32, 2, True),
            _cb(G["CB_PT"], ttnn.float32, T32, 1, True),
            _cb(G["CB_A"], ttnn.float32, T32, 2, True),
            _cb(G["CB_QL"], ttnn.bfloat16, T16, 6),
            _cb(G["CB_OUT16"], ttnn.bfloat16, T16, 4),
            _cb(G["CB_OUT32"], ttnn.float32, T32, 4),
            _cb(G["CB_M"], ttnn.bfloat16, T16, 1),
            _cb(G["CB_MF"], ttnn.float32, T32, 1, True),
            _cb(G["CB_SYNC"], ttnn.bfloat16, G["SYNC_BYTES"], 1),
            _cb(G["CB_FO8"], ttnn.bfloat8_b, T8, 2),
        ]

        ct = [self.slots] + list(ttnn.TensorAccessorArgs(self.consts).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for c in range(G["NCORES"]):
            x, y = c % G["GX"], c // G["GX"]
            role = (
                (G["R_OWN"] if c < 32 else 0)
                | (G["R_ATT"] if c < 16 else 0)
                | (G["R_HUB"] if c == 31 else 0)
                | (G["R_HX"] if c == 63 else 0)
                | (G["R_ATT1"] if 32 <= c < 48 else 0)
                | (G["R_PHUB"] if c in (28, 29, 30) else 0)
            )
            n = c & 31
            h = n >> 1
            att_xy = self.noc((h % G["GX"], h // G["GX"]))
            own_xy = self.noc((n % G["GX"], n // G["GX"]))
            if c < 32:
                att1_c = 32 + h
            elif c < 48:
                att1_c = c - 32
            else:
                att1_c = 0
            att1_xy = self.noc((att1_c % G["GX"], att1_c // G["GX"]))
            ph = 28 + (n >> 3)
            phub_xy = self.noc((ph % G["GX"], ph // G["GX"]))
            dp0, dnp, dpad = self.dit_meta[c]
            ep0, enp, epad = self.eenc_meta[c]
            op0, onp, opad = self.edec_meta[c]
            a = [0] * G["N_RT_ARGS"]
            a[G["A_IDX"]], a[G["A_ROLE"]] = c, role
            a[G["A_ATT_X"]], a[G["A_ATT_Y"]] = att_xy
            a[G["A_OWN_X"]], a[G["A_OWN_Y"]] = own_xy
            a[G["A_DIT_P0"]], a[G["A_DIT_NP"]], a[G["A_DIT_PAD"]] = dp0, dnp, dpad
            a[G["A_EENC_P0"]], a[G["A_EENC_NP"]], a[G["A_EENC_PAD"]] = ep0, enp, epad
            a[G["A_EDEC_P0"]], a[G["A_EDEC_NP"]], a[G["A_EDEC_PAD"]] = op0, onp, opad
            a[G["A_BANK"]] = c & (N_DRAM_BANKS - 1)
            a[G["A_ATT1_X"]], a[G["A_ATT1_Y"]] = att1_xy
            a[G["A_PHUB_X"]], a[G["A_PHUB_Y"]] = phub_xy
            rt[x][y] = a

        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        defines = [("DL_FID", str(fid_map[self.fidelity]))]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity), fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
        )
        cc.unpack_to_dest_mode = modes
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(kernel_source=KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                                  compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                                  config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
            ttnn.KernelDescriptor(kernel_source=KERNELS["brisc"], source_type=fp, core_ranges=cores,
                                  compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                                  config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)),
            ttnn.KernelDescriptor(kernel_source=KERNELS["trisc"], source_type=fp, core_ranges=cores,
                                  compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines, config=cc),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, bucket: int, kv_vlm, kv_img, vlm_mask, noise, out, *, num_steps: int = 10, embodiment_id: int = 25):
        import ttnn

        self.ensure_step_mod(num_steps)
        io = [*self.persistent(), kv_vlm, kv_img, vlm_mask, noise, out]
        ttnn.generic_op(io, self.program(bucket, kv_vlm, kv_img, vlm_mask, noise, out, num_steps=num_steps, embodiment_id=embodiment_id))
        return out
