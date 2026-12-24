# SPDX-License-Identifier: Apache-2.0
"""LaWAM DIT_PREP persistent ``ttnn.generic_op``: enc_vlm + 4 VLM cross K/V + 4 Image cross K/V."""

from __future__ import annotations

import os
import re
import struct
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import upload_bank_striped_arena

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "prep_defs.hpp")
KERNELS = {r: os.path.join(KDIR, f"prep_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}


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


def split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def tilize(blocks: torch.Tensor) -> torch.Tensor:
    n = blocks.shape[0]
    return blocks.reshape(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(n, 1024)


def tile_grid(wt: torch.Tensor) -> torch.Tensor:
    k, n = wt.shape
    return wt.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3)


def _tg_bias(wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ext = torch.zeros(TILE, b.numel(), dtype=torch.float32)
    ext[0] = b.float()
    return tile_grid(torch.cat([wt.float(), ext], dim=0).to(torch.bfloat16))


class DiTPrepMK:
    """Computes ``cond_vlm = enc_vlm(h_vlm)`` + all 8 cross-attention layers' K/V in ONE persistent ``generic_op``."""

    def __init__(self, device, rd: Callable[[str], torch.Tensor], *, slots: int = 24, fidelity: str = "HiFi2", timings: Optional[Dict[str, float]] = None):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        gx, gy = self.grid
        assert gy == G["GY"]
        self.slots = int(slots)
        self.fidelity = str(fidelity)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(gx):
            for y in range(gy):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        P = "model.policy_backend.flow."
        f = lambda k: rd(P + k).float()

        # Pack enc_vlm + 4 VLM K/V (blocks 0,4,8,12) + 4 Image K/V (blocks 2,6,10,14)
        enc_t = _tg_bias(f("enc_vlm.net.0.weight").t(), f("enc_vlm.net.0.bias"))  # [65, 24, 32, 32]
        vlm_kvs = []
        for l in (0, 4, 8, 12):
            b = f"DiT.transformer_blocks.{l}.attn1."
            wk = torch.cat([f(b + "to_k.weight").t(), f(b + "to_v.weight").t()], dim=1)
            bk = torch.cat([f(b + "to_k.bias"), f(b + "to_v.bias")], dim=0)
            vlm_kvs.append(_tg_bias(wk, bk))  # [25, 64, 32, 32]
        img_kvs = []
        for l in (2, 6, 10, 14):
            b = f"DiT.transformer_blocks.{l}.attn1."
            wk = torch.cat([f(b + "to_k.weight").t(), f(b + "to_v.weight").t()], dim=1)
            bk = torch.cat([f(b + "to_k.bias"), f(b + "to_v.bias")], dim=0)
            img_kvs.append(_tg_bias(wk, bk))  # [25, 64, 32, 32]

        nys = split(G["VIS_T"], gx)
        nkvs = split(G["KV_T"], gx)
        self.cols = []
        y0 = kv0 = p0 = 0
        streams = []
        for x in range(gx):
            ny, nkv = nys[x], nkvs[x]
            parts = [enc_t[:, y0:y0 + ny].reshape(-1, TILE, TILE)]
            for kv in vlm_kvs:
                parts.append(kv[:, kv0:kv0 + nkv].reshape(-1, TILE, TILE))
            for kv in img_kvs:
                for j0 in range(0, nkv, G["KV_SB"]):
                    nb = min(G["KV_SB"], nkv - j0)
                    parts.append(kv[:, kv0 + j0:kv0 + j0 + nb].reshape(-1, TILE, TILE))
            st = torch.cat(parts, dim=0)
            nt = st.shape[0]
            np_ = -(-nt // G["PAGE_TILES"])
            pad = np_ * G["PAGE_TILES"] - nt
            if pad:
                st = torch.cat([st, torch.zeros(pad, TILE, TILE, dtype=st.dtype)], dim=0)
            streams.append(st)
            self.cols.append({"y0": y0, "ny": ny, "kv0": kv0, "nkv": nkv, "p0": p0, "np": np_, "pad": pad})
            y0 += ny
            kv0 += nkv
            p0 += np_

        tiles_all = torch.cat(streams, dim=0)
        n_pages = tiles_all.shape[0] // G["PAGE_TILES"]
        assert tiles_all.shape[0] == n_pages * G["PAGE_TILES"]
        pb = -(-n_pages // 8)
        pad_p = pb * 8 - n_pages
        if pad_p:
            tiles_all = torch.cat([tiles_all, torch.zeros(pad_p * G["PAGE_TILES"], TILE, TILE, dtype=tiles_all.dtype)], dim=0)
        arena_8 = (
            tiles_all.reshape(pb, 8, G["PAGE_TILES"], TILE, TILE)
            .permute(1, 0, 2, 3, 4)
            .contiguous()
            .reshape(8, pb * G["PAGE_TILES"], TILE, TILE)
        )

        # Constants & enc_vlm LN gamma/beta
        ct = torch.zeros(G["N_CONST"], TILE, TILE)
        ct[G["C_IDENT"]] = torch.eye(TILE)
        ct[G["C_E0"]][:, 0] = 1.0
        ct[G["C_L0"]][:, 0:8] = 1.0
        ct[G["C_L1"]][:, 8:16] = 1.0
        ct[G["C_B0"]][0, :] = 1.0 / 768.0
        ct[G["C_B1"]][8, :] = 1.0 / 768.0

        gln = f("enc_vlm.net.1.weight").reshape(G["VIS_T"], 1, TILE).expand(G["VIS_T"], TILE, TILE)
        bln = f("enc_vlm.net.1.bias").reshape(G["VIS_T"], 1, TILE).expand(G["VIS_T"], TILE, TILE)
        ln_t = torch.cat([gln, bln], dim=0).contiguous()

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.arena = upload_bank_striped_arena(device, arena_8, dtype=ttnn.bfloat8_b)
        self.consts = ttnn.from_torch(ct.reshape(1, 1, -1, TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self.ln = ttnn.from_torch(ln_t.reshape(1, 1, -1, TILE), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self._desc: Dict[Tuple, object] = {}
        if timings is not None:
            timings["mk_dit_prep_init_s"] = time.perf_counter() - t0

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [self.arena, self.consts, self.ln]

    def program(self, bucket: int, hvlm, ht, ht1, kv_vlm, kv_img):
        import ttnn

        gx, gy = self.grid
        x0, y0 = self.noc((0, 0))
        x1, y1 = self.noc((gx - 1, gy - 1))
        hubx, huby = self.noc((gx - 1, gy - 1))
        common = [0] * G["N_COMMON_ARGS"]
        common[G["C_ALL_X0"]:G["C_ALL_Y1"] + 1] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        common[G["C_N_ALL"]] = gx * gy
        common[G["C_HUB_X"]], common[G["C_HUB_Y"]] = hubx, huby
        common[G["C_VLM_M"]] = int(bucket) // 32
        common[G["C_EPS"]] = f32_bits(1e-5)
        common[G["C_ARENA"]] = self.arena.buffer_address()
        common[G["C_CONST"]] = self.consts.buffer_address()
        common[G["C_LN"]] = self.ln.buffer_address()
        common[G["C_HVLM"]] = hvlm.buffer_address()
        common[G["C_HT"]] = ht.buffer_address()
        common[G["C_HT1"]] = ht1.buffer_address()
        common[G["C_KVVLM"]] = kv_vlm.buffer_address()
        common[G["C_KVIMG"]] = kv_img.buffer_address()

        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        cb_specs = [
            (G["CB_W"], ttnn.bfloat8_b, T8, self.slots * G["PAGE_TILES"], False),
            (G["CB_HVLM"], ttnn.bfloat16, T16, G["VLM_T"], False),
            (G["CB_CV"], ttnn.bfloat16, T16, 2 * G["VIS_T"], False),
            (G["CB_X"], ttnn.float32, T32, G["NY_MAX"], True),
            (G["CB_STAT"], ttnn.float32, T32, G["C_MAX"], False),
            (G["CB_SUM"], ttnn.float32, T32, 2, False),
            (G["CB_STO"], ttnn.float32, T32, 1, False),
            (G["CB_TOT"], ttnn.float32, T32, 1, False),
            (G["CB_MU"], ttnn.float32, T32, 2, True),
            (G["CB_LN"], ttnn.float32, T32, 2 * G["NY_MAX"], True),
            (G["CB_OUT"], ttnn.bfloat16, T16, G["OUT_CAP"], False),
            (G["CB_CONST"], ttnn.bfloat16, T16, G["N_CONST"], False),
            (G["CB_SYNC"], ttnn.bfloat16, G["SYNC_BYTES"], 1, False),
        ]
        cbs = []
        for cid, dt, ps, cnt, u32 in cb_specs:
            if u32:
                modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cbs.append(ttnn.CBDescriptor(
                total_size=ps * cnt, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cid, data_format=dt, page_size=ps)],
            ))
        ct = [gx, self.slots] + list(ttnn.TensorAccessorArgs(self.consts).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for x in range(gx):
            col = self.cols[x]
            fx, fy = self.noc((x, 0))
            coly0, coly1 = self.noc((x, 1))[1], self.noc((x, gy - 1))[1]
            for y in range(gy):
                role = (G["R_FEED"] if y == 0 else 0) | (G["R_HUB"] if (x == gx - 1 and y == gy - 1) else 0)
                a = [0] * G["N_RT_ARGS"]
                a[G["A_ROLE"]], a[G["A_X"]], a[G["A_Y"]] = role, x, y
                a[G["A_Y0"]], a[G["A_NY"]] = col["y0"], col["ny"]
                a[G["A_KV0"]], a[G["A_NKV"]] = col["kv0"], col["nkv"]
                a[G["A_FX"]], a[G["A_FY"]] = fx, fy
                a[G["A_COLY0"]], a[G["A_COLY1"]] = coly0, coly1
                a[G["A_ROWX0"]], a[G["A_ROWX1"]] = self.noc((0, y))[0], self.noc((gx - 1, y))[0]
                a[G["A_NOCY"]] = self.noc((x, y))[1]
                a[G["A_P0"]], a[G["A_NP"]], a[G["A_PAD"]] = col["p0"], col["np"], col["pad"]
                rt[x][y] = a

        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        defines = [("DP_FID", str(fid_map[self.fidelity]))]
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

    def run(self, bucket: int, hvlm, ht, ht1, kv_vlm, kv_img):
        import ttnn

        io = [*self.persistent(), hvlm, ht, ht1, kv_vlm, kv_img]
        ttnn.generic_op(io, self.program(bucket, hvlm, ht, ht1, kv_vlm, kv_img))
        return kv_vlm, kv_img
