# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (GR00T_DIT) persistent ``ttnn.generic_op`` megakernel launcher (zero-recapture runtime num_steps=1..16)."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import kernel_source_digest, upload_bank_striped_arena

from ..config import ACTION_DIM_PAD, DEFAULT_NUM_STEPS, DIT_BLOCK_EPS, DIT_M_PAD, DIT_OUT_EPS, GR00TN17LayoutSpec, LAYOUT_DROID
from . import arena as A
from . import geometry as G

KDIR_LIBERO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels_libero")
KERNELS = {r: os.path.join(G.KDIR, f"gd_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
KERNELS_LIBERO = {r: os.path.join(KDIR_LIBERO, f"gd_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
TILE = 32


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class DiTMK:
    def __init__(
        self,
        device,
        host_weights: A.DiTWeightsHost,
        *,
        layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
        num_steps: int = DEFAULT_NUM_STEPS,
        fidelity: str = "HiFi2",
        mlp_fidelity: str = "LoFi",
        defines: Sequence[Tuple[str, str]] = (),
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.layout_spec = layout_spec
        self.is_libero = layout_spec.layout == "libero_sim"
        self._kdir = KDIR_LIBERO if self.is_libero else G.KDIR
        self._kernels = KERNELS_LIBERO if self.is_libero else KERNELS
        self.host_weights = host_weights
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        if G.cb_bytes() > G.CB_LIMIT:
            raise ValueError(f"GR00T_DIT CBs {G.cb_bytes()} B > {G.CB_LIMIT}")
        self.fidelity = str(fidelity)
        self.mlp_fidelity = str(mlp_fidelity)
        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        self.defines = list(defines) + [
            ("GD_FID", str(fid_map[self.fidelity])),
            ("GD_MLP_FID", str(fid_map[self.mlp_fidelity])),
        ]

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        dram = ttnn.DRAM_MEMORY_CONFIG
        up_bf16 = lambda t: ttnn.from_torch(
            t.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )

        # 1. 100% 8-bank balanced continuous bfp8 weight arena
        w8_t, self.core_plan = host_weights.build_w8_arena()
        self.w8_arena = upload_bank_striped_arena(device, w8_t, dtype=ttnn.bfloat8_b)
        self.arena_bytes_per_step = int(w8_t.shape[0] * w8_t.shape[1] * G.T8)
        t1 = time.perf_counter()

        # 2. Compact per-worker biases + dynamic AdaLN schedule + 64B ctrl_buf
        self.biases = up_bf16(host_weights.build_compact_biases())
        self.ada = ttnn.allocate_tensor_on_device(
            ttnn.Shape([G.D_T * G.ADA_TILES * TILE, TILE]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            dram,
        )
        self.ctrl_buf = ttnn.from_torch(
            torch.zeros((1, 16), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.consts = up_bf16(A.const_tiles())
        self.sa_mask = up_bf16(A.self_attn_mask_tensor().reshape(1, 1, DIT_M_PAD, DIT_M_PAD))
        self.out_mask = up_bf16(A.action_output_mask_tensor().reshape(1, 1, DIT_M_PAD, ACTION_DIM_PAD))

        # 3. Boot-resident StateEncoder W1/W2, ActionEncoder W1, pos_emb, ActionDecoder W2 + b_dec2
        # se_w1 [160, 1024] -> [32 cols, 5 k, 32, 32] -> [32*5*32, 32]
        se_w1_t = A.tile_grid(host_weights.se_w1).permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)
        self.se_w1 = up_bf16(se_w1_t)
        se_w2_t = A.tile_grid(host_weights.se_w2).permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)
        self.se_w2 = up_bf16(se_w2_t)
        ae_w1_t = A.tile_grid(host_weights.ae_w1).permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)
        self.ae_w1 = up_bf16(ae_w1_t)
        pos_t = A.tile_grid(host_weights.pos_emb).permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)
        self.pos_emb = up_bf16(pos_t)
        # ActionDec W2 [1024, 160] -> [5 cols, 32 k, 32, 32] + 5 row-bcast bias tiles
        dec_w2_t = A.tile_grid(host_weights.dec_w2).permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)
        dec_b2_t = A.row_bcast_tiles(host_weights.dec_b2).reshape(-1, TILE)
        self.dec_w2 = up_bf16(torch.cat([dec_w2_t, dec_b2_t], dim=0))

        self.num_steps = int(num_steps)
        self.upload_step_schedule(self.num_steps)

        if timings is not None:
            timings["mk_dit_pack_upload_s"] = t1 - t0
            timings["mk_dit_init_s"] = time.perf_counter() - t0
        self._desc: Dict[Tuple, object] = {}

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def upload_step_schedule(self, num_steps: int) -> None:
        """Update compact AdaLN/b2_step table & 64B ctrl_buf in fixed-address DRAM (ZERO recompile, ZERO trace recapture!)."""
        import ttnn

        if not 1 <= int(num_steps) <= G.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{G.MAX_NUM_STEPS}")
        self.num_steps = int(num_steps)
        ada_t = self.host_weights.build_adaln_compact(self.num_steps)
        host_a = ttnn.from_torch(ada_t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_a, self.ada)

        ctrl = torch.zeros((1, 16), dtype=torch.int32)
        ctrl[0, 0] = self.num_steps
        dt_u32 = f32_bits(1.0 / float(self.num_steps))
        ctrl[0, 1] = dt_u32 if dt_u32 < (1 << 31) else (dt_u32 - (1 << 32))
        host_c = ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_c, self.ctrl_buf)

    def persistent(self) -> List:
        return [
            self.w8_arena,
            self.biases,
            self.ada,
            self.ctrl_buf,
            self.consts,
            self.sa_mask,
            self.out_mask,
            self.se_w1,
            self.se_w2,
            self.ae_w1,
            self.pos_emb,
            self.dec_w2,
        ]

    def common_args(self, state, noise, ct_mask, kv_img, kv_txt, out) -> List[int]:
        gx, gy = self.grid
        c = [0] * G.N_COMMON_ARGS
        c[G.C_H3_X], c[G.C_H3_Y] = self.noc((10, 9))
        c[G.C_H0_X], c[G.C_H0_Y] = self.noc((10, 8))
        c[G.C_H1_X], c[G.C_H1_Y] = self.noc((10, 7))
        c[G.C_H4_X], c[G.C_H4_Y] = self.noc((10, 6))
        c[G.C_H2_X], c[G.C_H2_Y] = self.noc((10, 5))
        c[G.C_RALL_X0 : G.C_RALL_X0 + 4] = G.rect_coords(self.noc, (0, 0), (gx - 1, gy - 1))
        c[G.C_ROWN_X0 : G.C_ROWN_X0 + 4] = G.rect_coords(self.noc, (0, 0), (7, 5))
        c[G.C_RDEC_X0 : G.C_RDEC_X0 + 4] = G.rect_coords(self.noc, (0, 0), (7, 3))
        c[G.C_R64_X0 : G.C_R64_X0 + 4] = G.rect_coords(self.noc, (0, 0), (7, 7))
        c[G.C_R100_X0 : G.C_R100_X0 + 4] = G.rect_coords(self.noc, (0, 0), (9, 9))
        c[G.C_R16_X0 : G.C_R16_X0 + 4] = G.rect_coords(self.noc, (8, 0), (9, 7))
        c[G.C_R32B_X0 : G.C_R32B_X0 + 4] = G.rect_coords(self.noc, (0, 6), (7, 9))

        c[G.C_CTRL] = self.ctrl_buf.buffer_address()
        c[G.C_W8] = self.w8_arena.buffer_address()
        c[G.C_BIAS] = self.biases.buffer_address()
        c[G.C_ADA] = self.ada.buffer_address()
        c[G.C_CONST] = self.consts.buffer_address()
        c[G.C_STATE] = state.buffer_address()
        c[G.C_SE_W1] = self.se_w1.buffer_address()
        c[G.C_SE_W2] = self.se_w2.buffer_address()
        c[G.C_AE_W1] = self.ae_w1.buffer_address()
        c[G.C_POSEMB] = self.pos_emb.buffer_address()
        c[G.C_DEC_W2] = self.dec_w2.buffer_address()
        c[G.C_NOISE] = noise.buffer_address()
        c[G.C_OUTMASK] = self.out_mask.buffer_address()
        c[G.C_CT_MSK] = ct_mask.buffer_address()
        c[G.C_SA_MSK] = self.sa_mask.buffer_address()
        c[G.C_KV_IMG] = kv_img.buffer_address()
        c[G.C_KV_TXT] = kv_txt.buffer_address()
        c[G.C_OUT] = out.buffer_address()
        c[G.C_EPS_BLK] = f32_bits(DIT_BLOCK_EPS)
        c[G.C_EPS_OUT] = f32_bits(DIT_OUT_EPS)
        c[G.C_N_ALL] = gx * gy
        return c

    def program(self, state, noise, ct_mask, kv_img, kv_txt, out):
        import ttnn

        common = self.common_args(state, noise, ct_mask, kv_img, kv_txt, out)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in G.cb_table():
            fds = []
            for cb_id, f, page, unpack32 in cb.cb_ids:
                fds.append(
                    ttnn.CBFormatDescriptor(
                        buffer_index=cb_id, data_format=fmt[f], page_size=page if f != "raw" else cb.total_bytes
                    )
                )
                if unpack32:
                    modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cbs.append(ttnn.CBDescriptor(total_size=cb.total_bytes, core_ranges=cores, format_descriptors=fds))

        ct = list(ttnn.TensorAccessorArgs(self.biases).get_compile_time_args())
        args = G.core_args(gx, gy, self.noc, self.core_plan)
        rt = ttnn.RuntimeArgs()
        for x in range(gx):
            for y in range(gy):
                rt[x][y] = args[(x, y)]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity),
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        kver = kernel_source_digest(
            [os.path.join(self._kdir, "gd_defs.hpp"), os.path.join(self._kdir, "gd_dm.hpp"), *self._kernels.values()]
        )
        defines = [("GD_N_RT_ARGS", str(G.N_RT_ARGS)), ("GD_KVER", f"0x{kver[:8]}")] + self.defines
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=self._kernels["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=self._kernels["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=self._kernels["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, state, noise, ct_mask, kv_img, kv_txt, out):
        import ttnn

        io = [*self.persistent(), state, noise, ct_mask, kv_img, kv_txt, out]
        ttnn.generic_op(io, self.program(state, noise, ct_mask, kv_img, kv_txt, out))
        return out
