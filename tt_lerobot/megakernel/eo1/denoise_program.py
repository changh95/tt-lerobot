"""Stage 3 (``EO1_DENOISE_LOOP``) host driver: Zero-Global-Barrier Shared-Arena 36L Flow-Matching Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .prefix_program import EO1BackboneWeightsOnDevice
from .weights import (
    EO1FoldedWeights,
    pack_we_banklocal_8bank_arena,
    split_we,
    w_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
ED_KERNELS = {r: str(KDIR / f"ed_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ed_defs.hpp (30 CBs: 0..29)
CB_W8, CB_IN0, CB_IN08, CB_K_PREF, CB_V_PREF = 0, 1, 2, 3, 4
CB_Q, CB_MSK, CB_SS, CB_P, CB_M, CB_PL, CB_OP, CB_D = 5, 6, 7, 8, 9, 10, 11, 12
CB_O16, CB_O32, CB_O8, CB_XRES, CB_RSTD, CB_RED = 13, 14, 15, 16, 17, 18
CB_XT, CB_BIAS, CB_TD, CB_ROPE, CB_BOOTW, CB_CONST = 19, 20, 21, 22, 23, 24
CB_CTRL, CB_SYNC, CB_GAM, CB_BOUT, CB_SCRATCH = 25, 26, 27, 28, 29

# Role bits (must match ed_defs.hpp)
R_ALL88   = 1 << 0
R_OWNER   = 1 << 1
R_QKV     = 1 << 2
R_Q       = 1 << 3
R_K       = 1 << 4
R_V       = 1 << 5
R_COLLEAD = 1 << 6
R_PHUB    = 1 << 7
R_KVK     = 1 << 8
R_KVV     = 1 << 9
R_H0      = 1 << 10
R_H1      = 1 << 11
R_H2      = 1 << 12

T8, T16, T32 = 1088, 2048, 4096
PAGE_TILES = 64
GAM_BYTES = 24_576
SYNC_BYTES = 2048
CTRL_BYTES = 64


def _split_col_n(total: int, y: int) -> int:
    return total // 8 + (1 if y < (total % 8) else 0)


def _pack_owner_bootw(weights: EO1FoldedWeights) -> torch.Tensor:
    """Pack per-owner ``[w_act_in_folded(2), w_act_out_folded(2)]`` -> ``[32 * 4 * 32, 32]`` bf16 TILE."""
    win = w_tiles(weights.w_act_in_folded)    # [1, 64, 32, 32]
    wout = w_tiles(weights.w_act_out_folded)  # [64, 1, 32, 32]
    tiles: List[torch.Tensor] = []
    for owner_id in range(C.L_DP):
        c0 = owner_id * 2
        tiles.extend([win[0, c0], win[0, c0 + 1], wout[c0, 0], wout[c0 + 1, 0]])
    return torch.stack(tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous()


def _pack_b_act_out_tile(b_act_out_32: torch.Tensor) -> torch.Tensor:
    """Row-broadcast ``b_act_out_folded [32]`` fp32 into ``[32, 32]`` fp32 TILE."""
    return b_act_out_32.float().reshape(1, TILE).expand(TILE, TILE).contiguous()


class EO1DenoiseSharedOnDevice:
    """Shared Stage 3 flow-head weights, runtime ctrl_buf, step biases, & IO buffers (reuses Stage 2's 3.01 GB wl!)."""

    def __init__(
        self,
        device,
        backbone: EO1BackboneWeightsOnDevice,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.backbone = backbone
        self.weights = backbone.weights
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Tiny 4.46 MB 8-bank bfp8 action_time_mlp_out arena (exact same ng=32, pc=32, ct=2 layout as W_O!)
        wt_arena, _ = pack_we_banklocal_8bank_arena(
            [(self.weights.w_time_out, C.L_DP, 32, 2, None)],
            ncol=backbone.ncol,
            east_x=backbone.east_x,
            west_banks=backbone.west_banks,
            east_banks=backbone.east_banks,
            dtype=torch.bfloat16,
            exact_half=True,
        )
        self.w_time_out = registry.register(
            "ed/w_time_out", upload_bank_striped_arena(device, wt_arena, dtype=ttnn.bfloat8_b)
        )
        self.b_time_out = registry.register(
            "ed/b_time_out",
            ttnn.from_torch(
                self.weights.b_time_out.reshape(C.L_D, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bootw = registry.register(
            "ed/bootw",
            ttnn.from_torch(
                _pack_owner_bootw(self.weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.b_out = registry.register(
            "ed/b_out",
            ttnn.from_torch(
                _pack_b_act_out_tile(self.weights.b_act_out_folded),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # Runtime mutable buffers (fixed-address DRAM -> ZERO trace recapture!)
        self.ctrl = registry.register(
            "ed/ctrl",
            ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.b_step = registry.register(
            "ed/b_step",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.L_D, TILE]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, dram
            ),
        )
        self.act_rope = registry.register(
            "ed/act_rope",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([8 * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.act_ktab = registry.register(
            "ed/act_ktab",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.L_DEPTH * C.L_HKV * C.L_HD * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.noise = registry.register(
            "ed/noise",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self.out = registry.register(
            "ed/out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self._last_steps: Optional[int] = None

    def update_runtime_steps(self, num_steps: int) -> None:
        """Update 64B ``ctrl`` [num_steps, dt_bits] & ``b_step`` in fixed-address DRAM (ZERO trace recapture!)."""
        import ttnn

        n = int(num_steps)
        if not 1 <= n <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside 1..{C.MAX_NUM_STEPS}")
        if self._last_steps == n:
            return
        dt = -1.0 / float(n)
        ctrl = torch.zeros(1, 16, dtype=torch.int32)
        ctrl[0, 0] = n
        ctrl[0, 1] = np.int32(np.uint32(f32_bits(dt)))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.ctrl
        )
        bs = self.weights.precompute_step_biases(n)  # [n, 2048] bf16
        full = torch.zeros(C.MAX_NUM_STEPS, C.L_D, TILE, dtype=torch.bfloat16)
        full[:n] = bs.reshape(n, C.L_D, TILE)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.b_step,
        )
        self._last_steps = n

    def upload_noise(self, noise_16_32: torch.Tensor) -> None:
        """Upload starting standard-normal noise ``[1, 16, 32]`` or ``[16, 32]`` fp32 into ``[32, 32]`` tile."""
        import ttnn

        nz = noise_16_32.detach().float().cpu()
        if nz.ndim == 3:
            nz = nz[0]
        buf = torch.zeros(TILE, TILE, dtype=torch.float32)
        h = min(nz.shape[0], C.CHUNK_SIZE)
        w = min(nz.shape[1], C.MAX_ACTION_DIM)
        buf[:h, :w] = nz[:h, :w]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(buf.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.noise
        )


class EO1DenoiseProgram:
    """Persistent Stage 3 (``EO1_DENOISE_LOOP``) program for one compiled prompt bucket (256, 384, or 512)."""

    def __init__(
        self,
        device,
        shared: EO1DenoiseSharedOnDevice,
        preset: C.EO1CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.backbone = shared.backbone
        self.preset = preset
        self.ncol = preset.grid_x
        self.east_x = self.backbone.east_x
        self.pt = preset.pt
        self.nkt = self.pt + 1
        self.w8_slots = 4  # Depth-4 continuous trid ring + 704 KiB bf16 H CB_SCRATCH fits all buckets 256/384/512!

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

        # Discover exact logical coordinates of R_OWNER, R_Q(g=0), R_Q(g=1), R_K(0..1), R_V(0..1)
        self._owners: Dict[Tuple[int, int], int] = {}
        self._qkv_h: Dict[Tuple[int, int], int] = {}
        self._q_coords: Dict[int, List[Tuple[int, int]]] = {0: [], 1: []}
        self._rk_coord: Dict[int, Tuple[int, int]] = {}
        self._rv_coord: Dict[int, Tuple[int, int]] = {}
        max_owner_y = 0
        max_qkv_y = 0
        for x in range(self.ncol):
            p0_o, np_o = split_we(C.L_DP, x, self.ncol, self.east_x, exact_half=True)
            for y in range(np_o):
                self._owners[(x, y)] = p0_o + y
                max_owner_y = max(max_owner_y, y)
            p0_q, np_q = split_we(C.L_NQKV_Q, x, self.ncol, self.east_x, exact_half=True)
            for y in range(np_q):
                h = p0_q + y
                self._qkv_h[(x, y)] = h
                max_qkv_y = max(max_qkv_y, y)
                if h < C.L_HQ:
                    self._q_coords[h >> 3].append((x, y))
                elif h < C.L_HQ + C.L_HKV:
                    self._rk_coord[h - C.L_HQ] = (x, y)
                else:
                    self._rv_coord[h - C.L_HQ - C.L_HKV] = (x, y)
        assert len(self._owners) == C.L_DP and len(self._qkv_h) == C.L_NQKV_Q
        assert len(self._q_coords[0]) == 8 and len(self._q_coords[1]) == 8
        self._max_owner_y = max_owner_y
        self._max_qkv_y = max_qkv_y

        # Verify R_K(g) and R_V(g) are strictly outside their target Q bounding boxes (no multicast loopback!)
        for g in (0, 1):
            xs = [p[0] for p in self._q_coords[g]]
            ys = [p[1] for p in self._q_coords[g]]
            rx0, rx1, ry0, ry1 = min(xs), max(xs), min(ys), max(ys)
            for sender in (self._rk_coord[g], self._rv_coord[g]):
                assert not (rx0 <= sender[0] <= rx1 and ry0 <= sender[1] <= ry1), (g, sender, (rx0, ry0, rx1, ry1))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int], ndst: Optional[int] = None) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        cnt = ndst if ndst is not None else (abs(hi[0] - lo[0]) + 1) * (abs(hi[1] - lo[1]) + 1)
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]), int(cnt)]

    def _qrect(self, g: int) -> List[int]:
        xs = [p[0] for p in self._q_coords[g]]
        ys = [p[1] for p in self._q_coords[g]]
        return self._rect((min(xs), min(ys)), (max(xs), max(ys)))

    def _role_of(self, x: int, y: int) -> int:
        r = 0
        if y < 8:
            r |= R_ALL88
            if y == 0:
                r |= R_COLLEAD
        if (x, y) in self._owners:
            r |= R_OWNER
        if (x, y) in self._qkv_h:
            h = self._qkv_h[(x, y)]
            r |= R_QKV
            if h < C.L_HQ:
                r |= R_Q
            elif h < C.L_HQ + C.L_HKV:
                r |= R_K
            else:
                r |= R_V
        if y == 8:
            if x < 4:
                r |= R_PHUB
            elif x in (4, 6):
                r |= R_KVK
            elif x in (5, 7):
                r |= R_KVV
        if y == 9:
            if x == self.ncol - 1:
                r |= R_H0
            elif x == self.ncol - 2:
                r |= R_H1
            elif x == self.ncol - 3:
                r |= R_H2
        return r

    def _core_args(self, x: int, y: int) -> List[int]:
        role = self._role_of(x, y)
        oid = self._owners.get((x, y), 0)
        qh = self._qkv_h.get((x, y), 0)
        if role & R_KVK:
            qh = 0 if x == 4 else 1
        elif role & R_KVV:
            qh = 0 if x == 5 else 1

        if role & R_OWNER:
            phub_idx = oid // 8
            phub_slot = oid % 8
            phub_xy = self._noc[(phub_idx, 8)]
        elif role & R_PHUB:
            phub_slot = x
            phub_xy = self._noc[(self.ncol - 1, 9)]
        else:
            phub_slot = 0
            phub_xy = (0, 0)

        coll = self._noc[(x, 0)]
        left = self._noc[(max(x - 1, 0), 0)]
        if role & R_Q:
            g = qh >> 3
            kvk = self._noc[(4 if g == 0 else 6, 8)]
            kvv = self._noc[(5 if g == 0 else 7, 8)]
            rk = self._noc[self._rk_coord[g]]
            rv = self._noc[self._rv_coord[g]]
        else:
            kvk = kvv = rk = rv = (0, 0)

        return [
            role, x, y, oid, qh,
            phub_xy[0], phub_xy[1], phub_slot,
            coll[0], coll[1], left[0], left[1],
            kvk[0], kvk[1], kvv[0], kvv[1], rk[0], rk[1], rv[0], rv[1],
        ]

    def _common_args(self, k_all, v_all, den_mask) -> List[int]:
        sh = self.shared
        bb = self.backbone
        addr = lambda t: int(t.buffer_address())
        h0 = self._noc[(self.ncol - 1, 9)]
        h1 = self._noc[(self.ncol - 2, 9)]
        h2 = self._noc[(self.ncol - 3, 9)]
        return [
            addr(k_all),
            addr(v_all),
            addr(den_mask),
            addr(sh.act_rope),
            addr(sh.act_ktab),
            addr(bb.gam),
            addr(bb.bvec),
            addr(sh.b_step),
            addr(sh.b_time_out),
            addr(sh.bootw),
            addr(sh.b_out),
            addr(sh.noise),
            addr(sh.out),
            addr(sh.ctrl),
            addr(bb.consts),
            addr(sh.w_time_out),
            *[addr(t) for t in bb.wl],
            h0[0], h0[1], h1[0], h1[1], h2[0], h2[1],
            *self._rect((0, 0), (self.ncol - 1, self._max_owner_y)),
            *self._rect((0, 0), (self.ncol - 1, self._max_qkv_y)),
            *self._rect((0, 0), (self.ncol - 1, 7)),
            *self._qrect(0),
            *self._qrect(1),
            *self._rect((0, 0), (self.ncol - 1, 9), ndst=self.ncol * 10 - 1),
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
        return [
            cbd(self.w8_slots * PAGE_TILES * T8, CB_W8, bfp8, T8),
            cbd(C.L_D * T16, CB_IN0, bf16, T16),
            cbd(T16, CB_IN08, bf16, T16),       # re-pointed at boot into CB_SCRATCH (352 bf16 tiles = 704 KiB!)
            cbd(T16, CB_K_PREF, bf16, T16),     # re-pointed at boot into CB_SCRATCH
            cbd(T16, CB_V_PREF, bf16, T16),     # re-pointed at boot into CB_SCRATCH
            cbd(T16, CB_Q, bf16, T16),          # re-pointed at boot into CB_SCRATCH
            cbd(self.nkt * T16, CB_MSK, bf16, T16),
            cbd(T16, CB_SS, bf16, T16),         # re-pointed at boot into CB_SCRATCH
            cbd(T16, CB_P, bf16, T16),          # re-pointed at boot into CB_SCRATCH
            cbd(T16, CB_M, bf16, T16),          # re-pointed at boot into CB_SCRATCH
            cbd(T32, CB_PL, fp32, T32),         # re-pointed at boot into CB_SCRATCH
            cbd(T16, CB_OP, bf16, T16),         # re-pointed at boot into CB_SCRATCH
            cbd(T16, CB_D, bf16, T16),          # re-pointed at boot into CB_SCRATCH
            cbd(4 * T16, CB_O16, bf16, T16),
            cbd(4 * T32, CB_O32, fp32, T32),
            cbd(6 * T16, CB_O8, bf16, T16),     # bf16 W_GU output!
            cbd(2 * T32, CB_XRES, fp32, T32),
            cbd(1 * T32, CB_RSTD, fp32, T32),
            cbd(8 * T32, CB_RED, fp32, T32),
            cbd(1 * T16, CB_XT, bf16, T16),
            cbd(4 * T16, CB_BIAS, bf16, T16),
            cbd(4 * T16, CB_TD, bf16, T16),
            cbd(8 * T16, CB_ROPE, bf16, T16),
            cbd(4 * T16, CB_BOOTW, bf16, T16),
            cbd(5 * T16, CB_CONST, bf16, T16),
            cbd(CTRL_BYTES, CB_CTRL, bf16, CTRL_BYTES),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(GAM_BYTES, CB_GAM, bf16, GAM_BYTES),
            cbd(1 * T32, CB_BOUT, fp32, T32),
            cbd(C.L_I * T16, CB_SCRATCH, bf16, C.L_I * T16),
        ]

    def program(self, k_all, v_all, den_mask):
        import ttnn

        bb = self.backbone
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            bb.max_pt,
            self.w8_slots,
            f32_bits(C.L_NORM_EPS),
            f32_bits(1.0 / float(C.L_HIDDEN)),
            bb.off_o,
            bb.off_gu,
            bb.off_down,
            *bb.west_banks,
            *bb.east_banks,
            *ttnn.TensorAccessorArgs(k_all).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(bb.gam).get_compile_time_args(),
        ]
        common = self._common_args(k_all, v_all, den_mask)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            _, np_gu = split_we(C.L_GU_Q, x, self.ncol, self.east_x, exact_half=True)
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                role = self._role_of(x, y)
                qn = _split_col_n(np_gu, y) if y < 8 else 0
                rt_t[x][y] = [role, qn]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_XRES, CB_RSTD, CB_PL, CB_BOUT):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("EO1_NCOL", str(self.ncol)),
            ("EO1_EAST_X", str(self.east_x)),
            ("EO1_MM_FID", str(self.preset.mm_fidelity)),
            ("EO1_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=ED_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=ED_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=ED_KERNELS["trisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt_t,
                common_runtime_args=[],
                config=cc,
            ),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=cores, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(self, k_all, v_all, den_mask) -> List[Any]:
        sh = self.shared
        bb = self.backbone
        return [
            k_all,
            v_all,
            den_mask,
            sh.act_rope,
            sh.act_ktab,
            bb.gam,
            bb.bvec,
            sh.b_step,
            sh.b_time_out,
            sh.bootw,
            sh.b_out,
            sh.noise,
            sh.out,
            sh.ctrl,
            bb.consts,
            sh.w_time_out,
            *bb.wl,
        ]

    def run(self, k_all, v_all, den_mask) -> Any:
        import ttnn

        ttnn.generic_op(self.io_tensors(k_all, v_all, den_mask), self.program(k_all, v_all, den_mask))
        return self.shared.out
