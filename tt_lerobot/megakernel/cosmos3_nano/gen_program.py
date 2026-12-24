"""Stage 2 (``C3N_GEN_DENOISE``) v2.1 host driver: 50/50 West/East bank-local DRAM + collision-free Dual-NoC."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import (
    Cosmos3NanoWeightsHandle,
    build_qkv_we_order,
    discover_dram_halves,
    make_base_constants_tensor,
    pack_we_banklocal_8bank_arena,
    permute_qkv_balanced_quads,
    row_bcast_tiles,
    w_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
CG_KERNELS = {r: str(KDIR / f"cg_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match cg_defs.hpp (0..28 < 32)
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_S16, CB_S32 = 0, 1, 2, 3, 4, 5
CB_O8, CB_O16, CB_O32, CB_X32, CB_SCR, CB_R, CB_D, CB_STAT = 6, 7, 8, 9, 10, 11, 12, 13
CB_Q, CB_KV, CB_SS, CB_P, CB_M, CB_OP, CB_ARENA = 14, 15, 16, 17, 18, 19, 20
CB_CONST, CB_SYNC, CB_OPD, CB_CTRL, CB_ROPE, CB_MASK_G, CB_XRES_A, CB_XRES_B, CB_RSTD = 21, 22, 23, 24, 25, 26, 27, 28, 29

ARENA_BYTES = 16 * 69_632  # 1,114,112 B (exact multiple of T8=1088, T16=2048, T32=4096)
OPD_BYTES = 256
SYNC_BYTES = 128 * 16
CTRL_BYTES = C.CTRL_TOTAL_WORDS * 4
T8, T16, T32 = 1088, 2048, 4096


def _pack_col_major_tiles(w_kn: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Nt * Kt * 32, 32]`` bf16 where tile ``c * Kt + k`` is ``W[k, c]``."""
    wt = w_tiles(w_kn.to(torch.bfloat16))  # [Kt, Nt, 32, 32]
    return wt.permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)


class C3NGenWeightsOnDevice:
    """Shared device weight arenas (50/50 West/East bank-local), runtime schedule buffers, & flow state for Stage 2."""

    def __init__(
        self,
        device,
        weights: Cosmos3NanoWeightsHandle,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        self.ncol = int(ncol)
        self.east_x, self.west_banks, self.east_banks = discover_dram_halves(device, ncol=self.ncol)
        _, self.qkv_packed = build_qkv_we_order(ncol=self.ncol, east_x=self.east_x)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Stream 36 bfp8 8-bank West/East bank-local arenas: uniform 64-tile (68 KB) pages across ALL 4 matmuls!
        self.wg: List[Any] = []
        gvec_tiles: List[torch.Tensor] = []
        for l, lay in weights.iter_gen_layers():
            w_qkv_bal = permute_qkv_balanced_quads(lay.w_qkv, ncol=self.ncol, east_x=self.east_x)
            arena = pack_we_banklocal_8bank_arena(
                [
                    (w_qkv_bal, 48, 16, 4),
                    (lay.w_o, C.D_T // 2, 32, 2),
                    (lay.w_gu, C.I_T // 4, 8, 8),
                    (lay.w_down, C.D_T // 2, 32, 2),
                ],
                ncol=self.ncol,
                east_x=self.east_x,
                west_banks=self.west_banks,
                east_banks=self.east_banks,
            )
            self.wg.append(
                registry.register(f"cg/wg_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
            gvec_tiles.append(torch.cat([row_bcast_tiles(lay.q_norm_w_scaled), row_bcast_tiles(lay.k_norm_w)], dim=0))
            del arena, w_qkv_bal, lay

        def up_bf16(name: str, t: torch.Tensor):
            return registry.register(
                name,
                ttnn.from_torch(
                    t.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=dram,
                ),
            )

        self.gvec = up_bf16("cg/gvec", torch.cat(gvec_tiles, dim=0).reshape(-1, TILE))
        self.w_v2l = up_bf16("cg/w_v2l", _pack_col_major_tiles(weights.w_vae2llm))
        self.b_v2l = up_bf16("cg/b_v2l", row_bcast_tiles(weights.b_vae2llm).reshape(-1, TILE))
        self.w_a2l = up_bf16("cg/w_a2l", _pack_col_major_tiles(weights.w_act2llm_masked))
        self.b_a2l = up_bf16("cg/b_a2l", row_bcast_tiles(weights.b_act2llm_plus_mod).reshape(-1, TILE))
        self.w_l2v = up_bf16("cg/w_l2v", _pack_col_major_tiles(weights.w_llm2vae_folded))
        self.b_l2v = up_bf16("cg/b_l2v", row_bcast_tiles(weights.b_llm2vae).reshape(-1, TILE))
        self.w_l2a = up_bf16("cg/w_l2a", _pack_col_major_tiles(weights.w_llm2act_folded))
        self.b_l2a = up_bf16("cg/b_l2a", row_bcast_tiles(weights.b_llm2act).reshape(-1, TILE))
        self.vmask = up_bf16("cg/vmask", C.build_video_noisy_mask_tiles())
        self.amask = up_bf16("cg/amask", C.build_action_noisy_mask_tiles())
        self.consts = (
            consts if consts is not None else registry.register("cg/consts", make_base_constants_tensor(device))
        )

        # Runtime mutable schedule & timestep embedding buffers (ZERO recompile & ZERO recapture!)
        self.ctrl_sched = registry.register(
            "cg/ctrl_sched",
            ttnn.from_torch(
                torch.zeros(1, C.CTRL_TOTAL_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.t_emb = registry.register(
            "cg/t_emb",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * C.D_T * TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )

        def scratch(name: str, shape: List[int], dtype, zero_init: bool = False):
            if zero_init:
                td = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
                return registry.register(
                    name,
                    ttnn.from_torch(
                        torch.zeros(shape, dtype=td),
                        dtype=dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                )
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        # Flow ODE state tensors (ALL transformer scratch lives 100% in L1!)
        self.x_vid = scratch("cg/x_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.xl_vid = scratch("cg/xl_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.m0_vid = scratch("cg/m0_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.m1_vid = scratch("cg/m1_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.x_act = scratch("cg/x_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.xl_act = scratch("cg/xl_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.m0_act = scratch("cg/m0_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.m1_act = scratch("cg/m1_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.prof = registry.register(
            "cg/prof",
            ttnn.from_torch(
                torch.zeros(1, 1024, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

    def upload_schedule(
        self,
        num_steps: int,
        *,
        sampler: str = C.DEFAULT_SAMPLER,
        sampling_shift: float = C.DEFAULT_SAMPLING_SHIFT,
        dt: Optional[float] = None,
    ) -> None:
        """Recompute & upload CTRL_SCHED + T_EMB for runtime ``(num_steps, sampler, shift, dt)``."""
        import ttnn

        timesteps, ctrl = C.build_ode_schedule(
            num_steps, sampler=sampler, sampling_shift=sampling_shift, dt=dt
        )
        t_embeds = self.weights.precompute_timestep_embeds(timesteps.tolist())  # [N, 4096] bf16
        full = torch.zeros(C.MAX_NUM_STEPS, C.D_T, TILE, TILE, dtype=torch.bfloat16)
        full[: len(timesteps)] = (
            t_embeds.reshape(len(timesteps), C.D_T, 1, TILE).expand(-1, -1, TILE, TILE)
        )
        h_ctrl = ttnn.from_torch(ctrl.contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        h_temb = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(h_ctrl, self.ctrl_sched)
        ttnn.copy_host_to_device_tensor(h_temb, self.t_emb)


class C3NGenProgram:
    """Persistent ``C3N_GEN_DENOISE`` v2.1 stage for one compiled prompt bucket & ANY runtime schedule."""

    def __init__(
        self,
        device,
        shared: C3NGenWeightsOnDevice,
        preset: C.Cosmos3NanoCompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.nkt = self.pt + C.GEN_TILES
        self.arena_bytes = ARENA_BYTES
        self.east_x = getattr(shared, "east_x", None)
        if self.east_x is None:
            self.east_x, self.west_banks, self.east_banks = discover_dram_halves(device, ncol=self.ncol)
            _, self.qkv_packed = build_qkv_we_order(ncol=self.ncol, east_x=self.east_x)
        else:
            self.west_banks = shared.west_banks
            self.east_banks = shared.east_banks
            self.qkv_packed = shared.qkv_packed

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
            self.qkv_packed[x],
        ]

    def _common_args(self, k_all, v_all, mask_g, cos_g, sin_g) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.ctrl_sched),
            addr(sh.t_emb),
            addr(sh.x_vid),
            addr(sh.xl_vid),
            addr(sh.m0_vid),
            addr(sh.m1_vid),
            addr(sh.x_act),
            addr(sh.xl_act),
            addr(sh.m0_act),
            addr(sh.m1_act),
            addr(k_all),
            addr(v_all),
            addr(mask_g),
            addr(cos_g),
            addr(sin_g),
            addr(sh.vmask),
            addr(sh.amask),
            addr(sh.w_v2l),
            addr(sh.b_v2l),
            addr(sh.w_a2l),
            addr(sh.b_a2l),
            addr(sh.w_l2v),
            addr(sh.b_l2v),
            addr(sh.w_l2a),
            addr(sh.b_l2a),
            addr(sh.gvec),
            addr(sh.consts),
            addr(sh.prof),
            *[addr(t) for t in sh.wg],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_IN08, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S32, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O32, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X32, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_SCR, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_R, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_D, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SS, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_P, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OP, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_RSTD, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=self.arena_bytes),
        ]

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        return [
            ttnn.CBDescriptor(total_size=self.arena_bytes, core_ranges=cores, format_descriptors=arena_fds),
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(CTRL_BYTES, CB_CTRL, bf16, CTRL_BYTES),
            cbd(2 * C.HD_T * T16, CB_ROPE, bf16, T16),
            cbd(self.nkt * T16, CB_MASK_G, bf16, T16),
            cbd(16 * T32, CB_XRES_A, fp32, T32),
            cbd(16 * T32, CB_XRES_B, fp32, T32),
        ]

    def program(self, k_all, v_all, mask_g, cos_g, sin_g):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            f32_bits(C.RMS_EPS),
            f32_bits(1.0 / float(C.HIDDEN_SIZE)),
            f32_bits(1.0 / float(C.HEAD_DIM)),
            self.arena_bytes,
            int(self.east_x),
            *[int(b) for b in self.west_banks],
            *[int(b) for b in self.east_banks],
            *ttnn.TensorAccessorArgs(self.shared.x_vid).get_compile_time_args(),
        ]
        common = self._common_args(k_all, v_all, mask_g, cos_g, sin_g)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [x, y, self.qkv_packed[x]]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_RSTD, CB_XRES_A, CB_XRES_B):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("C3N_NCOL", str(self.ncol)),
            ("C3N_MM_FID", str(self.preset.mm_fidelity)),
            ("C3N_ATT_FID", str(self.preset.att_fidelity)),
            ("C3N_GEN_LOFI", os.environ.get("C3N_GEN_LOFI", "1")),
            ("C3N_QKV_LOFI", os.environ.get("C3N_QKV_LOFI", "1")),
        ]
        if os.environ.get("C3N_PROF", "0") == "1":
            defines.append(("C3N_PROF", "1"))
        if os.environ.get("C3N_NO_DRAM", "0") == "1":
            defines.append(("C3N_NO_DRAM", "1"))
        if os.environ.get("C3N_NO_MATH", "0") == "1":
            defines.append(("C3N_NO_MATH", "1"))
        if os.environ.get("C3N_MAX_OPS"):
            defines.append(("C3N_MAX_OPS", os.environ["C3N_MAX_OPS"]))

        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=CG_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CG_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CG_KERNELS["trisc"],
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

    def io_tensors(self, k_all, v_all, mask_g, cos_g, sin_g) -> List:
        sh = self.shared
        return [
            k_all,
            v_all,
            mask_g,
            cos_g,
            sin_g,
            sh.ctrl_sched,
            sh.t_emb,
            sh.x_vid,
            sh.xl_vid,
            sh.m0_vid,
            sh.m1_vid,
            sh.x_act,
            sh.xl_act,
            sh.m0_act,
            sh.m1_act,
            sh.vmask,
            sh.amask,
            sh.w_v2l,
            sh.b_v2l,
            sh.w_a2l,
            sh.b_a2l,
            sh.w_l2v,
            sh.b_l2v,
            sh.w_l2a,
            sh.b_l2a,
            sh.gvec,
            sh.consts,
            sh.prof,
            *sh.wg,
        ]

    def run(self, k_all, v_all, mask_g, cos_g, sin_g) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(k_all, v_all, mask_g, cos_g, sin_g),
            self.program(k_all, v_all, mask_g, cos_g, sin_g),
        )
