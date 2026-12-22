"""Stage 2 (``C3N_GEN_DENOISE``) host driver: persistent multi-step UniPC/Euler Generation Denoising Loop."""

from __future__ import annotations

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
    make_base_constants_tensor,
    pack_pair_striped_arena,
    row_bcast_tiles,
    w_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
CG_KERNELS = {r: str(KDIR / f"cg_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match cg_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5, 6
CB_X32, CB_SCR, CB_R, CB_Q, CB_KV, CB_MSK = 7, 8, 9, 10, 11, 12
CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 13, 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_STAT, CB_CTRL = 19, 20, 21, 22, 23, 24
OPD_BYTES = 256
SYNC_BYTES = 80 * 16
CTRL_BYTES = C.CTRL_TOTAL_WORDS * 4
T8, T16, T32 = 1088, 2048, 4096


def _pack_col_major_tiles(w_kn: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Nt * Kt * 32, 32]`` bf16 where tile ``c * Kt + k`` is ``W[k, c]``."""
    wt = w_tiles(w_kn.to(torch.bfloat16))  # [Kt, Nt, 32, 32]
    return wt.permute(1, 0, 2, 3).contiguous().reshape(-1, TILE)


class C3NGenWeightsOnDevice:
    """Shared device weight arenas (streamed layer-by-layer), runtime schedule buffers, & scratch for Stage 2."""

    def __init__(
        self,
        device,
        weights: Cosmos3NanoWeightsHandle,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Stream 36 bfp8 8-bank striped arenas: [QKV, O, GU, DOWN] per layer
        self.wg: List[Any] = []
        gvec_tiles: List[torch.Tensor] = []
        for l, lay in weights.iter_gen_layers():
            arena = pack_pair_striped_arena(
                [
                    (lay.w_qkv, C.NQKV_T // 2, 16, 2),
                    (lay.w_o, C.D_T // 4, 16, 4),
                    (lay.w_gu, C.I_T // 2, 16, 4),
                    (lay.w_down, C.D_T // 2, 48, 2),
                ]
            )
            self.wg.append(
                registry.register(f"cg/wg_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
            gvec_tiles.append(torch.cat([row_bcast_tiles(lay.q_norm_w_scaled), row_bcast_tiles(lay.k_norm_w)], dim=0))
            del arena, lay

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

        # Runtime mutable schedule & timestep embedding buffers (updated with ZERO recompile & ZERO recapture!)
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

        # Flow ODE state tensors (zero-initialized cleanly at boot)
        self.x_vid = scratch("cg/x_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.xl_vid = scratch("cg/xl_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.m0_vid = scratch("cg/m0_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.m1_vid = scratch("cg/m1_vid", [C.VID_TILES * TILE, C.PATCH_DIM], ttnn.float32, zero_init=True)
        self.x_act = scratch("cg/x_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.xl_act = scratch("cg/xl_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.m0_act = scratch("cg/m0_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)
        self.m1_act = scratch("cg/m1_act", [C.ACT_TILES * TILE, C.MAX_ACTION_DIM], ttnn.float32, zero_init=True)

        # Transformer layer scratch
        g_rows = C.GEN_TILES * TILE  # 288
        self.x_g = scratch("cg/x_g", [g_rows, C.HIDDEN_SIZE], ttnn.float32)
        self.xn_g = scratch("cg/xn_g", [g_rows, C.HIDDEN_SIZE], ttnn.bfloat16)
        self.q_g = scratch("cg/q_g", [C.NUM_Q_HEADS * g_rows, C.HEAD_DIM], ttnn.bfloat16)
        self.k_g = scratch("cg/k_g", [g_rows, C.NKV_T * TILE], ttnn.bfloat16)
        self.v_g = scratch("cg/v_g", [g_rows, C.NKV_T * TILE], ttnn.bfloat16)
        self.ctx_g = scratch("cg/ctx_g", [g_rows, C.HIDDEN_SIZE], ttnn.bfloat16)
        self.h_g = scratch("cg/h_g", [g_rows, C.INTERMEDIATE_SIZE], ttnn.bfloat16)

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
    """Persistent ``C3N_GEN_DENOISE`` stage for one compiled prompt bucket & ANY runtime schedule."""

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
        # Worst L1 op: W_DOWN (768 KB in0 + 204 KB w + 16 KB s32 + 16 KB o32 = 1,004 KB)
        self.arena_bytes = 1_048_576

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
            addr(sh.x_g),
            addr(sh.xn_g),
            addr(sh.q_g),
            addr(sh.k_g),
            addr(sh.v_g),
            addr(sh.ctx_g),
            addr(sh.h_g),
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
            *[addr(t) for t in sh.wg],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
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
        cbs = [
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(CTRL_BYTES, CB_CTRL, bf16, CTRL_BYTES),
            cbd(T8, CB_W8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL, CB_D, CB_STAT):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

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
            *ttnn.TensorAccessorArgs(self.shared.x_g).get_compile_time_args(),
        ]
        common = self._common_args(k_all, v_all, mask_g, cos_g, sin_g)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [y * self.ncol + x]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PL):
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
        ]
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
            sh.x_g,
            sh.xn_g,
            sh.q_g,
            sh.k_g,
            sh.v_g,
            sh.ctx_g,
            sh.h_g,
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
            *sh.wg,
        ]

    def run(self, k_all, v_all, mask_g, cos_g, sin_g) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(k_all, v_all, mask_g, cos_g, sin_g),
            self.program(k_all, v_all, mask_g, cos_g, sin_g),
        )
