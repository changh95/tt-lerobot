# SPDX-License-Identifier: Apache-2.0
"""``LongWAMTPMegakernel``: Multi-Chip Tensor-Parallel (``TP=2`` ``1x2`` & ``TP=4`` ``1x4`` Ring) Long-WAM Host.

Four modular persistent ``ttnn.generic_op`` mesh stages captured into ONE sealed Metal trace (plus
per-stage traces for isolated profiling) inside a sealed ``MeshPersistentBufferRegistry`` (~3.8 GB/chip on TP=2!):
  1. ``LW_VAE_ENC_TP``       : 3D Causal T=13 Wan2.2 VAE Encoder + Fused QuantConv/Std/Patchify -> 392 clean tokens
  2. ``LW_CLEAN_PREFILL_TP`` : Proprio + TextEmb + 30L Head-Sharded Cross-KV + 30L TP-Sharded Clean 5B Video DiT
  3. ``LW_VIDEO_IMAGINE_TP`` : Runtime ``imagine_steps`` (0..8) Euler loop on Future 2 frames + final KV cache pass
  4. ``LW_ACTION_LOOP_TP``   : 30L TP-Sharded ActionExpert (80 tok, L1-resident residual, fp32 Fabric AR) x ``num_steps``
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import TILE, resolve_dispatch_profile
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    close_tp_mesh,
    discover_mesh_dram_halves,
    open_tp_mesh,
    pinned_threads,
    relax_dispatch_affinity,
)
from tt_lerobot.megakernel.longwam import config as C
from tt_lerobot.megakernel.longwam.preprocess import (
    HostUMT5TextCache,
    ImageLike,
    make_action_noise,
    make_future_noise_tokens,
    normalize_state_minmax,
    postprocess_actions_longwam,
    prepare_frame_patchified_1,
)
from tt_lerobot.megakernel.longwam.weights import LongWAMFoldedWeights, load_longwam_weights
from .action_program import LongWAMTPActionLoopProgram, LongWAMTPActionWeightsOnDevice
from .config import (
    LongWAMTPCompiledPreset,
    longwam_tp_kernel_digest,
    make_tp_preset,
    tp_preset_metadata_dict,
)
from .vae_program import LongWAMTPVAEEncProgram, LongWAMTPVAEWeightsOnDevice, make_shared_constants_mesh
from .video_program import LongWAMTPVideoStageProgram, LongWAMTPVideoWeightsOnDevice


@dataclass
class LongWAMTPPrediction:
    actions: np.ndarray        # [80, 7] unnormalized + gripper-toggled float32
    actions_norm: np.ndarray   # [80, 7] model-normalized float32
    num_steps: int
    imagine_steps: int
    tp_size: int
    preprocess_ms: float
    upload_ms: float
    device_ms: float
    total_ms: float
    cross_chip_max_diff: float = 0.0


class LongWAMTPMegakernel:
    """Multi-chip Tensor-Parallel (``TP in {2, 4}``) 4-stage persistent Blackhole megakernel for Long-WAM."""

    def __init__(
        self,
        mesh: Any,
        weights: LongWAMFoldedWeights,
        *,
        tp_size: Optional[int] = None,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        imagine_sigma: float = C.DEFAULT_IMAGINE_SIGMA,
        flow_shift: float = C.DEFAULT_FLOW_SHIFT,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        vae_tp: Optional[bool] = None,
        dispatch: Optional[str] = None,
        relax_affinity: bool = True,
        keep_threads: Sequence[int] = (),
        warmup: bool = True,
        lazy_text_encoder: bool = True,
    ) -> None:
        import ttnn

        self.mesh = mesh
        self.device = mesh
        self.weights = weights

        mesh_shape = tuple(mesh.shape)
        inferred_tp = int(mesh_shape[1]) if len(mesh_shape) == 2 and mesh_shape[0] == 1 else int(mesh.get_num_devices())
        self.tp_size = int(tp_size if tp_size is not None else inferred_tp)
        if self.tp_size not in (2, 4) or mesh_shape != (1, self.tp_size):
            raise ValueError(f"Expected 1 x {self.tp_size} mesh for TP in (2, 4), got shape={mesh_shape}")

        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10
        self.n_action_steps = C.N_ACTION_STEPS

        env_mf = os.environ.get("LW_MM_FID")
        env_af = os.environ.get("LW_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.vae_tp = bool(vae_tp if vae_tp is not None else (self.tp_size in (2, 4)))
        self.preset: LongWAMTPCompiledPreset = make_tp_preset(
            tp_size=self.tp_size,
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
            vae_tp=self.vae_tp,
        )
        self.runtime = C.LongWAMRuntimeRequest(
            num_steps=int(num_steps),
            imagine_steps=int(imagine_steps),
            imagine_sigma=float(imagine_sigma),
            flow_shift=float(flow_shift),
            seed=C.DEFAULT_INFERENCE_SEED,
        )
        self.kernel_digest = longwam_tp_kernel_digest()
        self.halves = discover_mesh_dram_halves(mesh, ncol=self.grid_x)

        # Allocate EVERY persistent mesh buffer across ALL 4 stages BEFORE trace capture!
        self.registry = MeshPersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.consts = self.registry.register(
            "shared/consts", make_shared_constants_mesh(mesh), require_uniform=True
        )

        def alloc_io(name: str, shape: List[int], dt):
            return self.registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, mesh, dram),
                require_uniform=True,
            )

        self.pix_in = alloc_io("io/pix_in", [C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 32], ttnn.bfloat16)
        self.clean_tokens = alloc_io("io/clean_tokens", [C.CLEAN_MT * TILE, C.V_HIDDEN], ttnn.bfloat16)
        self.text_in = alloc_io("io/text_in", [C.TEXT_LEN, C.TEXT_DIM], ttnn.bfloat16)
        self.state_in = alloc_io("io/state_in", [TILE, TILE], ttnn.bfloat16)
        self.future_noise_in = alloc_io("io/future_noise_in", [C.FUTURE_MT * TILE, C.V_PATCH_DIM], ttnn.float32)
        self.action_noise_in = alloc_io("io/action_noise_in", [C.ACTION_MT * TILE, TILE], ttnn.float32)
        self.actions_out = alloc_io("io/actions_out", [C.ACTION_MT * TILE, TILE], ttnn.float32)

        # Stage 1: LW_VAE_ENC_TP (Phase 2: 1-row H-halo spatial-height-parallel on TP=2!)
        self.vae_shared = LongWAMTPVAEWeightsOnDevice(
            mesh, weights, self.registry, tp_size=self.tp_size, ncol=self.grid_x, vae_tp=self.vae_tp
        )
        self.vae_prog = LongWAMTPVAEEncProgram(mesh, self.vae_shared, self.preset)

        # Stages 2 & 3: LW_CLEAN_PREFILL_TP & LW_VIDEO_IMAGINE_TP (sharing ONE 2.31 GB/chip TP arena!)
        self.vid_shared = LongWAMTPVideoWeightsOnDevice(
            mesh, weights, self.registry, tp_size=self.tp_size, ncol=self.grid_x, consts=self.consts
        )
        self.vid_shared.ensure_imagine_schedule(
            self.runtime.imagine_steps, self.runtime.imagine_sigma, self.runtime.flow_shift
        )
        self.clean_prog = LongWAMTPVideoStageProgram(
            mesh, self.vid_shared, self.preset, self.registry, is_imagine=False
        )
        self.imagine_prog = LongWAMTPVideoStageProgram(
            mesh, self.vid_shared, self.preset, self.registry, is_imagine=True, corexy=self.clean_prog.corexy
        )

        # Stage 4: LW_ACTION_LOOP_TP (30L TP-sharded ActionExpert, 0.44 GB/chip on TP=2!)
        self.act_shared = LongWAMTPActionWeightsOnDevice(
            mesh, weights, self.registry, tp_size=self.tp_size, ncol=self.grid_x, consts=self.consts
        )
        self.act_shared.ensure_schedule(self.runtime.num_steps, self.runtime.flow_shift)
        self.act_prog = LongWAMTPActionLoopProgram(mesh, self.act_shared, self.preset, self.registry)

        self.text_cache = HostUMT5TextCache(weights.snapshot_dir, lazy=lazy_text_encoder)
        self._resident_prompt: Optional[str] = None
        self._host_text_ttnn_cache: Dict[str, Any] = {}
        self._noise_cache: Dict[int, Tuple[Any, Any]] = {}
        self._resident_noise_seed: Optional[int] = None

        self._frames: deque[torch.Tensor] = deque(maxlen=C.PAST_OBS_STEPS + 1)
        self._pix13_buf = torch.zeros(C.VAE_IN_FRAMES, C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16)
        self._pix13_slot_ids: List[int] = [0] * C.VAE_IN_FRAMES
        self._st_pad_buf = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        self._last_instruction: Optional[str] = None

        self.traces: Dict[str, Any] = {}
        self._owns_mesh = False
        self._prev_fabric = None
        self._relax_affinity = bool(relax_affinity)
        self._keep_threads = frozenset(keep_threads)
        if self._relax_affinity:
            relax_dispatch_affinity(self._keep_threads)
        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
        *,
        tp_size: int = 2,
        mesh: Any = None,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "LongWAMTPMegakernel":
        weights = load_longwam_weights(repo_or_dir)
        own_mesh = mesh is None
        keep = pinned_threads()
        prev_fabric = None
        if own_mesh:
            mesh, prev_fabric = open_tp_mesh(tp_size, dispatch=dispatch)
        try:
            inst = cls(mesh, weights, tp_size=tp_size, dispatch=dispatch, keep_threads=keep, **kwargs)
        except BaseException:
            if own_mesh:
                close_tp_mesh(mesh, prev_fabric)
            raise
        inst._owns_mesh = own_mesh
        inst._prev_fabric = prev_fabric
        return inst

    # ------------------------------------------------------------------ Lifecycle & Trace Capture
    def _run_all_eager(self) -> None:
        self.vae_prog.run(self.pix_in, self.clean_tokens)
        self.clean_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in)
        self.imagine_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in)
        self.act_prog.run(
            self.action_noise_in,
            self.actions_out,
            self.vid_shared.k_v_all,
            self.vid_shared.v_v_all,
            self.vid_shared.k_ac_all,
            self.vid_shared.v_ac_all,
        )

    def warmup(self) -> float:
        """Eager-compile all 4 mesh stages, seal MeshPersistentBufferRegistry, & capture sealed Metal traces."""
        import ttnn

        t0 = time.perf_counter()
        put = ttnn.copy_host_to_device_tensor

        put(
            ttnn.from_torch(
                torch.zeros(C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            ),
            self.pix_in,
        )
        put(
            ttnn.from_torch(
                torch.zeros(C.TEXT_LEN, C.TEXT_DIM, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            ),
            self.text_in,
        )
        put(
            ttnn.from_torch(torch.zeros(TILE, TILE, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.state_in,
        )
        _, f_tok = make_future_noise_tokens(seed=C.DEFAULT_INFERENCE_SEED)
        a_tok = make_action_noise(seed=C.DEFAULT_INFERENCE_SEED)
        put(ttnn.from_torch(f_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.future_noise_in)
        put(ttnn.from_torch(a_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.action_noise_in)
        self._resident_noise_seed = int(C.DEFAULT_INFERENCE_SEED)
        ttnn.synchronize_device(self.mesh)

        # 1. Eager compile ALL 4 mesh stages (synchronize between each multi-chip launch!)
        self.vae_prog.run(self.pix_in, self.clean_tokens)
        ttnn.synchronize_device(self.mesh)
        self.clean_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in)
        ttnn.synchronize_device(self.mesh)
        self.imagine_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in)
        ttnn.synchronize_device(self.mesh)
        self.act_prog.run(
            self.action_noise_in,
            self.actions_out,
            self.vid_shared.k_v_all,
            self.vid_shared.v_v_all,
            self.vid_shared.k_ac_all,
            self.vid_shared.v_ac_all,
        )
        ttnn.synchronize_device(self.mesh)

        # 2. Seal fixed mesh buffer addresses!
        self.registry.seal()

        # 3. Capture ONE full 4-stage Metal trace + per-stage traces across the mesh!
        def capture(name: str, fn) -> None:
            self.mesh.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                fn()
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                self.mesh.set_program_cache_misses_allowed(True)
            ttnn.synchronize_device(self.mesh)
            self.traces[name] = tid

        capture("full", self._run_all_eager)
        capture("vae", lambda: self.vae_prog.run(self.pix_in, self.clean_tokens))
        capture("clean", lambda: self.clean_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in))
        capture("imagine", lambda: self.imagine_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in))
        capture(
            "action",
            lambda: self.act_prog.run(
                self.action_noise_in,
                self.actions_out,
                self.vid_shared.k_v_all,
                self.vid_shared.v_v_all,
                self.vid_shared.k_ac_all,
                self.vid_shared.v_ac_all,
            ),
        )

        if self._relax_affinity:
            relax_dispatch_affinity(self._keep_threads)
        return time.perf_counter() - t0

    def reconfigure_runtime(
        self,
        *,
        num_steps: Optional[int] = None,
        imagine_steps: Optional[int] = None,
        imagine_sigma: Optional[float] = None,
        flow_shift: Optional[float] = None,
    ) -> None:
        """Update runtime step counts / schedules with ZERO recompile & ZERO trace recapture!"""
        if num_steps is not None:
            self.runtime.num_steps = int(num_steps)
        if imagine_steps is not None:
            self.runtime.imagine_steps = int(imagine_steps)
        if imagine_sigma is not None:
            self.runtime.imagine_sigma = float(imagine_sigma)
        if flow_shift is not None:
            self.runtime.flow_shift = float(flow_shift)
        self.vid_shared.ensure_imagine_schedule(
            self.runtime.imagine_steps, self.runtime.imagine_sigma, self.runtime.flow_shift
        )
        self.act_shared.ensure_schedule(self.runtime.num_steps, self.runtime.flow_shift)

    # ------------------------------------------------------------------ Episode History & Prediction
    def reset(self) -> None:
        self._frames.clear()
        self._pix13_slot_ids = [0] * C.VAE_IN_FRAMES
        self._last_instruction = None

    def observe(self, agentview_rgb: ImageLike, wrist_rgb: ImageLike) -> None:
        self._frames.append(prepare_frame_patchified_1(agentview_rgb, wrist_rgb))

    def _ensure_prompt_on_device(self, instruction: str) -> None:
        import ttnn

        prompt = self.text_cache.format_prompt(instruction)
        if self._resident_prompt == prompt:
            return
        ht = self._host_text_ttnn_cache.get(prompt)
        if ht is None:
            emb = self.text_cache.encode_task(instruction)
            ht = ttnn.from_torch(emb.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            self._host_text_ttnn_cache[prompt] = ht
        ttnn.copy_host_to_device_tensor(ht, self.text_in)
        self._resident_prompt = prompt

    def _get_noise_host_tensors(self, seed: Optional[int]) -> Tuple[Any, Any]:
        import ttnn

        if seed is not None and int(seed) in self._noise_cache:
            return self._noise_cache[int(seed)]
        _, f_tok = make_future_noise_tokens(seed=seed)
        a_tok = make_action_noise(seed=seed)
        hf = ttnn.from_torch(f_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ha = ttnn.from_torch(a_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        if seed is not None:
            self._noise_cache[int(seed)] = (hf, ha)
        return hf, ha

    def _build_history_13(self) -> List[torch.Tensor]:
        frames = list(self._frames)
        if len(frames) < C.PAST_OBS_STEPS + 1:
            frames = [frames[0]] * (C.PAST_OBS_STEPS + 1 - len(frames)) + frames
        return frames[:: C.VIDEO_STRIDE]

    def predict(
        self,
        images: Sequence[ImageLike],
        instruction: str,
        state: np.ndarray | torch.Tensor,
        *,
        seed: Optional[int] = C.DEFAULT_INFERENCE_SEED,
        step_stride: int = C.N_ACTION_STEPS,
        already_observed: bool = False,
        future_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        verify_cross_chip: bool = False,
    ) -> LongWAMTPPrediction:
        import ttnn

        t_all0 = time.perf_counter()
        if len(images) != C.DEFAULT_NUM_CAMERAS:
            raise ValueError(f"Expected {C.DEFAULT_NUM_CAMERAS} camera images, got {len(images)}")

        if self._last_instruction is not None and self._last_instruction != instruction:
            self.reset()
        self._last_instruction = instruction

        # 1. Preprocess cameras + incremental 13-frame history + state
        t_pre0 = time.perf_counter()
        if not already_observed:
            fr = prepare_frame_patchified_1(images[0], images[1])
            if len(self._frames) == 0:
                self._frames.append(fr)
            else:
                prev = self._frames[-1]
                for _ in range(max(0, int(step_stride) - 1)):
                    self._frames.append(prev)
                self._frames.append(fr)
        frames_13 = self._build_history_13()
        for idx_f, f_ten in enumerate(frames_13):
            fid = id(f_ten)
            if self._pix13_slot_ids[idx_f] != fid:
                self._pix13_buf[idx_f].copy_(f_ten)
                self._pix13_slot_ids[idx_f] = fid
        pix13 = self._pix13_buf.view(C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 32)

        snorm = normalize_state_minmax(state, self.weights.state_min, self.weights.state_max)
        self._st_pad_buf[0, : C.PROPRIO_DIM] = snorm.to(torch.bfloat16)
        preprocess_ms = (time.perf_counter() - t_pre0) * 1e3

        # 2. Upload per-request dynamic inputs to replicated fixed-address mesh buffers
        t_up0 = time.perf_counter()
        self._ensure_prompt_on_device(instruction)
        put = ttnn.copy_host_to_device_tensor
        put(ttnn.from_torch(pix13, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in)
        put(ttnn.from_torch(self._st_pad_buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.state_in)

        if future_noise is not None or action_noise is not None:
            _, f_tok = make_future_noise_tokens(seed=seed, future_latent=future_noise)
            a_tok = make_action_noise(seed=seed, noise=action_noise)
            put(ttnn.from_torch(f_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.future_noise_in)
            put(ttnn.from_torch(a_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.action_noise_in)
            self._resident_noise_seed = None
        elif seed is None or self._resident_noise_seed != int(seed):
            hf, ha = self._get_noise_host_tensors(seed)
            put(hf, self.future_noise_in)
            put(ha, self.action_noise_in)
            self._resident_noise_seed = None if seed is None else int(seed)
        upload_ms = (time.perf_counter() - t_up0) * 1e3

        # 3. Replay ONE sealed 4-stage multi-chip Metal trace!
        self.registry.verify()
        t_dev0 = time.perf_counter()
        ttnn.execute_trace(self.mesh, self.traces["full"], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        device_ms = (time.perf_counter() - t_dev0) * 1e3

        # 4. Read back [80, 7] fp32 normalized actions from shard 0 (+ optional cross-chip identity check!)
        shards = ttnn.get_device_tensors(self.actions_out)
        act_norm_t = ttnn.to_torch(shards[0]).float()[: C.ACTION_HORIZON, : C.ACTION_DIM].clone()
        cross_max_diff = 0.0
        if verify_cross_chip:
            for c in range(1, self.tp_size):
                other = ttnn.to_torch(shards[c]).float()[: C.ACTION_HORIZON, : C.ACTION_DIM]
                diff = float((act_norm_t - other).abs().max().item())
                cross_max_diff = max(cross_max_diff, diff)
                if diff > 1e-5:
                    raise RuntimeError(f"Cross-chip action divergence on coord {c}: max_diff={diff}")
        act_phys_t = postprocess_actions_longwam(
            act_norm_t, self.weights.action_min, self.weights.action_max, self.weights.toggle_dims
        )
        total_ms = (time.perf_counter() - t_all0) * 1e3

        return LongWAMTPPrediction(
            actions=act_phys_t.numpy().astype(np.float32),
            actions_norm=act_norm_t.numpy().astype(np.float32),
            num_steps=self.runtime.num_steps,
            imagine_steps=self.runtime.imagine_steps,
            tp_size=self.tp_size,
            preprocess_ms=preprocess_ms,
            upload_ms=upload_ms,
            device_ms=device_ms,
            total_ms=total_ms,
            cross_chip_max_diff=cross_max_diff,
        )

    # ------------------------------------------------------------------ Benchmarking & Diagnostics
    def benchmark_replay(
        self,
        *,
        num_steps: int,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        trace_name: str = "full",
        n_warmup: int = 3,
        n_iters: int = 10,
        pause_s: float = 0.015,
    ) -> Tuple[float, float, float]:
        import ttnn

        self.reconfigure_runtime(num_steps=num_steps, imagine_steps=imagine_steps)
        ttnn.synchronize_device(self.mesh)
        tid = self.traces[trace_name]

        def run_once() -> float:
            self.registry.verify()
            t0 = time.perf_counter()
            ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mesh)
            return (time.perf_counter() - t0) * 1e3

        for _ in range(n_warmup):
            run_once()
            if pause_s > 0:
                time.sleep(pause_s)
        lats = []
        for _ in range(n_iters):
            lats.append(run_once())
            if pause_s > 0:
                time.sleep(pause_s)
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def dram_breakdown_bytes_per_chip(self) -> Dict[str, int]:
        import ttnn

        bpe = {
            ttnn.float32: 4.0,
            ttnn.uint32: 4.0,
            ttnn.bfloat16: 2.0,
            ttnn.bfloat8_b: 1088.0 / 1024.0,
        }
        totals = {"vae": 0, "video_dit": 0, "action_expert": 0, "kv_cache": 0, "other": 0, "total": 0}
        for name, t in self.registry._buffers.items():
            if t.memory_config().buffer_type != ttnn.BufferType.DRAM:
                continue
            d0 = ttnn.get_device_tensors(t)[0]
            b = int(round(int(d0.volume()) * bpe.get(d0.dtype, 2.0)))
            totals["total"] += b
            if name.startswith("lv_tp/"):
                totals["vae"] += b
            elif name in (
                "lvv_tp/k_v_all", "lvv_tp/v_v_all", "lvv_tp/k_vc_all",
                "lvv_tp/v_vc_all", "lvv_tp/k_ac_all", "lvv_tp/v_ac_all",
            ):
                totals["kv_cache"] += b
            elif name.startswith("lvv_tp/"):
                totals["video_dit"] += b
            elif name.startswith("la_tp/"):
                totals["action_expert"] += b
            else:
                totals["other"] += b
        return totals

    def info(self) -> Dict[str, Any]:
        meta = tp_preset_metadata_dict(self.preset, self.runtime)
        dram = self.dram_breakdown_bytes_per_chip()
        meta.update({
            "model": f"longwam-tp{self.tp_size}",
            "weights_repo": self.weights.repo_id,
            "tp_size": self.tp_size,
            "mesh_shape": f"1x{self.tp_size}",
            "halves": [{"coord": h.coord, "east_x": h.east_x} for h in self.halves],
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "n_action_steps": self.n_action_steps,
            "dram_gb_per_chip": {k: round(v / 1e9, 3) for k, v in dram.items()},
            "dram_gib_per_chip": {k: round(v / (1024.0**3), 3) for k, v in dram.items()},
            "stages": [
                "LW_VAE_ENC_TP",
                f"LW_CLEAN_PREFILL_TP{self.tp_size}",
                f"LW_VIDEO_IMAGINE_TP{self.tp_size}",
                f"LW_ACTION_LOOP_TP{self.tp_size}",
            ],
        })
        return meta

    def release_traces(self) -> None:
        import ttnn

        for tid in self.traces.values():
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
        self.traces.clear()

    def close(self) -> None:
        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_mesh and self.mesh is not None:
            close_tp_mesh(self.mesh, self._prev_fabric)
            self.mesh = None
            self.device = None
