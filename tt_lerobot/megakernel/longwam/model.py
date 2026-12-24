# SPDX-License-Identifier: Apache-2.0
"""``LongWAMMegakernel``: 4-Stage Modular Persistent Blackhole Megakernel for Long-WAM (IDM).

Four modular persistent ``ttnn.generic_op`` stages captured into ONE sealed Metal trace (plus
per-stage traces for profiling) inside a sealed ``PersistentBufferRegistry`` (~7.5 GB total DRAM):
  1. ``LW_VAE_ENC``       : 3D Causal T=13 Wan2.2 VAE Encoder + Fused QuantConv/Std/Patchify -> 392 clean tokens
  2. ``LW_CLEAN_PREFILL`` : Proprio + Video/Action TextEmb + 30L Video/Action Cross-KV + 30L Clean 5B Video DiT
  3. ``LW_VIDEO_IMAGINE`` : Runtime ``imagine_steps`` (0..8) Euler loop on Future 2 frames (196 tok) + final KV pass
  4. ``LW_ACTION_LOOP``   : 30L ActionExpert (80 tok, M_T=3, L1-resident residual) x runtime ``num_steps`` (1..16)

Runtime parameters (``num_steps``, ``imagine_steps``, ``imagine_sigma``, ``flow_shift``, ``seed``,
camera frames, proprio state, task instruction) vary with ZERO kernel recompilation and ZERO Metal trace recapture!
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    open_megakernel_device,
    resolve_dispatch_profile,
)
from . import config as C
from .mk_action import LongWAMActionLoopProgram, LongWAMActionWeightsOnDevice
from .mk_vae import LongWAMVAEEncProgram, LongWAMVAEWeightsOnDevice, make_shared_constants
from .mk_video import LongWAMVideoStageProgram, LongWAMVideoWeightsOnDevice
from .preprocess import (
    HostUMT5TextCache,
    ImageLike,
    make_action_noise,
    make_future_noise_tokens,
    normalize_state_minmax,
    patchify_video_13,
    postprocess_actions_longwam,
    prepare_frame_pair,
    prepare_frame_patchified_1,
)
from .weights import LongWAMFoldedWeights, load_longwam_weights


@dataclass
class LongWAMPrediction:
    actions: np.ndarray        # [80, 7] unnormalized + gripper-toggled float32
    actions_norm: np.ndarray   # [80, 7] model-normalized float32
    num_steps: int
    imagine_steps: int
    preprocess_ms: float
    upload_ms: float
    device_ms: float
    total_ms: float


class LongWAMMegakernel:
    """End-to-end 4-stage modular persistent Blackhole megakernel policy for Long-WAM."""

    def __init__(
        self,
        device,
        weights: LongWAMFoldedWeights,
        *,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        imagine_sigma: float = C.DEFAULT_IMAGINE_SIGMA,
        flow_shift: float = C.DEFAULT_FLOW_SHIFT,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        warmup: bool = True,
        lazy_text_encoder: bool = True,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10
        self.n_action_steps = C.N_ACTION_STEPS

        env_mf = os.environ.get("LW_MM_FID")
        env_af = os.environ.get("LW_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.preset = C.LongWAMCompiledPreset(
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
        )
        self.runtime = C.LongWAMRuntimeRequest(
            num_steps=int(num_steps),
            imagine_steps=int(imagine_steps),
            imagine_sigma=float(imagine_sigma),
            flow_shift=float(flow_shift),
            seed=C.DEFAULT_INFERENCE_SEED,
        )
        self.kernel_digest = C.longwam_kernel_digest()

        # Allocate EVERY persistent buffer BEFORE any Metal trace capture!
        self.registry = PersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.consts = self.registry.register("shared/consts", make_shared_constants(device))

        # Fixed-address I/O tensors
        self.pix_in = self.registry.register(
            "io/pix_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 32]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.clean_tokens = self.registry.register(
            "io/clean_tokens",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.CLEAN_MT * TILE, C.V_HIDDEN]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.text_in = self.registry.register(
            "io/text_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.TEXT_LEN, C.TEXT_DIM]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.state_in = self.registry.register(
            "io/state_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([TILE, TILE]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.future_noise_in = self.registry.register(
            "io/future_noise_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.FUTURE_MT * TILE, C.V_PATCH_DIM]),
                ttnn.float32, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.action_noise_in = self.registry.register(
            "io/action_noise_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.ACTION_MT * TILE, TILE]),
                ttnn.float32, ttnn.TILE_LAYOUT, device, dram,
            ),
        )
        self.actions_out = self.registry.register(
            "io/actions_out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.ACTION_MT * TILE, TILE]),
                ttnn.float32, ttnn.TILE_LAYOUT, device, dram,
            ),
        )

        # Stage 1: LW_VAE_ENC
        self.vae_shared = LongWAMVAEWeightsOnDevice(device, weights, self.registry, consts=self.consts)
        self.vae_prog = LongWAMVAEEncProgram(device, self.vae_shared, self.preset)

        # Stages 2 & 3: LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE (sharing ONE 4.61 GB Video DiT arena!)
        self.vid_shared = LongWAMVideoWeightsOnDevice(device, weights, self.registry, consts=self.consts)
        self.vid_shared.ensure_imagine_schedule(
            self.runtime.imagine_steps, self.runtime.imagine_sigma, self.runtime.flow_shift
        )
        self.clean_prog = LongWAMVideoStageProgram(
            device, self.vid_shared, self.preset, self.registry, is_imagine=False
        )
        self.imagine_prog = LongWAMVideoStageProgram(
            device, self.vid_shared, self.preset, self.registry, is_imagine=True, corexy=self.clean_prog.corexy
        )

        # Stage 4: LW_ACTION_LOOP (M_T=3, 80 tokens, 100% L1-resident residual!)
        self.act_shared = LongWAMActionWeightsOnDevice(device, weights, self.registry, consts=self.consts)
        self.act_shared.ensure_schedule(self.runtime.num_steps, self.runtime.flow_shift)
        self.act_prog = LongWAMActionLoopProgram(
            device, self.act_shared, self.preset, self.registry, corexy=self.clean_prog.corexy
        )

        # Host UMT5-XXL per-instruction cache (runs once per unique instruction on CPU!)
        self.text_cache = HostUMT5TextCache(weights.snapshot_dir, lazy=lazy_text_encoder)
        self._resident_prompt: Optional[str] = None
        self._host_text_ttnn_cache: Dict[str, Any] = {}
        self._noise_cache: Dict[int, Tuple[Any, Any]] = {}
        self._resident_noise_seed: Optional[int] = None

        # Episode frame history buffer (49 ticks, stride 4 -> 13 pre-patchified [25088, 32] bf16 frames!)
        self._frames: deque[torch.Tensor] = deque(maxlen=C.PAST_OBS_STEPS + 1)
        self._pix13_buf = torch.zeros(C.VAE_IN_FRAMES, C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16)
        self._pix13_slot_ids: List[int] = [0] * C.VAE_IN_FRAMES
        self._st_pad_buf = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        self._last_instruction: Optional[str] = None

        self.traces: Dict[str, Any] = {}
        self._owns_device = False
        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
        *,
        device=None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "LongWAMMegakernel":
        weights = load_longwam_weights(repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    # ------------------------------------------------------------------ Lifecycle & Runtime Reconfiguration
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
        """Eager-compile all 4 stages, seal PersistentBufferRegistry, and capture Metal traces."""
        import ttnn

        t0 = time.perf_counter()
        put = ttnn.copy_host_to_device_tensor

        # Populate finite zeros so warmup never encounters uninitialized NaNs
        put(
            ttnn.from_torch(
                torch.zeros(C.VAE_IN_FRAMES * C.PATCH_H * C.PATCH_W, 32, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            ),
            self.pix_in,
        )
        put(
            ttnn.from_torch(torch.zeros(C.TEXT_LEN, C.TEXT_DIM, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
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
        ttnn.synchronize_device(self.device)

        # 1. Eager compile ALL 4 stages BEFORE sealing!
        self._run_all_eager()
        ttnn.synchronize_device(self.device)

        # 2. Seal fixed persistent buffer addresses!
        self.registry.seal()

        # 3. Capture ONE full 4-stage Metal trace (plus individual stage traces for per-stage benchmarking!)
        self.device.set_program_cache_misses_allowed(False)
        try:
            tid_full = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._run_all_eager()
            ttnn.end_trace_capture(self.device, tid_full, cq_id=0)
            self.traces["full"] = tid_full

            tid_vae = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.vae_prog.run(self.pix_in, self.clean_tokens)
            ttnn.end_trace_capture(self.device, tid_vae, cq_id=0)
            self.traces["vae"] = tid_vae

            tid_clean = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.clean_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in)
            ttnn.end_trace_capture(self.device, tid_clean, cq_id=0)
            self.traces["clean"] = tid_clean

            tid_img = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.imagine_prog.run(self.clean_tokens, self.text_in, self.state_in, self.future_noise_in)
            ttnn.end_trace_capture(self.device, tid_img, cq_id=0)
            self.traces["imagine"] = tid_img

            tid_act = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.act_prog.run(
                self.action_noise_in,
                self.actions_out,
                self.vid_shared.k_v_all,
                self.vid_shared.v_v_all,
                self.vid_shared.k_ac_all,
                self.vid_shared.v_ac_all,
            )
            ttnn.end_trace_capture(self.device, tid_act, cq_id=0)
            self.traces["action"] = tid_act
        finally:
            self.device.set_program_cache_misses_allowed(True)
        ttnn.synchronize_device(self.device)
        return time.perf_counter() - t0

    def reconfigure_runtime(
        self,
        *,
        num_steps: Optional[int] = None,
        imagine_steps: Optional[int] = None,
        imagine_sigma: Optional[float] = None,
        flow_shift: Optional[float] = None,
    ) -> None:
        """Update runtime step counts / schedules with ZERO kernel recompile and ZERO Metal trace recapture!"""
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
        """Reset per-episode visual history buffer (keeps cached UMT5 text embeddings!)."""
        self._frames.clear()
        self._pix13_slot_ids = [0] * C.VAE_IN_FRAMES
        self._last_instruction = None

    def observe(self, agentview_rgb: ImageLike, wrist_rgb: ImageLike) -> None:
        """Append one pre-patchified frame pair to the 49-tick rolling history buffer."""
        fr = prepare_frame_patchified_1(agentview_rgb, wrist_rgb)
        self._frames.append(fr)

    def _ensure_prompt_on_device(self, instruction: str) -> None:
        import ttnn

        prompt = self.text_cache.format_prompt(instruction)
        if self._resident_prompt == prompt:
            return
        ht = self._host_text_ttnn_cache.get(prompt)
        if ht is None:
            emb = self.text_cache.encode_task(instruction)  # [128, 4096] bf16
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
        return frames[:: C.VIDEO_STRIDE]  # exact 13 frames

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
    ) -> LongWAMPrediction:
        """Run one end-to-end 4-stage Long-WAM inference on Blackhole via sealed Metal trace replay."""
        import ttnn

        t_all0 = time.perf_counter()
        if len(images) != C.DEFAULT_NUM_CAMERAS:
            raise ValueError(f"Expected {C.DEFAULT_NUM_CAMERAS} camera images, got {len(images)}")

        if self._last_instruction is not None and self._last_instruction != instruction:
            self.reset()
        self._last_instruction = instruction

        # 1. Preprocess cameras + incremental pre-patchified 13-frame history window + state
        t_pre0 = time.perf_counter()
        if not already_observed:
            fr = prepare_frame_patchified_1(images[0], images[1])
            if len(self._frames) == 0:
                self._frames.append(fr)
            else:
                # When called at chunk boundaries (every step_stride ticks), advance rolling history by step_stride!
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

        # 2. Upload per-request dynamic inputs into sealed fixed-address DRAM buffers
        t_up0 = time.perf_counter()
        self._ensure_prompt_on_device(instruction)
        put = ttnn.copy_host_to_device_tensor
        put(ttnn.from_torch(pix13, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in)
        put(ttnn.from_torch(self._st_pad_buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.state_in)

        if future_noise is not None or action_noise is not None:
            _, f_tok = make_future_noise_tokens(seed=seed, future_latent=future_noise)
            a_tok = make_action_noise(seed=seed, noise=action_noise)
            hf = ttnn.from_torch(f_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            ha = ttnn.from_torch(a_tok, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            put(hf, self.future_noise_in)
            put(ha, self.action_noise_in)
            self._resident_noise_seed = None
        elif seed is None or self._resident_noise_seed != int(seed):
            hf, ha = self._get_noise_host_tensors(seed)
            put(hf, self.future_noise_in)
            put(ha, self.action_noise_in)
            self._resident_noise_seed = None if seed is None else int(seed)
        upload_ms = (time.perf_counter() - t_up0) * 1e3

        # 3. Replay ONE sealed 4-stage Metal trace!
        self.registry.verify()
        t_dev0 = time.perf_counter()
        ttnn.execute_trace(self.device, self.traces["full"], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        device_ms = (time.perf_counter() - t_dev0) * 1e3

        # 4. Read back [80, 7] fp32 normalized actions & postprocess (MIN_MAX unnormalize + gripper toggle)
        act_norm_t = ttnn.to_torch(self.actions_out).float()[: C.ACTION_HORIZON, : C.ACTION_DIM].clone()
        act_phys_t = postprocess_actions_longwam(
            act_norm_t, self.weights.action_min, self.weights.action_max, self.weights.toggle_dims
        )
        total_ms = (time.perf_counter() - t_all0) * 1e3

        return LongWAMPrediction(
            actions=act_phys_t.numpy().astype(np.float32),
            actions_norm=act_norm_t.numpy().astype(np.float32),
            num_steps=self.runtime.num_steps,
            imagine_steps=self.runtime.imagine_steps,
            preprocess_ms=preprocess_ms,
            upload_ms=upload_ms,
            device_ms=device_ms,
            total_ms=total_ms,
        )

    # ------------------------------------------------------------------ Benchmarking & Metadata
    def benchmark_replay(
        self,
        *,
        num_steps: int,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        trace_name: str = "full",
        n_warmup: int = 3,
        n_iters: int = 10,
    ) -> Tuple[float, float, float]:
        """Measure steady-state pure Blackhole Metal trace replay (median, p10, p90) in ms."""
        import ttnn

        self.reconfigure_runtime(num_steps=num_steps, imagine_steps=imagine_steps)
        ttnn.synchronize_device(self.device)
        tid = self.traces[trace_name]

        def run_once() -> float:
            self.registry.verify()
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
            return (time.perf_counter() - t0) * 1e3

        for _ in range(n_warmup):
            run_once()
        lats = [run_once() for _ in range(n_iters)]
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def info(self) -> Dict[str, Any]:
        meta = C.preset_metadata_dict(self.preset, self.runtime)
        meta.update({
            "model": "longwam-base-p150",
            "weights_repo": self.weights.repo_id,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "n_action_steps": self.n_action_steps,
            "stages": ["LW_VAE_ENC", "LW_CLEAN_PREFILL", "LW_VIDEO_IMAGINE", "LW_ACTION_LOOP"],
        })
        return meta

    def release_traces(self) -> None:
        import ttnn

        for tid in self.traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self.traces.clear()

    def close(self) -> None:
        import ttnn

        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
