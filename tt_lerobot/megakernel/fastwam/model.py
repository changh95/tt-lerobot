# SPDX-License-Identifier: Apache-2.0
"""End-to-end FastWAM Blackhole modular persistent megakernel with Compiled/Runtime separation & Metal trace replay.

Runs all 3 persistent ``ttnn.generic_op`` device programs back-to-back inside **ONE Metal trace per runtime preset**:
  1. ``VAE_ENC``       (``FastWAMVAEEncProgram``):      2D-collapsed Wan2.2 VAE Encoder + fused quant/std/patchify
                                                        (2 cameras 224x224 -> 98 video tokens [128, 3072])
  2. ``VIDEO_PREFILL`` (``FastWAMVideoPrefillProgram``): Proprio encoder + Video/Action text_embedding + 30L Action
                                                        cross-KV prefill + 30L Wan2.2-5B Video DiT (8-bank bfp8)
  3. ``ACTION_LOOP``   (``FastWAMActionLoopProgram``):  30L ActionDiT x runtime ``num_steps`` (1..16) Euler denoising
                                                        (M=1 tile, L1-resident residual, 8-bank bfp8, zero recompile)

Memory & Trace Invariant:
  - Every persistent weight arena (~6.6 GB total in bfp8/bf16 on 1 Blackhole chip), scratch buffer, inter-stage
    KV cache, and I/O tensor is allocated once at init, registered in ``PersistentBufferRegistry``, and **sealed**
    before any Metal trace capture.
  - Runtime parameters (``num_steps`` in ``1..16``, ``sigma_shift``, non-uniform Euler ``deltas``, ``seed``/``noise``,
    2 RGB camera frames, 8-dim proprio state, and language task instruction) vary without recompiling any C++ kernel.
  - UMT5-XXL text encoding runs on host CPU once per unique task instruction and is cached in both host & device DRAM.
"""

from __future__ import annotations

import gc
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    open_megakernel_device,
)

from . import config as C
from .mk_action import FastWAMActionLoopProgram, FastWAMActionWeightsOnDevice
from .mk_vae import FastWAMVAEEncProgram, FastWAMVAEWeightsOnDevice, make_shared_constants
from .mk_video import FastWAMVideoPrefillProgram, FastWAMVideoWeightsOnDevice
from .preprocess import (
    HostUMT5TextCache,
    ImageLike,
    make_action_noise,
    normalize_state_minmax,
    postprocess_actions_fastwam,
    prepare_cameras_patchified,
)
from .weights import FastWAMFoldedWeights, load_fastwam_weights


class FastWAMMegakernelModel:
    """Modular persistent Blackhole megakernel policy for FastWAM (Wan2.2-5B + ActionDiT World Action Model)."""

    def __init__(
        self,
        weights: Union[str, FastWAMFoldedWeights] = C.DEFAULT_DEMO_WEIGHTS_REPO,
        *,
        vae_repo: str = C.WAN22_DIFFUSERS_REPO,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        default_num_steps: int = C.DEFAULT_NUM_STEPS,
        default_sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
        mm_fidelity: int = 2,
        att_fidelity: int = 2,
        use_trace: bool = True,
        trace_region_size: int = 64_000_000,
        eager_text_encoder: bool = False,
    ) -> None:
        import ttnn

        t_init0 = time.perf_counter()
        self.timings: Dict[str, float] = {}

        if isinstance(weights, FastWAMFoldedWeights):
            self.weights = weights
            self.weights_repo = weights.repo_id
        else:
            self.weights_repo = str(weights)
            t_w0 = time.perf_counter()
            self.weights = load_fastwam_weights(self.weights_repo, vae_repo_or_dir=vae_repo)
            self.timings["weights_load_s"] = time.perf_counter() - t_w0

        self._owns_device = device is None
        if device is None:
            self.device = open_megakernel_device(
                device_id=device_id,
                dispatch=dispatch,
                trace_region_size=trace_region_size,
            )
        else:
            self.device = device

        grid = self.device.compute_with_storage_grid_size()
        gx, gy = int(grid.x), int(grid.y)
        self.use_trace = bool(use_trace)

        self.preset = C.FastWAMCompiledPreset(
            grid_x=gx,
            grid_y=gy,
            num_cameras=C.DEFAULT_NUM_CAMERAS,
            mm_fidelity=int(mm_fidelity),
            att_fidelity=int(att_fidelity),
        )
        self.default_runtime = C.FastWAMRuntimeRequest(
            num_steps=int(default_num_steps),
            sigma_shift=float(default_sigma_shift),
            seed=C.DEFAULT_INFERENCE_SEED,
        )
        self.kernel_digest = C.fastwam_kernel_digest()

        # Host UMT5-XXL text encoder with per-instruction cache (runs once per unique task!)
        self.text_cache = HostUMT5TextCache(
            tokenizer_model_id=C.WAN_T5_TOKENIZER_REPO,
            text_encoder_model_id=vae_repo,
            lazy=not eager_text_encoder,
        )

        # Single sealed persistent buffer registry spanning all 3 megakernel stages + I/O
        self.registry = PersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.consts = self.registry.register("shared/consts", make_shared_constants(self.device))

        # Build all 3 persistent generic_op stages
        t_s1 = time.perf_counter()
        self.vae_w = FastWAMVAEWeightsOnDevice(self.device, self.weights, self.registry, consts=self.consts)
        self.vae_prog = FastWAMVAEEncProgram(self.device, self.vae_w, self.preset)
        self.timings["stage1_vae_upload_s"] = time.perf_counter() - t_s1

        t_s2 = time.perf_counter()
        self.video_w = FastWAMVideoWeightsOnDevice(self.device, self.weights, self.registry, consts=self.consts)
        self.video_prog = FastWAMVideoPrefillProgram(self.device, self.video_w, self.preset, self.registry)
        self.timings["stage2_video_upload_s"] = time.perf_counter() - t_s2

        t_s3 = time.perf_counter()
        self.action_w = FastWAMActionWeightsOnDevice(self.device, self.weights, self.registry, consts=self.consts)
        self.action_prog = FastWAMActionLoopProgram(
            self.device,
            self.action_w,
            self.preset,
            self.registry,
            corexy=self.video_prog.corexy,
        )
        self.timings["stage3_action_upload_s"] = time.perf_counter() - t_s3

        # Fixed-address persistent I/O & inter-stage tensors (allocated BEFORE seal!)
        self.pix_patch = self.registry.register(
            "io/pix_patch",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.PATCH_H * C.PATCH_W, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.video_tokens = self.registry.register(
            "mid/video_tokens",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.VIDEO_MT * TILE, C.V_HIDDEN]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.text_context = self.registry.register(
            "io/text_context",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.TEXT_LEN, C.TEXT_DIM]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.state_norm = self.registry.register(
            "io/state_norm",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.noise_buf = self.registry.register(
            "io/noise",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.ACTION_HORIZON, TILE]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.actions_out = self.registry.register(
            "io/actions_out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.ACTION_HORIZON, TILE]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )

        # Seal persistent buffer registry BEFORE any Metal trace capture!
        self.registry.seal()

        # Pre-upload default runtime Euler schedule into sealed step_mod buffer
        self.action_w.ensure_schedule(self.default_runtime.num_steps, self.default_runtime.sigma_shift)
        ttnn.synchronize_device(self.device)

        # Metal traces keyed by (num_steps, sigma_shift_rounded): 1 trace runs all 3 stages back-to-back!
        self._traces: Dict[Tuple[int, float], int] = {}
        self._text_host_cache: Dict[str, Any] = {}
        self._loaded_prompt_key: Optional[str] = None
        gc.collect()
        self.timings["total_init_s"] = time.perf_counter() - t_init0

    # ------------------------------------------------------------------ execution
    def _enqueue_pipeline(self, num_steps: int, sigma_shift: float) -> None:
        self.vae_prog.run(self.pix_patch, self.video_tokens)
        self.video_prog.run(self.video_tokens, self.text_context, self.state_norm)
        self.action_prog.run(
            self.noise_buf,
            self.actions_out,
            self.video_w.k_v_all,
            self.video_w.v_v_all,
            self.video_w.k_ac_all,
            self.video_w.v_ac_all,
            num_steps=num_steps,
            sigma_shift=sigma_shift,
        )

    def _ensure_trace(self, num_steps: int, sigma_shift: float) -> int:
        import ttnn

        ns = int(num_steps)
        sh = round(float(sigma_shift), 6)
        # Upload runtime step_mod + 128B ctrl buffer into sealed DRAM BEFORE replay (ZERO trace recapture across N!)
        self.action_w.ensure_schedule(ns, sh)

        tkey = (0, 0.0)
        tid = self._traces.get(tkey)
        if tid is not None:
            return tid

        # 1) Eager warmup compiles & caches all 3 persistent programs BEFORE begin_trace_capture
        self._enqueue_pipeline(ns, sh)
        ttnn.synchronize_device(self.device)

        # 2) Capture ALL 3 persistent generic_op programs into ONE unified Metal trace for ALL N in 1..16!
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        self._enqueue_pipeline(ns, sh)
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        self._traces[tkey] = tid
        return tid

    def _ensure_text_uploaded(
        self,
        instruction: str,
        *,
        text_embedding: Optional[torch.Tensor] = None,
        raw_prompt: bool = False,
    ) -> float:
        """Ensure UMT5 [128, 4096] bf16 text context is resident in sealed ``self.text_context``."""
        import ttnn

        t0 = time.perf_counter()
        if text_embedding is not None:
            emb = text_embedding.detach().cpu().to(torch.bfloat16).reshape(C.TEXT_LEN, C.TEXT_DIM).contiguous()
            ht = ttnn.from_torch(emb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(ht, self.text_context)
            self._loaded_prompt_key = None
            return (time.perf_counter() - t0) * 1e3

        key = str(instruction) if raw_prompt else self.text_cache.format_prompt(instruction)
        if self._loaded_prompt_key == key:
            return 0.0

        ht = self._text_host_cache.get(key)
        if ht is None:
            emb = self.text_cache.encode_task(instruction, raw_prompt=raw_prompt)
            ht = ttnn.from_torch(emb.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            self._text_host_cache[key] = ht
        ttnn.copy_host_to_device_tensor(ht, self.text_context)
        self._loaded_prompt_key = key
        return (time.perf_counter() - t0) * 1e3

    def _upload_step_inputs(
        self,
        pix_patch: torch.Tensor,
        state_norm_vec: torch.Tensor,
        noise_t: torch.Tensor,
    ) -> None:
        import ttnn

        st_tile = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        st_tile[0, : C.PROPRIO_DIM] = state_norm_vec.to(torch.bfloat16)

        ht_pix = ttnn.from_torch(pix_patch.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ht_st = ttnn.from_torch(st_tile.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ht_n = ttnn.from_torch(noise_t.float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

        ttnn.copy_host_to_device_tensor(ht_pix, self.pix_patch)
        ttnn.copy_host_to_device_tensor(ht_st, self.state_norm)
        ttnn.copy_host_to_device_tensor(ht_n, self.noise_buf)

    def run_device(
        self,
        *,
        num_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        use_trace: Optional[bool] = None,
    ) -> float:
        """Execute all 3 stages on Blackhole (Metal trace replay or eager) and return device time in ms."""
        import ttnn

        ns = self.default_runtime.num_steps if num_steps is None else int(num_steps)
        sh = self.default_runtime.sigma_shift if sigma_shift is None else float(sigma_shift)
        tr = self.use_trace if use_trace is None else bool(use_trace)

        self.registry.verify()
        self.action_w.ensure_schedule(ns, sh)

        if tr:
            tid = self._ensure_trace(ns, sh)
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
            return (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        self._enqueue_pipeline(ns, sh)
        ttnn.synchronize_device(self.device)
        return (time.perf_counter() - t0) * 1e3

    def predict_chunk(
        self,
        agentview_rgb: ImageLike,
        wrist_rgb: ImageLike,
        state: Union[np.ndarray, torch.Tensor, List[float]],
        instruction: Optional[str] = None,
        *,
        runtime: Optional[C.FastWAMRuntimeRequest] = None,
        num_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
        text_embedding: Optional[torch.Tensor] = None,
        raw_prompt: bool = False,
        postprocess: bool = True,
        use_trace: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end FastWAM inference and return ``[32, 7]`` robot action chunk + timings."""
        import ttnn

        t_e2e0 = time.perf_counter()
        rt = runtime or self.default_runtime
        ns = int(rt.num_steps if num_steps is None else num_steps)
        sh = float(rt.sigma_shift if sigma_shift is None else sigma_shift)
        sd = rt.seed if seed is None else seed
        instr = C.DEFAULT_INSTRUCTION if instruction is None else str(instruction)

        if not C.STEP_RANGE[0] <= ns <= C.STEP_RANGE[1]:
            raise ValueError(f"num_steps={ns} outside supported runtime range {C.STEP_RANGE}")

        # 1) Host preprocessing (bit-exact match to FastWAM preprocessor)
        t_pre0 = time.perf_counter()
        _, pix_patch = prepare_cameras_patchified(agentview_rgb, wrist_rgb)
        state_norm_vec = normalize_state_minmax(state, self.weights.state_min, self.weights.state_max)
        noise_t = make_action_noise(seed=sd, noise=noise)
        pre_ms = (time.perf_counter() - t_pre0) * 1e3

        # 2) Cached host UMT5 text embedding upload (0 ms on repeated calls for same task!)
        text_ms = self._ensure_text_uploaded(instr, text_embedding=text_embedding, raw_prompt=raw_prompt)

        # 3) Per-step input upload + 3-stage Blackhole Metal trace replay
        self._upload_step_inputs(pix_patch, state_norm_vec, noise_t)
        device_ms = self.run_device(num_steps=ns, sigma_shift=sh, use_trace=use_trace)

        # 4) Read back [32, 7] fp32 normalized actions + optional FastWAM postprocessor
        act_norm_t = ttnn.to_torch(self.actions_out)[:, : C.ACTION_DIM].float()
        if postprocess:
            act_out_t = postprocess_actions_fastwam(
                act_norm_t,
                self.weights.action_min,
                self.weights.action_max,
                toggle_dims=self.weights.toggle_dims,
            )
        else:
            act_out_t = act_norm_t

        e2e_ms = (time.perf_counter() - t_e2e0) * 1e3
        return {
            "actions": act_out_t.numpy().astype(np.float32),
            "actions_norm": act_norm_t.numpy().astype(np.float32),
            "num_steps": ns,
            "sigma_shift": sh,
            "device_ms": float(device_ms),
            "preprocess_ms": float(pre_ms),
            "text_ms": float(text_ms),
            "e2e_ms": float(e2e_ms),
        }

    def benchmark_preset(
        self,
        num_steps: int,
        *,
        sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
        warmup: int = 3,
        iters: int = 20,
    ) -> Dict[str, Any]:
        """Benchmark full 3-stage Metal trace replay latency for runtime ``(num_steps, sigma_shift)``."""
        import ttnn

        ns = int(num_steps)
        sh = float(sigma_shift)
        self.registry.verify()
        self.action_w.ensure_schedule(ns, sh)
        tid = self._ensure_trace(ns, sh)
        for _ in range(max(1, int(warmup))):
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
        ts: List[float] = []
        for _ in range(max(1, int(iters))):
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t0) * 1e3)
        arr = np.asarray(ts, dtype=np.float64)
        return {
            "num_steps": ns,
            "sigma_shift": sh,
            "iters": len(ts),
            "median_ms": float(statistics.median(ts)),
            "p10_ms": float(np.percentile(arr, 10)),
            "p90_ms": float(np.percentile(arr, 90)),
            "mean_ms": float(arr.mean()),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
        }

    def metadata(self) -> Dict[str, Any]:
        meta = C.preset_metadata_dict(self.preset, self.default_runtime)
        meta["weights_repo"] = self.weights_repo
        meta["use_trace"] = self.use_trace
        meta["captured_traces"] = sorted(
            [f"N={ns},shift={sh:g}" for (ns, sh) in self._traces.keys()]
        )
        meta["sealed_buffers"] = len(self.registry._buffers)
        meta["cached_prompts"] = len(self._text_host_cache)
        meta["timings_s"] = {k: round(v, 3) for k, v in self.timings.items()}
        return meta

    def close(self) -> None:
        import ttnn

        if getattr(self, "device", None) is None:
            return
        for tid in list(self._traces.values()):
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()
        if self._owns_device:
            try:
                ttnn.close_device(self.device)
            finally:
                self.device = None
