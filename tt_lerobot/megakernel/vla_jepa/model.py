# SPDX-License-Identifier: Apache-2.0
"""End-to-end VLA-JEPA Blackhole 3-stage persistent bfp8 megakernel with Metal trace replay & zero-recapture N=1..16.

Runs all 3 persistent ``ttnn.generic_op`` device programs back-to-back inside **ONE Metal trace per prompt bucket**:
  1. ``VISION`` (`VisionMK`): 24L Qwen3-VL-2B ViT + 3 DeepStack + Final Merger (8-bank bfp8, Row-Hub relay, Horner GELU)
  2. ``PREFIX`` (`PrefixMK`): 28L Qwen3-VL-2B LM -> ``cond [32, 2048]`` pre-final-norm (8-bank bfp8, 54-slot ring, Row-Hub relay)
  3. ``EXPERT`` (`ExpertMK`): 16L DiT-B x runtime ``N`` Euler steps on 8x6 = 48 cores (8-bank bfp8, 64B DRAM ``ctrl_buf``)

Strict Memory & Zero-UMD Invariants:
  - Importing this module does NOT import ``ttnn`` at module top level.
  - Every persistent arena, constant, staging, and per-bucket I/O buffer is allocated at init and sealed in
    ``PersistentBufferRegistry.seal()`` BEFORE any Metal trace capture.
  - Changing ``num_steps`` in ``1..16`` updates only the fixed-address 64B DRAM ``ctrl_buf`` + ``step_mod`` /
    ``enc_bias`` tables: ZERO recompile and ZERO Metal trace recapture!
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    open_megakernel_device,
)

from .config import (
    ACTION_DIM,
    CHUNK_SIZE,
    DEFAULT_BUCKETS,
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_INSTRUCTION,
    DEFAULT_NUM_CAMERAS,
    DEFAULT_NUM_STEPS,
    VLAJEPACompiledPreset,
    VLAJEPAOutput,
    VLAJEPARuntimeRequest,
    buckets_for_cameras,
    preset_metadata_dict,
    vla_jepa_kernel_digest,
)
from .mk_expert import ExpertMK
from .mk_prefix import PrefixMK, extract_llm_layers
from .mk_vision import VisionMK, fold_vision
from .preprocess import FormattedPrompt, ImageLike, PromptTokenizer, VLAJEPAFormatter
from .weights import (
    PREFIX_TEXT,
    VLAJEPAWeights,
    load_vla_jepa_weights,
    make_reader,
    resolve_tokenizer_path,
)


class VLAJEPAMegakernel:
    """Modular 3-stage persistent Blackhole bfp8 megakernel for VLA-JEPA."""

    def __init__(
        self,
        weights: Union[str, VLAJEPAWeights] = DEFAULT_DEMO_WEIGHTS_REPO,
        *,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        tokenizer_dir: Optional[str] = None,
        num_cameras: int = DEFAULT_NUM_CAMERAS,
        buckets: Optional[Sequence[int]] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        mm_fidelity: int = 2,
        att_fidelity: int = 2,
        expert_mlp_fidelity: str = "LoFi",
        use_trace: bool = True,
        warmup: bool = True,
        trace_region_size: int = 64_000_000,
    ):
        import ttnn

        t_init0 = time.perf_counter()
        self.timings: Dict[str, float] = {}
        self._lock = threading.Lock()

        if isinstance(weights, VLAJEPAWeights):
            self.weights = weights
            self.weights_repo = str(weights.ckpt_dir)
        else:
            self.weights_repo = str(weights)
            t_w0 = time.perf_counter()
            self.weights = load_vla_jepa_weights(self.weights_repo)
            self.timings["weights_load_s"] = time.perf_counter() - t_w0

        self.serving_cfg = self.weights.serving_cfg
        self.has_state = self.serving_cfg.has_state_input
        self.num_cameras = int(num_cameras)
        self.buckets = tuple(sorted(buckets_for_cameras(self.num_cameras) if buckets is None else [int(b) for b in buckets]))
        self.use_trace = bool(use_trace)
        self.n_action_steps = CHUNK_SIZE

        self._owns_device = device is None
        if device is None:
            self.device = open_megakernel_device(
                device_id=device_id,
                dispatch=dispatch,
                trace_region_size=trace_region_size,
            )
        else:
            self.device = device

        g = self.device.compute_with_storage_grid_size()
        self.grid_x, self.grid_y = int(g.x), int(g.y)
        self.preset = VLAJEPACompiledPreset(
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=self.num_cameras,
            buckets=self.buckets,
            mm_fidelity=int(mm_fidelity),
            att_fidelity=int(att_fidelity),
        )
        self.runtime = VLAJEPARuntimeRequest(num_steps=int(num_steps))
        self.kernel_digest = vla_jepa_kernel_digest()

        fid_name = {0: "LoFi", 2: "HiFi2", 3: "HiFi3", 4: "HiFi4"}[int(mm_fidelity)]

        # Host tokenizer + fast separable 1D camera formatter
        tok = PromptTokenizer(resolve_tokenizer_path(tokenizer_dir))
        self.formatter = VLAJEPAFormatter(
            tok,
            self.weights.get(PREFIX_TEXT + "embed_tokens.weight"),
            self.weights.stats,
            self.serving_cfg,
            num_cameras=self.num_cameras,
            buckets=self.buckets,
        )

        # Build all 3 persistent 8-bank bfp8 megakernels
        rd = make_reader(self.weights)
        self.vision = VisionMK(
            self.device, fold_vision(rd), slots=40, fidelity=fid_name, timings=self.timings
        )
        self.prefix = PrefixMK(
            self.device,
            extract_llm_layers(rd),
            buckets=self.buckets,
            num_cameras=self.num_cameras,
            fidelity=fid_name,
            timings=self.timings,
        )
        self.expert = ExpertMK(
            self.device,
            rd,
            has_state=self.has_state,
            slots=64,
            fidelity=fid_name,
            mlp_fidelity=expert_mlp_fidelity,
            timings=self.timings,
        )

        # Pre-allocate ALL fixed-address persistent I/O & inter-stage buffers BEFORE any trace capture
        self.registry = PersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG

        def _alloc(name: str, shape: Tuple[int, ...], dtype) -> Any:
            t = ttnn.from_torch(
                torch.zeros(*shape, dtype=torch.float32),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=dram,
            )
            return self.registry.register(name, t)

        for stage_name, stage_obj in (
            ("vision", self.vision),
            ("prefix", self.prefix),
            ("expert", self.expert),
        ):
            for idx, buf in enumerate(stage_obj.persistent()):
                self.registry.register(f"{stage_name}.p{idx}", buf)

        # Shared fixed-address buffers across all buckets
        self.pix_buf = _alloc("io.pix", (2, 1, 256, 768), ttnn.bfloat16)
        self.img_buf = _alloc("mid.img", (1, 1, 128, 2048), ttnn.bfloat16)
        self.deep_buf = [_alloc(f"mid.deep{i}", (1, 1, 128, 2048), ttnn.bfloat16) for i in range(3)]
        self.cond_buf = _alloc("mid.cond", (1, 1, 32, 2048), ttnn.bfloat16)
        self.noise_buf = _alloc("io.noise", (1, 1, 32, 32), ttnn.float32)
        self.state_buf = _alloc("io.state", (1, 1, 32, 32), ttnn.bfloat16) if self.has_state else None
        self.out_buf = _alloc("io.out", (1, 1, 32, 32), ttnn.float32)

        # Per-bucket fixed-address prompt buffers
        self.text_buf: Dict[int, Any] = {}
        self.mask_buf: Dict[int, Any] = {}
        self.rope_buf: Dict[int, Any] = {}
        for b in self.buckets:
            self.text_buf[b] = _alloc(f"b{b}.text", (1, 1, b, 2048), ttnn.bfloat16)
            self.mask_buf[b] = _alloc(f"b{b}.mask", (1, 1, b, b), ttnn.bfloat16)
            self.rope_buf[b] = _alloc(f"b{b}.rope", (1, 1, b, 256), ttnn.float32)

        # Seal persistent buffer registry BEFORE any Metal trace capture!
        self.registry.seal()

        # Pre-upload initial runtime step schedule into sealed DRAM buffers
        self.expert.ensure_runtime_steps(self.runtime.num_steps)

        self._traces: Dict[int, int] = {}
        self._last_prompt_key: Dict[int, Optional[Tuple[str, int]]] = {b: None for b in self.buckets}

        if warmup:
            self.warmup()

        ttnn.synchronize_device(self.device)
        self.timings["total_init_s"] = time.perf_counter() - t_init0

    @classmethod
    def from_pretrained(
        cls,
        weights_repo: str = DEFAULT_DEMO_WEIGHTS_REPO,
        **kwargs: Any,
    ) -> "VLAJEPAMegakernel":
        return cls(weights=weights_repo, **kwargs)

    @property
    def num_steps(self) -> int:
        return int(self.runtime.num_steps)

    def reconfigure_runtime_steps(self, num_steps: int) -> None:
        """Change runtime ``num_steps`` (1..16) & ``dt`` via 64B DRAM ctrl_buf (ZERO recompile, ZERO trace recapture!)."""
        n = int(num_steps)
        self.expert.ensure_runtime_steps(n)
        self.runtime.num_steps = n

    # ------------------------------------------------------------------ execution & traces
    def _enqueue_pipeline(self, bucket: int) -> None:
        cams = 1 if (self.num_cameras == 1 and self.vision.cam1) else 2
        self.vision.run(self.pix_buf, self.img_buf, self.deep_buf, cams=cams)
        self.prefix.run(
            bucket,
            self.text_buf[bucket],
            self.img_buf,
            self.deep_buf,
            self.mask_buf[bucket],
            self.rope_buf[bucket],
            self.cond_buf,
        )
        self.expert.run(self.cond_buf, self.noise_buf, self.state_buf, self.out_buf)

    def warmup(self) -> float:
        """Compile all programs eagerly FIRST, then capture ONE Metal trace per prompt bucket."""
        import ttnn

        t0 = time.perf_counter()
        # 1) Compile all bucket programs eagerly BEFORE any trace exists (zero trace-active allocations!)
        for b in self.buckets:
            if b not in self._traces:
                self._enqueue_pipeline(b)
        ttnn.synchronize_device(self.device)

        # 2) Capture 1 Metal trace per bucket
        if self.use_trace:
            self.registry.verify()
            for b in self.buckets:
                if b not in self._traces:
                    self.device.set_program_cache_misses_allowed(False)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        self._enqueue_pipeline(b)
                    finally:
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                        self.device.set_program_cache_misses_allowed(True)
                    self._traces[b] = tid
            ttnn.synchronize_device(self.device)
        dt = time.perf_counter() - t0
        self.timings["warmup_s"] = dt
        return dt

    def _upload_prompt(self, prompt: FormattedPrompt) -> None:
        import ttnn

        b = prompt.bucket
        if self._last_prompt_key[b] == prompt.key:
            return
        if prompt.host_cache is None:
            prompt.host_cache = {
                "text": ttnn.from_torch(
                    prompt.text_rows.reshape(1, 1, b, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                ),
                "mask": ttnn.from_torch(
                    prompt.mask.reshape(1, 1, b, b), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                ),
                "rope": ttnn.from_torch(
                    prompt.rope.reshape(1, 1, b, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT
                ),
            }
        hc = prompt.host_cache
        ttnn.copy_host_to_device_tensor(hc["text"], self.text_buf[b])
        ttnn.copy_host_to_device_tensor(hc["mask"], self.mask_buf[b])
        ttnn.copy_host_to_device_tensor(hc["rope"], self.rope_buf[b])
        self._last_prompt_key[b] = prompt.key

    def _upload_frame(
        self,
        pix: torch.Tensor,
        noise32: torch.Tensor,
        state32: Optional[torch.Tensor],
    ) -> None:
        import ttnn

        ht_p = ttnn.from_torch(pix, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ht_n = ttnn.from_torch(noise32, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht_p, self.pix_buf)
        ttnn.copy_host_to_device_tensor(ht_n, self.noise_buf)
        if self.has_state and state32 is not None and self.state_buf is not None:
            ht_s = ttnn.from_torch(state32, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(ht_s, self.state_buf)

    def run_device(self, bucket: int, *, use_trace: Optional[bool] = None) -> float:
        import ttnn

        tr = self.use_trace if use_trace is None else bool(use_trace)
        self.registry.verify()
        if tr:
            tid = self._traces.get(bucket)
            if tid is None:
                self.warmup()
                tid = self._traces[bucket]
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
            return (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        self._enqueue_pipeline(bucket)
        ttnn.synchronize_device(self.device)
        return (time.perf_counter() - t0) * 1e3

    def predict(
        self,
        images: Sequence[ImageLike],
        instruction: Optional[str] = None,
        state: Optional[Any] = None,
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        postprocess: bool = True,
        use_trace: Optional[bool] = None,
    ) -> VLAJEPAOutput:
        """Full end-to-end VLA-JEPA inference: cameras + instruction (+ state) -> ``[7, 7]`` actions + timings."""
        import ttnn

        with self._lock:
            t0 = time.perf_counter()
            if num_steps is not None and int(num_steps) != self.runtime.num_steps:
                self.reconfigure_runtime_steps(int(num_steps))

            prompt = self.formatter.format_prompt(
                DEFAULT_INSTRUCTION if instruction is None else instruction, bucket=prompt_bucket
            )
            pix = self.formatter.format_cameras(images)
            nz32 = self.formatter.format_noise(noise=noise, seed=seed)
            st32 = self.formatter.format_state(state) if self.has_state else None
            t1 = time.perf_counter()

            self._upload_prompt(prompt)
            self._upload_frame(pix, nz32, st32)
            t2 = time.perf_counter()

            device_ms = self.run_device(prompt.bucket, use_trace=use_trace)
            t3 = time.perf_counter()

            raw_32 = ttnn.to_torch(self.out_buf).float().reshape(32, 32)
            actions_norm = raw_32[:CHUNK_SIZE, :ACTION_DIM].clone()
            actions_phys = self.formatter.postprocess(actions_norm) if postprocess else actions_norm
            t4 = time.perf_counter()

            pre_ms = (t1 - t0) * 1e3
            up_ms = (t2 - t1) * 1e3
            rb_ms = (t4 - t3) * 1e3
            tot_ms = (t4 - t0) * 1e3
            return VLAJEPAOutput(
                actions=actions_phys.numpy().astype(np.float32),
                actions_norm=actions_norm.numpy().astype(np.float32),
                prompt_bucket=int(prompt.bucket),
                num_tokens=int(prompt.num_tokens),
                num_steps=int(self.runtime.num_steps),
                seed=None if noise is not None else seed,
                preprocess_ms=float(pre_ms),
                upload_ms=float(up_ms),
                device_ms=float(device_ms),
                readback_post_ms=float(rb_ms),
                total_ms=float(tot_ms),
                timing_ms={
                    "preprocess": round(pre_ms, 3),
                    "upload": round(up_ms, 3),
                    "inference": round(device_ms, 3),
                    "readback_post": round(rb_ms, 3),
                    "total": round(tot_ms, 3),
                },
            )

    __call__ = predict

    # ------------------------------------------------------------------ benchmarking & metadata
    def benchmark_replay(
        self,
        bucket: int,
        *,
        num_steps: Optional[int] = None,
        n_warmup: int = 5,
        n_iters: int = 25,
    ) -> Tuple[float, float, float]:
        """Measure steady-state Metal trace replay latency (median, p10, p90 ms)."""
        if num_steps is not None and int(num_steps) != self.runtime.num_steps:
            self.reconfigure_runtime_steps(int(num_steps))
        for _ in range(max(1, int(n_warmup))):
            self.run_device(bucket, use_trace=True)
        ts = [self.run_device(bucket, use_trace=True) for _ in range(int(n_iters))]
        arr = np.asarray(ts, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def benchmark_stages(
        self,
        bucket: int = 256,
        *,
        num_steps: Optional[int] = None,
        n_warmup: int = 5,
        n_iters: int = 25,
    ) -> Dict[str, Dict[str, float]]:
        """Measure isolated Metal trace latency and effective DRAM bandwidth of VISION, PREFIX, EXPERT."""
        import ttnn

        if num_steps is not None and int(num_steps) != self.runtime.num_steps:
            self.reconfigure_runtime_steps(int(num_steps))

        cams = 1 if (self.num_cameras == 1 and self.vision.cam1) else 2
        ns = self.runtime.num_steps
        stage_specs = [
            ("VISION", lambda: self.vision.run(self.pix_buf, self.img_buf, self.deep_buf, cams=cams), self.vision.arena_bytes),
            (
                "PREFIX",
                lambda: self.prefix.run(
                    bucket,
                    self.text_buf[bucket],
                    self.img_buf,
                    self.deep_buf,
                    self.mask_buf[bucket],
                    self.rope_buf[bucket],
                    self.cond_buf,
                ),
                self.prefix.arena_bytes,
            ),
            (
                "EXPERT",
                lambda: self.expert.run(self.cond_buf, self.noise_buf, self.state_buf, self.out_buf),
                self.expert.call_arena_bytes + ns * self.expert.step_arena_bytes,
            ),
        ]
        out: Dict[str, Dict[str, float]] = {}
        for name, fn, nbytes in stage_specs:
            self.device.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                fn()
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self.device.set_program_cache_misses_allowed(True)
            ttnn.synchronize_device(self.device)
            try:
                for _ in range(max(1, int(n_warmup))):
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(self.device)
                ts = []
                for _ in range(int(n_iters)):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(self.device)
                    ts.append((time.perf_counter() - t0) * 1e3)
                arr = np.asarray(ts, dtype=np.float64)
                med = float(np.median(arr))
                out[name] = {
                    "median_ms": round(med, 2),
                    "p10_ms": round(float(np.percentile(arr, 10)), 2),
                    "p90_ms": round(float(np.percentile(arr, 90)), 2),
                    "arena_mb": round(nbytes / 1e6, 1),
                    "eff_gbps": round(nbytes / (med * 1e6), 1),
                }
            finally:
                ttnn.release_trace(self.device, tid)
        return out

    def info(self) -> Dict[str, Any]:
        meta = preset_metadata_dict(self.preset, self.runtime)
        meta["model"] = "vla-jepa-base-p150"
        meta["weights_repo"] = self.weights_repo
        meta["has_state_input"] = self.has_state
        meta["use_trace"] = self.use_trace
        meta["traces_captured"] = len(self._traces)
        meta["persistent_registry_sealed"] = self.registry._sealed
        meta["arena_mb"] = {
            "vision": round(self.vision.arena_bytes / 1e6, 1),
            "prefix": round(self.prefix.arena_bytes / 1e6, 1),
            "expert_call": round(self.expert.call_arena_bytes / 1e6, 1),
            "expert_step": round(self.expert.step_arena_bytes / 1e6, 1),
        }
        meta["init_timings_s"] = {k: round(v, 2) for k, v in self.timings.items()}
        return meta

    def release_traces(self) -> None:
        import ttnn

        for tid in list(self._traces.values()):
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()

    def close(self) -> None:
        import ttnn

        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
