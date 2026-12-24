# SPDX-License-Identifier: Apache-2.0
"""End-to-end LaWAM Blackhole modular persistent megakernel with Compiled/Runtime separation & Metal trace replay.

Runs all 6 persistent ``ttnn.generic_op`` device programs back-to-back inside **ONE Metal trace per prompt bucket**:
  1. ``VISION``      (``VisionMK``):     Qwen3-VL-2B 24L ViT + DeepStack mergers (2 cameras, 256x256 -> 128 x 2048)
  2. ``PREFIX``      (``PrefixMK``):     Qwen3-VL-2B 16L LM + final RMSNorm -> ``h_vlm [S_b, 2048]``
  3. ``DINOV3``      (``DINOv3MK``):     DINOv3 ViT-B/16 11L (``n=-2``) + affine-free LN -> ``h_t [256, 768]``
  4. ``LAM_DECODER`` (``LAMDecoderMK``): VLMToLAMQFormer + 12L AdaLN LAMDecoderV2 + last_ln -> ``h_t1_pred [256, 768]``
  5. ``DIT_PREP``    (``DiTPrepMK``):    enc_vlm (2048->768 + LN) + all 8 cross-attention layers' K/V
  6. ``DIT_LOOP``    (``DiTLoopMK``):    16L AlternateVLDiT x runtime ``num_steps`` Euler steps (L1-resident K/V)

Memory & Trace Invariant:
  - Every persistent weight arena, staging buffer, intermediate tensor, and per-bucket I/O tensor is allocated
    once at init, registered in ``PersistentBufferRegistry``, and **sealed** before any Metal trace capture.
  - Runtime parameters (``num_steps`` in ``1..16``, ``dt = 1/num_steps``, ``embodiment_id`` in ``0..31``,
    ``prompt_bucket``, ``seed``/``noise``, images, and language prompt) vary without recompiling any C++ kernel.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    open_megakernel_device,
)

from .config import (
    DEFAULT_ACTION_HZ,
    DEFAULT_BUCKETS,
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_EMBODIMENT_ID,
    DEFAULT_INSTRUCTION,
    DEFAULT_NUM_STEPS,
    DIT_ACTION_HORIZON,
    DIT_OUT_ACTION_DIM,
    LaWAMCompiledPreset,
    LaWAMRuntimeRequest,
    lawam_kernel_digest,
    preset_metadata_dict,
)
from .mk_dinov3.arena import fold_dinov3
from .mk_dinov3.program import DINOv3MK
from .mk_dit.loop import DiTLoopMK
from .mk_dit.prep import DiTPrepMK
from .mk_lam_dec.arena import fold_lam_decoder
from .mk_lam_dec.program import LAMDecoderMK
from .mk_prefix.arena import extract_llm_layers
from .mk_prefix.program import PrefixMK
from .mk_vision.arena import fold_vision
from .mk_vision.program import VisionMK
from .preprocess import FormattedPrompt, ImageLike, LaWAMFormatter, LaWAMTokenizer
from .weights import LaWAMWeights, load_lawam_weights, make_reader, resolve_tokenizer_path


class LaWAMMegakernelModel:
    """Modular persistent Blackhole megakernel policy for LaWAM (World Action Model)."""

    def __init__(
        self,
        weights: Union[str, LaWAMWeights] = DEFAULT_DEMO_WEIGHTS_REPO,
        *,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        tokenizer_dir: Optional[str] = None,
        buckets: Sequence[int] = DEFAULT_BUCKETS,
        default_num_steps: int = DEFAULT_NUM_STEPS,
        default_embodiment_id: int = DEFAULT_EMBODIMENT_ID,
        action_hz: float = DEFAULT_ACTION_HZ,
        use_trace: bool = True,
        trace_region_size: int = 32_000_000,
    ):
        import ttnn

        t_init0 = time.perf_counter()
        self.timings: Dict[str, float] = {}

        if isinstance(weights, LaWAMWeights):
            self.weights = weights
            self.weights_repo = str(weights.ckpt_dir)
        else:
            self.weights_repo = str(weights)
            t_w0 = time.perf_counter()
            self.weights = load_lawam_weights(self.weights_repo)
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
        self.buckets = tuple(sorted(int(b) for b in buckets))
        self.use_trace = bool(use_trace)

        self.preset = LaWAMCompiledPreset(
            grid_x=gx,
            grid_y=gy,
            num_cameras=2,
            buckets=self.buckets,
        )
        self.default_runtime = LaWAMRuntimeRequest(
            num_steps=int(default_num_steps),
            embodiment_id=int(default_embodiment_id),
            action_hz=float(action_hz),
        )
        self.kernel_digest = lawam_kernel_digest()

        # Host tokenizer + bit-exact preprocessor/postprocessor
        tok = LaWAMTokenizer(resolve_tokenizer_path(tokenizer_dir))
        self.formatter = LaWAMFormatter(
            tok,
            self.weights.get("model.policy_backend.vlm.model.language_model.embed_tokens.weight"),
            self.weights.get("model.policy_backend.act_query").reshape(-1, 2048),
            self.weights.get("model.policy_backend.flow_action_query").reshape(-1, 2048),
            self.weights.post_stats,
            self.weights.config,
            buckets=self.buckets,
        )

        # Build all 6 persistent generic_op stages
        rd = make_reader(self.weights)
        self.vision = VisionMK(self.device, fold_vision(rd), slots=40, timings=self.timings)
        llm_layers, llm_norm = extract_llm_layers(rd)
        self.prefix = PrefixMK(self.device, llm_layers, llm_norm, buckets=self.buckets, timings=self.timings)
        self.dinov3 = DINOv3MK(self.device, fold_dinov3(rd), slots=64, timings=self.timings)
        self.lam_dec = LAMDecoderMK(self.device, fold_lam_decoder(rd), slots=60, timings=self.timings)
        self.dit_prep = DiTPrepMK(self.device, rd, slots=24, timings=self.timings)
        self.dit_loop = DiTLoopMK(
            self.device,
            self.weights,
            slots=64,
            action_hz=float(action_hz),
            max_steps=16,
            timings=self.timings,
        )

        # Pre-allocate ALL fixed-address persistent I/O & inter-stage buffers BEFORE any Metal trace capture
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

        # Register every stage's persistent arenas/constants/staging buffers
        for stage_name, stage_obj in (
            ("vision", self.vision),
            ("prefix", self.prefix),
            ("dinov3", self.dinov3),
            ("lam_dec", self.lam_dec),
            ("dit_prep", self.dit_prep),
            ("dit_loop", self.dit_loop),
        ):
            for idx, buf in enumerate(stage_obj.persistent()):
                self.registry.register(f"{stage_name}.p{idx}", buf)

        # Shared fixed-address buffers across all prompt buckets
        self.pix_qwen = _alloc("io.pix_qwen", (2, 1, 256, 768), ttnn.bfloat16)
        self.pix_dino = _alloc("io.pix_dino", (1, 1, 288, 768), ttnn.bfloat16)
        self.img = _alloc("mid.img", (1, 1, 128, 2048), ttnn.bfloat16)
        self.deep = [_alloc(f"mid.deep{i}", (1, 1, 128, 2048), ttnn.bfloat16) for i in range(3)]
        self.ht = _alloc("mid.ht", (1, 1, 256, 768), ttnn.bfloat16)
        self.ht1 = _alloc("mid.ht1", (1, 1, 256, 768), ttnn.bfloat16)
        self.kv_img = _alloc("mid.kv_img", (1, 1, 16 * 4 * 2 * 512, 64), ttnn.bfloat16)
        self.noise_buf = _alloc("io.noise", (1, 1, 32, 32), ttnn.float32)
        self.actions_out = _alloc("io.actions_out", (1, 1, 32, 32), ttnn.float32)

        # Per-bucket fixed-address buffers (pre-allocated for every compiled prompt bucket)
        self.text_buf: Dict[int, Any] = {}
        self.place_buf: Dict[int, Any] = {}
        self.hvlm_buf: Dict[int, Any] = {}
        self.act_sel_buf: Dict[int, Any] = {}
        self.vlm_mask_buf: Dict[int, Any] = {}
        self.kv_vlm_buf: Dict[int, Any] = {}
        for b in self.buckets:
            self.text_buf[b] = _alloc(f"b{b}.text", (1, 1, b, 2048), ttnn.bfloat16)
            self.place_buf[b] = _alloc(f"b{b}.place", (1, 1, b, 128), ttnn.bfloat16)
            self.hvlm_buf[b] = _alloc(f"b{b}.hvlm", (1, 1, b, 2048), ttnn.bfloat16)
            self.act_sel_buf[b] = _alloc(f"b{b}.act_sel", (1, 1, 32, b), ttnn.bfloat16)
            self.vlm_mask_buf[b] = _alloc(f"b{b}.vlm_mask", (1, 1, 32, b), ttnn.bfloat16)
            self.kv_vlm_buf[b] = _alloc(f"b{b}.kv_vlm", (1, 1, 16 * 4 * 2 * b, 64), ttnn.bfloat16)

        # Seal persistent buffer registry BEFORE any Metal trace capture!
        self.registry.seal()

        # Trace table keyed by (bucket, num_steps, embodiment_id): 1 Metal trace per active bucket/runtime
        self._traces: Dict[Tuple[int, int, int], int] = {}
        self._last_prompt_key: Dict[int, Optional[Tuple[str, int]]] = {b: None for b in self.buckets}
        self._compiled_keys: set = set()

        # Pre-upload default step_mod into sealed buffer
        self.dit_loop.ensure_step_mod(self.default_runtime.num_steps)
        ttnn.synchronize_device(self.device)
        self.timings["total_init_s"] = time.perf_counter() - t_init0

    # ------------------------------------------------------------------ execution
    def _enqueue_pipeline(self, bucket: int, num_steps: int, embodiment_id: int) -> None:
        self.vision.run(self.pix_qwen, self.img, self.deep)
        self.prefix.run(
            bucket,
            self.text_buf[bucket],
            self.img,
            self.deep,
            self.place_buf[bucket],
            self.hvlm_buf[bucket],
        )
        self.dinov3.run(self.pix_dino, self.ht)
        self.lam_dec.run(
            bucket,
            self.ht,
            self.hvlm_buf[bucket],
            self.act_sel_buf[bucket],
            self.ht1,
        )
        self.dit_prep.run(
            bucket,
            self.hvlm_buf[bucket],
            self.ht,
            self.ht1,
            self.kv_vlm_buf[bucket],
            self.kv_img,
        )
        self.dit_loop.run(
            bucket,
            self.kv_vlm_buf[bucket],
            self.kv_img,
            self.vlm_mask_buf[bucket],
            self.noise_buf,
            self.actions_out,
            num_steps=num_steps,
            embodiment_id=embodiment_id,
        )

    def _ensure_trace(self, bucket: int, num_steps: int, embodiment_id: int) -> int:
        import ttnn

        tkey = (int(bucket), int(num_steps), int(embodiment_id))
        tid = self._traces.get(tkey)
        if tid is not None:
            return tid

        # 1) Ensure step_mod is resident in sealed buffer BEFORE warmup & capture
        self.dit_loop.ensure_step_mod(num_steps)

        # 2) Eager warmup compiles/caches all 6 programs BEFORE begin_trace_capture
        self._enqueue_pipeline(bucket, num_steps, embodiment_id)
        ttnn.synchronize_device(self.device)
        self._compiled_keys.add(tkey)

        # 3) Capture ALL 6 persistent generic_op programs in ONE Metal trace!
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        self._enqueue_pipeline(bucket, num_steps, embodiment_id)
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        self._traces[tkey] = tid
        return tid

    def _upload_prompt(self, prompt: FormattedPrompt) -> None:
        import ttnn

        b = prompt.bucket
        if self._last_prompt_key[b] == prompt.key:
            return
        if prompt.host_cache is None:
            prompt.host_cache = {
                "text": ttnn.from_torch(
                    prompt.text_rows.reshape(1, 1, b, 2048).to(torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                ),
                "place": ttnn.from_torch(
                    prompt.place.reshape(1, 1, b, 128).to(torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                ),
                "act_sel": ttnn.from_torch(
                    prompt.act_sel.reshape(1, 1, 32, b).to(torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                ),
                "vlm_mask": ttnn.from_torch(
                    prompt.vlm_key_mask.reshape(1, 1, 32, b).to(torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                ),
            }
        hc = prompt.host_cache
        ttnn.copy_host_to_device_tensor(hc["text"], self.text_buf[b])
        ttnn.copy_host_to_device_tensor(hc["place"], self.place_buf[b])
        ttnn.copy_host_to_device_tensor(hc["act_sel"], self.act_sel_buf[b])
        ttnn.copy_host_to_device_tensor(hc["vlm_mask"], self.vlm_mask_buf[b])
        self._last_prompt_key[b] = prompt.key

    def _upload_frame(self, pix_qwen: torch.Tensor, pix_dino: torch.Tensor, noise: torch.Tensor) -> None:
        import ttnn

        ht_q = ttnn.from_torch(pix_qwen.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ht_d = ttnn.from_torch(pix_dino.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ht_n = ttnn.from_torch(noise.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ht_q, self.pix_qwen)
        ttnn.copy_host_to_device_tensor(ht_d, self.pix_dino)
        ttnn.copy_host_to_device_tensor(ht_n, self.noise_buf)

    def run_device(
        self,
        bucket: int,
        *,
        num_steps: Optional[int] = None,
        embodiment_id: Optional[int] = None,
        use_trace: Optional[bool] = None,
    ) -> float:
        """Execute all 6 stages on device (via Metal trace replay or eager) and return device time in ms."""
        import ttnn

        ns = self.default_runtime.num_steps if num_steps is None else int(num_steps)
        emb = self.default_runtime.embodiment_id if embodiment_id is None else int(embodiment_id)
        tr = self.use_trace if use_trace is None else bool(use_trace)

        self.registry.verify()
        self.dit_loop.ensure_step_mod(ns)

        if tr:
            tid = self._ensure_trace(bucket, ns, emb)
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
            return (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        self._enqueue_pipeline(bucket, ns, emb)
        ttnn.synchronize_device(self.device)
        return (time.perf_counter() - t0) * 1e3

    def predict_chunk(
        self,
        agentview_rgb: ImageLike,
        wrist_rgb: ImageLike,
        instruction: Optional[str] = None,
        *,
        runtime: Optional[LaWAMRuntimeRequest] = None,
        num_steps: Optional[int] = None,
        embodiment_id: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        postprocess: bool = True,
        use_trace: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Full end-to-end LaWAM policy inference: cameras + prompt -> ``[8, 7]`` actions + timings."""
        import ttnn

        t_e2e0 = time.perf_counter()
        rt = self.default_runtime if runtime is None else runtime
        ns = rt.num_steps if num_steps is None else int(num_steps)
        emb = rt.embodiment_id if embodiment_id is None else int(embodiment_id)
        pb = rt.prompt_bucket if prompt_bucket is None else int(prompt_bucket)
        sd = rt.seed if seed is None else seed

        prompt = self.formatter.format_prompt(DEFAULT_INSTRUCTION if instruction is None else instruction, bucket=pb)
        pix_qwen, pix_dino = self.formatter.format_cameras(agentview_rgb, wrist_rgb)
        noise_32 = self.formatter.format_noise(noise=noise, seed=sd)

        self._upload_prompt(prompt)
        self._upload_frame(pix_qwen, pix_dino, noise_32)

        device_ms = self.run_device(prompt.bucket, num_steps=ns, embodiment_id=emb, use_trace=use_trace)

        raw_32 = ttnn.to_torch(self.actions_out).float().reshape(32, 32)
        actions_norm = raw_32[:DIT_ACTION_HORIZON, :32].clone()
        actions_out = (
            self.formatter.postprocess_actions(actions_norm[:, :DIT_OUT_ACTION_DIM])
            if postprocess
            else actions_norm[:, :DIT_OUT_ACTION_DIM]
        )
        e2e_ms = (time.perf_counter() - t_e2e0) * 1e3
        return {
            "actions": actions_out.numpy().astype(np.float32),
            "actions_norm": actions_norm.numpy().astype(np.float32),
            "device_ms": float(device_ms),
            "e2e_ms": float(e2e_ms),
            "prompt_bucket": int(prompt.bucket),
            "real_len": int(prompt.real_len),
            "num_steps": int(ns),
            "embodiment_id": int(emb),
        }

    def benchmark_preset(
        self,
        bucket: int,
        num_steps: int,
        *,
        embodiment_id: Optional[int] = None,
        warmup: int = 3,
        iters: int = 20,
    ) -> Dict[str, float]:
        """Measure steady-state Metal trace replay latency (median / p10 / p90 / mean ms) for ``(bucket, num_steps)``."""
        emb = self.default_runtime.embodiment_id if embodiment_id is None else int(embodiment_id)
        # Ensure valid prompt & inputs are populated in the bucket buffers
        prompt = self.formatter.format_prompt(DEFAULT_INSTRUCTION, bucket=bucket)
        self._upload_prompt(prompt)
        z_img = np.zeros((256, 256, 3), dtype=np.uint8)
        pq, pd = self.formatter.format_cameras(z_img, z_img)
        self._upload_frame(pq, pd, self.formatter.format_noise(seed=0))

        for _ in range(max(1, int(warmup))):
            self.run_device(bucket, num_steps=num_steps, embodiment_id=emb, use_trace=True)

        times = [
            self.run_device(bucket, num_steps=num_steps, embodiment_id=emb, use_trace=True)
            for _ in range(int(iters))
        ]
        arr = np.asarray(times, dtype=np.float64)
        return {
            "bucket": int(bucket),
            "num_steps": int(num_steps),
            "median_ms": round(float(np.median(arr)), 2),
            "p10_ms": round(float(np.percentile(arr, 10)), 2),
            "p90_ms": round(float(np.percentile(arr, 90)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
        }

    def metadata(self) -> Dict[str, Any]:
        meta = preset_metadata_dict(self.preset, self.default_runtime)
        meta["weights_repo"] = self.weights_repo
        meta["use_trace"] = self.use_trace
        meta["traces_captured"] = len(self._traces)
        meta["persistent_registry_sealed"] = self.registry._sealed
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
