"""``Cosmos3EdgeMegakernel``: 3-stage modular persistent Blackhole megakernel with sealed buffers & Metal trace replay.

Modular persistent ``ttnn.generic_op`` stages captured in sealed Metal traces per prompt bucket:
  0. ``C3E_VAE_ENC``      (persistent ``ttnn.generic_op``): On-device Blackhole Wan2.2 2D VAE Encoder
                          (`192x320 -> 10x20x48`) + Fused `quant_conv`/standardize + Direct In-Place 2x2
                          patchify into `x_vid[0..49]` (~4.1 ms vs ~120 ms Host CPU!)
  1. ``C3E_PREFIX``       (persistent ``ttnn.generic_op``): On-device Token Embedding + 28L Nemotron-3 Dense VL
                          Understanding Pathway (50/50 West/East bank-local 8-bank bfp8 QKV/O/UP/DOWN,
                          100% L1-resident activations, fused RMSNorm, dual K_und & k_norm_und_for_gen M-RoPE,
                          1-pass rt=2 ROW_MOP causal FlashAttn) -> 28 consolidated bfp8 `(K_und_for_gen, V_und)` caches
  2. ``C3E_GEN_DENOISE``  (persistent ``ttnn.generic_op``): Multi-step Flow/UniPC/Euler Generation Denoising Loop
                          (vae2llm + action2llm/modality + masked timestep embed + 28L Nemotron-3 Dense VL Gen
                          over GT=9 tile-aligned [video(256) | action(32)] on 99 compute cores, 50/50 West/East
                          bank-local 8-bank feeder, sharded 28L bfp8 prefix KV in L1, 1-pass rt=2 ROW_MOP Joint
                          Bidirectional FlashAttn over [PT | 9], llm2vae/llm2action, exact fp32 UniPC/Euler ODE step)

Dynamic runtime parameters (``num_steps``, ``sampler``, ``sampling_shift``, ``dt``) live in fixed-address
``CTRL_SCHED`` & ``T_EMB`` DRAM buffers -> ZERO C++ recompilation AND ZERO Metal trace recapture on reconfigure!
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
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
from .gen_program import C3EGenProgram, C3EGenWeightsOnDevice
from .prefix_program import C3EPrefixProgram, C3EPrefixWeightsOnDevice
from .vae_program import (
    C3EVAEProgram,
    C3EVAEWeightsOnDevice,
    patchify_canvas_for_bh_vae,
)
from .weights import (
    Cosmos3EdgeFoldedWeights,
    load_cosmos3_edge_weights,
)


@dataclass
class Cosmos3EdgePrediction:
    actions: np.ndarray            # [16, 7] LIBERO 7-DoF float32 [dpos(3), axis_angle(3), gripper(1)]
    actions_10d: np.ndarray        # [16, 10] unnormalized 10D [dpos(3), rot6d(6), gripper(1)]
    actions_norm: np.ndarray       # [16, 10] normalized model-space float32
    video_latents: Optional[torch.Tensor]  # [1, 48, 5, 10, 20] fp32 (when return_video=True)
    prompt_bucket: int
    num_steps: int
    sampler: str
    device_ms: float
    vae_ms: float
    upload_ms: float
    preprocess_ms: float
    total_ms: float


class Cosmos3EdgeMegakernel:
    """3-stage modular persistent Blackhole megakernel host for NVIDIA Cosmos3-Edge (`lerobot/Cosmos3-Edge-Policy-LIBERO`)."""

    def __init__(
        self,
        device,
        weights: Cosmos3EdgeFoldedWeights,
        *,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        sampler: str = C.DEFAULT_SAMPLER,
        sampling_shift: float = C.DEFAULT_SAMPLING_SHIFT,
        dt: Optional[float] = None,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        load_vae: bool = True,
        warmup: bool = True,
    ) -> None:
        import ttnn

        del load_vae  # Wan2.2 VAE Encoder always runs on-device on Blackhole via Stage 0 (C3E_VAE_ENC)!
        self.device = device
        self.weights = weights
        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10
        self.num_cameras = C.NUM_CAMERAS
        self.prompt_buckets = tuple(sorted(int(b) for b in prompt_buckets))
        for b in self.prompt_buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"Unsupported prompt_bucket={b} (expected in {C.SUPPORTED_PROMPT_BUCKETS})")

        self.chunk_size = int(weights.chunk_size)
        self.action_dim = int(weights.original_action_dim)
        self.num_steps = int(num_steps)
        self.sampler = str(sampler).strip().lower()
        self.sampling_shift = float(sampling_shift)
        self.dt = dt

        env_mf = os.environ.get("C3E_MM_FID")
        env_af = os.environ.get("C3E_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.kernel_digest = C.cosmos3_edge_kernel_digest()
        self.tokenizer = C.Cosmos3EdgeTokenizer(
            Path(weights.snapshot_dir) / "tokenizer",
            view_description=weights.view_description,
            fps=weights.fps,
            chunk_size=self.chunk_size,
            use_state=False,
        )

        # Build CompiledPreset per prompt bucket
        self.presets: Dict[int, C.Cosmos3EdgeCompiledPreset] = {
            b: C.make_preset(
                prompt_bucket=b,
                grid_x=self.grid_x,
                grid_y=self.grid_y,
                num_cameras=self.num_cameras,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            for b in self.prompt_buckets
        }
        max_pt = max(p.pt for p in self.presets.values())

        # Allocate EVERY persistent buffer across ALL 3 stages & ALL buckets BEFORE any Metal trace capture!
        self.registry = PersistentBufferRegistry()
        self.vae_shared = C3EVAEWeightsOnDevice(device, weights, registry=self.registry)
        self.prefix_shared = C3EPrefixWeightsOnDevice(
            device, weights, max_pt=max_pt, registry=self.registry, ncol=self.grid_x
        )
        self.gen_shared = C3EGenWeightsOnDevice(
            device,
            weights,
            max_pt=max_pt,
            registry=self.registry,
            consts=self.prefix_shared.consts,
            ncol=self.grid_x,
        )
        self.gen_shared.upload_schedule(
            self.num_steps, sampler=self.sampler, sampling_shift=self.sampling_shift, dt=self.dt
        )

        self.vae_prog = C3EVAEProgram(device, self.vae_shared, ncol=self.grid_x)
        self.prefix_progs: Dict[int, C3EPrefixProgram] = {
            b: C3EPrefixProgram(device, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.gen_progs: Dict[int, C3EGenProgram] = {
            b: C3EGenProgram(device, self.gen_shared, self.presets[b]) for b in self.prompt_buckets
        }

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.bucket_bufs: Dict[int, Dict[str, Any]] = {}
        for b in self.prompt_buckets:
            p = self.presets[b].prompt_bucket
            g = C.GEN_ROWS_PAD
            self.bucket_bufs[b] = {
                "tokens": self.registry.register(
                    f"b{b}/tokens",
                    ttnn.from_torch(
                        torch.zeros(1, p, dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "mask_2d": self.registry.register(
                    f"b{b}/mask_2d",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([p, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
                ),
                "cos_p": self.registry.register(
                    f"b{b}/cos_p",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "sin_p": self.registry.register(
                    f"b{b}/sin_p",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "mask_gen": self.registry.register(
                    f"b{b}/mask_gen",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([TILE, p + g]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "cos_g": self.registry.register(
                    f"b{b}/cos_g",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([g, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "sin_g": self.registry.register(
                    f"b{b}/sin_g",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([g, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
            }

        self.vae_trace: Optional[Any] = None  # isolated Stage 0: C3E_VAE_ENC
        self.traces: Dict[int, Any] = {}      # full pipeline trace: C3E_VAE_ENC + C3E_PREFIX + C3E_GEN_DENOISE
        self.gen_traces: Dict[int, Any] = {}  # cached-prompt trace: C3E_VAE_ENC + C3E_GEN_DENOISE
        self._resident_prompt_kv: Optional[Tuple[int, str]] = None
        self._host_prompt_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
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
    ) -> "Cosmos3EdgeMegakernel":
        weights = load_cosmos3_edge_weights(repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    def _enqueue_vae(self) -> None:
        self.vae_prog.run(
            self.vae_shared.pix_patch,
            self.vae_shared.cond_lat,
            self.gen_shared.x_vid,
            patch_xvid=True,
        )

    def _enqueue_prefix(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.prefix_progs[bucket].run(bb["tokens"], bb["mask_2d"], bb["cos_p"], bb["sin_p"])

    def _enqueue_gen(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.gen_progs[bucket].run(
            self.prefix_shared.k_all,
            self.prefix_shared.v_all,
            bb["mask_gen"],
            bb["cos_g"],
            bb["sin_g"],
        )

    @torch.no_grad()
    def encode_condition_frame(self, pixel_values_videos_gen: torch.Tensor) -> torch.Tensor:
        """Encode 1 condition canvas frame ``[1, 3, 1, 192, 320]`` -> normalized ``[1, 48, 1, 10, 20]`` fp32 on Blackhole."""
        import ttnn

        pix_host = patchify_canvas_for_bh_vae(pixel_values_videos_gen)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pix_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.vae_shared.pix_patch,
        )
        if self.vae_trace is not None:
            ttnn.execute_trace(self.device, self.vae_trace, cq_id=0, blocking=True)
        else:
            self._enqueue_vae()
            ttnn.synchronize_device(self.device)
        raw = ttnn.to_torch(self.vae_shared.cond_lat).float()  # [10*32, 64]
        return raw.reshape(C.LATENT_H, TILE, 64)[:, : C.LATENT_W, : C.VAE_Z_DIM].permute(2, 0, 1).unsqueeze(0).unsqueeze(2).contiguous()

    def _get_cached_prompt_host(self, bucket: int, instruction: str, ids: Sequence[int]) -> Dict[str, Any]:
        import ttnn

        key = (bucket, instruction)
        cached = self._host_prompt_cache.get(key)
        if cached is not None:
            return cached
        inp = C.build_prompt_and_gen_inputs(ids, self.presets[bucket])
        entry = {
            "tokens": ttnn.from_torch(inp["tokens"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "mask_2d": ttnn.from_torch(inp["mask_2d"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p": ttnn.from_torch(inp["cos_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p": ttnn.from_torch(inp["sin_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "mask_gen": ttnn.from_torch(inp["mask_gen"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_g": ttnn.from_torch(inp["cos_g"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_g": ttnn.from_torch(inp["sin_g"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "n_valid_prefix": inp["n_valid_prefix"],
        }
        self._host_prompt_cache[key] = entry
        return entry

    def select_prompt_bucket(
        self, instruction: str, override: Optional[int] = None
    ) -> Tuple[int, List[int]]:
        ids = self.tokenizer.tokenize(instruction)
        seq_len = len(ids)
        if override is not None:
            b = int(override)
            if b not in self.presets:
                raise ValueError(f"prompt_bucket={b} not in configured buckets {self.prompt_buckets}")
            if seq_len > b:
                raise ValueError(f"Tokenized prompt length {seq_len} exceeds bucket {b}")
            return b, ids
        for b in self.prompt_buckets:
            if seq_len <= b:
                return b, ids
        raise ValueError(
            f"Tokenized prompt length {seq_len} exceeds largest prompt bucket {self.prompt_buckets[-1]}"
        )

    def warmup(self) -> float:
        """Eager-compile all 3 stages & buckets, seal persistent registry, & capture Metal traces."""
        import ttnn

        t0 = time.perf_counter()
        put = ttnn.copy_host_to_device_tensor

        # Use a fast 1-step dummy schedule during eager compile + trace capture, then restore configured schedule!
        self.gen_shared.upload_schedule(1, sampler="euler", sampling_shift=self.sampling_shift)

        # Populate safe finite warmup inputs
        zero_pix = torch.zeros(C.CANVAS_H // 2 * C.CANVAS_W // 2, TILE, dtype=torch.bfloat16)
        put(ttnn.from_torch(zero_pix, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.vae_shared.pix_patch)
        for b in self.prompt_buckets:
            warm_str = "" if b < 192 else "Execute the robot action."
            ids = self.tokenizer.tokenize(warm_str)
            ph = self._get_cached_prompt_host(b, warm_str, ids)
            bb = self.bucket_bufs[b]
            for k in ("tokens", "mask_2d", "cos_p", "sin_p", "mask_gen", "cos_g", "sin_g"):
                put(ph[k], bb[k])
        ttnn.synchronize_device(self.device)

        # 1. Eager compile ALL stages & buckets FIRST (before sealing!)
        self._enqueue_vae()
        for b in self.prompt_buckets:
            if b not in self.traces:
                self._enqueue_prefix(b)
                self._enqueue_gen(b)
        ttnn.synchronize_device(self.device)

        # 2. Seal persistent buffer addresses!
        self.registry.seal()

        # 3. Capture isolated Stage 0 + full-pipeline & cached-prompt Metal traces per bucket
        if self.vae_trace is None:
            self.device.set_program_cache_misses_allowed(False)
            tid_v = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                self._enqueue_vae()
            finally:
                ttnn.end_trace_capture(self.device, tid_v, cq_id=0)
                self.device.set_program_cache_misses_allowed(True)
            self.vae_trace = tid_v

        for b in self.prompt_buckets:
            if b not in self.traces:
                self.device.set_program_cache_misses_allowed(False)
                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    self._enqueue_vae()
                    self._enqueue_prefix(b)
                    self._enqueue_gen(b)
                finally:
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    self.device.set_program_cache_misses_allowed(True)
                self.traces[b] = tid

            if b not in self.gen_traces:
                self.device.set_program_cache_misses_allowed(False)
                tid_g = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    self._enqueue_vae()
                    self._enqueue_gen(b)
                finally:
                    ttnn.end_trace_capture(self.device, tid_g, cq_id=0)
                    self.device.set_program_cache_misses_allowed(True)
                self.gen_traces[b] = tid_g

        # Restore configured runtime schedule (ZERO recompile, ZERO trace recapture!)
        self.gen_shared.upload_schedule(
            self.num_steps, sampler=self.sampler, sampling_shift=self.sampling_shift, dt=self.dt
        )
        self._resident_prompt_kv = None
        ttnn.synchronize_device(self.device)
        return time.perf_counter() - t0

    def reconfigure_runtime(
        self,
        *,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        sampling_shift: Optional[float] = None,
        dt: Optional[float] = None,
    ) -> None:
        """Update runtime ``num_steps``, ``sampler``, ``sampling_shift``, or ``dt`` with ZERO recompile & ZERO trace recapture!"""
        if num_steps is not None:
            if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
                raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
            self.num_steps = int(num_steps)
        if sampler is not None:
            self.sampler = str(sampler).strip().lower()
        if sampling_shift is not None:
            self.sampling_shift = float(sampling_shift)
        self.dt = dt
        self.gen_shared.upload_schedule(
            self.num_steps, sampler=self.sampler, sampling_shift=self.sampling_shift, dt=self.dt
        )

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
        *,
        seed: Optional[int] = 0,
        video_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        reuse_prompt_kv: bool = True,
        return_video: bool = False,
    ) -> Cosmos3EdgePrediction:
        """Run one closed-loop Cosmos3-Edge chunk prediction via 3-stage Metal trace replay on Blackhole."""
        import ttnn

        del state  # use_state=False in Cosmos3-Edge-Policy-LIBERO
        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} images [agentview, wrist], got {len(images)}")

        t_total0 = time.perf_counter()
        if num_steps is not None or sampler is not None:
            self.reconfigure_runtime(num_steps=num_steps, sampler=sampler)

        bucket, ids = self.select_prompt_bucket(instruction, override=prompt_bucket)
        prompt_host = self._get_cached_prompt_host(bucket, instruction, ids)

        # 1. Video canvas preprocessing + patch_size=2 unshuffle (VAE runs ON-DEVICE in Stage 0!)
        pixel_gen = C.compose_libero_canvas(images[0], images[1])
        pix_host = patchify_canvas_for_bh_vae(pixel_gen)

        # 2. Initialize noisy flow state (Stage 0 C3E_VAE_ENC overwrites frame 0 rows 0..49 in-place!)
        g = torch.Generator().manual_seed(0 if seed is None else int(seed)) if (video_noise is None or action_noise is None) else None
        if video_noise is None:
            vid_lat = torch.randn(
                1, C.VAE_Z_DIM, C.NUM_LATENT_FRAMES, C.LATENT_H, C.LATENT_W, generator=g, dtype=torch.float32
            )
        else:
            vid_lat = video_noise.float().clone()

        if action_noise is None:
            act_nz = torch.randn(C.CHUNK_SIZE, C.ORIGINAL_ACTION_DIM, generator=g, dtype=torch.float32)
        else:
            act_nz = action_noise.reshape(-1, action_noise.shape[-1]).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM]

        vid_pad = C.patchify_video_latents_padded(vid_lat)  # [256, 192] fp32
        act_pad = torch.zeros(TILE, C.MAX_ACTION_DIM, dtype=torch.float32)
        act_pad[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM] = act_nz

        h_pix = ttnn.from_torch(pix_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        h_vid = ttnn.from_torch(vid_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        h_act = ttnn.from_torch(act_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        t_pre1 = time.perf_counter()

        # 3. Verify sealed persistent addresses & stream inputs on cq_id=0 (NO redundant pre-replay sync!)
        self.registry.verify()
        put = ttnn.copy_host_to_device_tensor
        put(h_pix, self.vae_shared.pix_patch)
        put(h_vid, self.gen_shared.x_vid)
        put(h_act, self.gen_shared.x_act)

        prompt_key = (bucket, instruction)
        need_prefix = (not reuse_prompt_kv) or (self._resident_prompt_kv != prompt_key)
        if need_prefix:
            bb = self.bucket_bufs[bucket]
            for k in ("tokens", "mask_2d", "cos_p", "sin_p", "mask_gen", "cos_g", "sin_g"):
                put(prompt_host[k], bb[k])
        t_up1 = time.perf_counter()

        # 4. Replay sealed 3-stage Metal trace (VAE -> [PREFIX] -> GEN) on cq_id=0!
        tid = self.traces[bucket] if need_prefix else self.gen_traces[bucket]
        ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        t_dev1 = time.perf_counter()
        self._resident_prompt_kv = prompt_key

        # 5. Read back denoised actions -> quantile unnorm (10D) -> LIBERO 7-DoF
        act_out_norm = ttnn.to_torch(self.gen_shared.x_act).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM].clone()
        act_10d = C.unnormalize_actions_quantiles(act_out_norm, self.weights.action_q01, self.weights.action_q99)
        act_7d = C.convert_cosmos3_action_10d_to_libero_7d(act_10d)

        vid_out = None
        if return_video:
            vid_out_pad = ttnn.to_torch(self.gen_shared.x_vid).float().clone()
            vid_out = C.unpatchify_video_latents_padded(vid_out_pad)
        t_end = time.perf_counter()

        return Cosmos3EdgePrediction(
            actions=act_7d.numpy().astype(np.float32),
            actions_10d=act_10d.numpy().astype(np.float32),
            actions_norm=act_out_norm.numpy().astype(np.float32),
            video_latents=vid_out,
            prompt_bucket=bucket,
            num_steps=self.num_steps,
            sampler=self.sampler,
            device_ms=(t_dev1 - t_up1) * 1e3,
            vae_ms=0.0,  # On-device Blackhole Stage 0 (included in device_ms!)
            upload_ms=(t_up1 - t_pre1) * 1e3,
            preprocess_ms=(t_pre1 - t_total0) * 1e3,
            total_ms=(t_end - t_total0) * 1e3,
        )

    def benchmark_replay(
        self,
        bucket: int,
        *,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        full_pipeline: bool = True,
        n_warmup: int = 3,
        n_iters: int = 15,
    ) -> Tuple[float, float, float]:
        """Measure steady-state pure Blackhole Metal trace replay (median, p10, p90) in ms."""
        import ttnn

        if num_steps is not None or sampler is not None:
            self.reconfigure_runtime(num_steps=num_steps, sampler=sampler)
        self.registry.verify()
        tid = self.traces[bucket] if full_pipeline else self.gen_traces[bucket]
        for _ in range(n_warmup):
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
        lats: List[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
            lats.append((time.perf_counter() - t0) * 1e3)
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def info(self) -> Dict[str, Any]:
        return {
            "model": "cosmos3-edge-base-p150",
            "weights_repo": self.weights.repo_id,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "num_layers": C.NUM_LAYERS,
            "hidden_size": C.HIDDEN_SIZE,
            "intermediate_size": C.INTERMEDIATE_SIZE,
            "num_cameras": self.num_cameras,
            "prompt_buckets": list(self.prompt_buckets),
            "gen_row_bucket": C.GEN_ROWS_PAD,
            "chunk_size": self.chunk_size,
            "n_action_steps": int(self.weights.n_action_steps),
            "action_dim_model": self.action_dim,
            "action_dim_env": 7,
            "num_steps": self.num_steps,
            "sampler": self.sampler,
            "sampling_shift": self.sampling_shift,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "kernel_digest": self.kernel_digest,
            "stages": ["C3E_VAE_ENC", "C3E_PREFIX", "C3E_GEN_DENOISE"],
        }

    def release_traces(self) -> None:
        import ttnn

        if self.vae_trace is not None:
            try:
                ttnn.release_trace(self.device, self.vae_trace)
            except Exception:
                pass
            self.vae_trace = None
        for d in (self.traces, self.gen_traces):
            for tid in d.values():
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            d.clear()

    def close(self) -> None:
        import ttnn

        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
