"""``SmolVLAMegakernel``: 3-stage persistent Blackhole megakernel with sealed buffers & 1-trace replay.

Pipeline captured in ONE Metal trace per prompt bucket:
  1. ``SMOL_VISION``  (persistent ``ttnn.generic_op``): 12L SigLIP-768 + 4x4 Pixel-Shuffle + Linear Connector
  2. ``SMOL_PREFIX``  (persistent ``ttnn.generic_op``): Language Embed + State Proj + 16L SmolVLM2 Llama + Odd Cross-KV Proj
  3. ``SMOL_EXPERT``  (persistent ``ttnn.generic_op``): Fused Action-Time MLP + 16L Alt Self/Cross-Attn Expert x N Euler Steps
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
    kernel_source_digest,
    open_megakernel_device,
    resolve_dispatch_profile,
)
from . import config as C
from .expert_program import SE_KERNELS, SmolExpertProgram, SmolExpertWeightsOnDevice
from .prefix_program import SP_KERNELS, SmolPrefixProgram, SmolPrefixWeightsOnDevice
from .vision_program import SV_KERNELS, SmolVisionProgram
from .weights import SmolVLAFoldedWeights, load_smolvla_weights

KDIR = Path(__file__).resolve().parent / "kernels"


def smolvla_kernel_digest() -> str:
    """16-hex SHA256 digest over all SmolVLA C++ megakernel sources."""
    srcs = sorted(p for p in KDIR.iterdir() if p.suffix in (".cpp", ".hpp"))
    return kernel_source_digest(srcs)


@dataclass
class SmolVLAPrediction:
    actions: np.ndarray  # [chunk_size, action_dim] unnormalized float32
    actions_norm: np.ndarray  # [chunk_size, action_dim] normalized float32
    prompt_bucket: int
    num_steps: int
    device_ms: float
    upload_ms: float
    preprocess_ms: float
    total_ms: float


class SmolVLAMegakernel:
    """Modular persistent Blackhole megakernel host for SmolVLA."""

    def __init__(
        self,
        device,
        weights: SmolVLAFoldedWeights,
        *,
        num_cameras: Optional[int] = None,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        action_row_bucket: Optional[int] = None,
        num_steps: int = 10,
        dt: Optional[float] = None,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        warmup: bool = True,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10
        self.num_cameras = int(weights.num_cameras if num_cameras is None else num_cameras)
        self.prompt_buckets = tuple(sorted(int(b) for b in prompt_buckets))
        for b in self.prompt_buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"Unsupported prompt_bucket={b} (expected in {C.SUPPORTED_PROMPT_BUCKETS})")
        self.chunk_size = int(weights.chunk_size)
        self.action_dim = int(weights.action_dim_raw)
        if action_row_bucket is None:
            action_row_bucket = 32 if self.chunk_size <= 32 else 64
        self.action_row_bucket = int(action_row_bucket)
        if self.action_row_bucket not in C.SUPPORTED_ACTION_BUCKETS:
            raise ValueError(f"Unsupported action_row_bucket={action_row_bucket}")

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        self.num_steps = int(num_steps)
        self.dt = (-1.0 / float(self.num_steps)) if dt is None else float(dt)

        env_mf = os.environ.get("SMOLVLA_MM_FID")
        env_af = os.environ.get("SMOLVLA_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.kernel_digest = smolvla_kernel_digest()
        self.preprocessor = C.SmolVLAPreprocessor(
            state_mean=weights.state_mean,
            state_std=weights.state_std,
            action_mean=weights.action_mean,
            action_std=weights.action_std,
        )

        # Build CompiledPreset per prompt bucket
        self.presets: Dict[int, C.SmolVLACompiledPreset] = {
            b: C.make_preset(
                num_cameras=self.num_cameras,
                prompt_bucket=b,
                action_row_bucket=self.action_row_bucket,
                grid_x=self.grid_x,
                grid_y=self.grid_y,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            for b in self.prompt_buckets
        }
        max_pt = max(p.pt for p in self.presets.values())
        max_rt = self.action_row_bucket // TILE

        # Allocate EVERY persistent buffer across ALL buckets BEFORE any Metal trace capture!
        self.registry = PersistentBufferRegistry()
        self.vision_prog = SmolVisionProgram(device, weights, self.presets[self.prompt_buckets[0]], self.registry)
        self.prefix_shared = SmolPrefixWeightsOnDevice(
            device, weights, max_pt=max_pt, registry=self.registry, consts=self.vision_prog.consts
        )
        self.expert_shared = SmolExpertWeightsOnDevice(
            device, weights, max_rt=max_rt, registry=self.registry, consts=self.vision_prog.consts
        )
        self.expert_shared.upload_step_schedule(self.num_steps, self.dt)

        self.prefix_progs: Dict[int, SmolPrefixProgram] = {
            b: SmolPrefixProgram(device, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.expert_progs: Dict[int, SmolExpertProgram] = {
            b: SmolExpertProgram(device, self.expert_shared, self.presets[b]) for b in self.prompt_buckets
        }

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.im2col_buf = self.registry.register(
            "req/im2col",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.num_cameras * C.PATCHES_PER_CAM, 768]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.state_buf = self.registry.register(
            "req/state_2t",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, 2 * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.noise_buf = self.registry.register(
            "req/noise",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, C.ACTION_DIM]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.out_buf = self.registry.register(
            "req/out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, C.ACTION_DIM]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.smask_buf = self.registry.register(
            "req/smask",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, self.action_row_bucket]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.cos_ev_buf = self.registry.register(
            "req/cos_ev",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.sin_ev_buf = self.registry.register(
            "req/sin_ev",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.cos_od_buf = self.registry.register(
            "req/cos_od",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.sin_od_buf = self.registry.register(
            "req/sin_od",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )

        # Per-bucket fixed-address prefix buffers
        self.bucket_bufs: Dict[int, Dict[str, Any]] = {}
        for b in self.prompt_buckets:
            p = self.presets[b].prefix_len
            self.bucket_bufs[b] = {
                "tokens": self.registry.register(
                    f"b{b}/tokens",
                    ttnn.from_torch(
                        torch.full((1, b), self.preprocessor.pad_token_id, dtype=torch.int32),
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
                    ttnn.allocate_tensor_on_device(ttnn.Shape([p, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
                ),
                "sin_p": self.registry.register(
                    f"b{b}/sin_p",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([p, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
                ),
                "exp_pmask": self.registry.register(
                    f"b{b}/exp_pmask",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
                ),
            }

        self.traces: Dict[int, Any] = {}
        self._resident_text_key: Dict[int, Any] = {}
        self._resident_expert_key: Any = None
        self._host_text_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}

        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = "lerobot/smolvla_libero",
        *,
        device=None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "SmolVLAMegakernel":
        weights = load_smolvla_weights(repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    def _enqueue_bucket(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.vision_prog.run(self.im2col_buf, self.prefix_shared.x_v)
        self.prefix_progs[bucket].run(bb["tokens"], self.state_buf, bb["mask_2d"], bb["cos_p"], bb["sin_p"])
        self.expert_progs[bucket].run(
            num_steps=self.num_steps,
            dt=self.dt,
            noise=self.noise_buf,
            out=self.out_buf,
            pmask=bb["exp_pmask"],
            smask=self.smask_buf,
            cos_ev=self.cos_ev_buf,
            sin_ev=self.sin_ev_buf,
            cos_od=self.cos_od_buf,
            sin_od=self.sin_od_buf,
            k_caches=self.prefix_shared.k_caches,
            v_caches=self.prefix_shared.v_caches,
        )

    def warmup(self) -> float:
        """Compile all bucket programs eagerly, seal the persistent registry, then capture 1 trace per bucket."""
        import ttnn

        t0 = time.perf_counter()
        # 1. All eager passes FIRST (before sealing/trace capture so no program-cache alloc collides with trace!)
        for b in self.prompt_buckets:
            if b not in self.traces:
                self._enqueue_bucket(b)
        ttnn.synchronize_device(self.device)

        # 2. Seal persistent buffer addresses!
        self.registry.seal()

        # 3. Capture ONE Metal trace per prompt bucket (containing all 3 persistent generic_op programs!)
        for b in self.prompt_buckets:
            if b in self.traces:
                continue
            self.device.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                self._enqueue_bucket(b)
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self.device.set_program_cache_misses_allowed(True)
            self.traces[b] = tid
        ttnn.synchronize_device(self.device)
        return time.perf_counter() - t0

    def reconfigure_runtime_steps(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Change runtime ``num_steps`` (1..16) & ``dt`` without recompiling ANY C++ binary!"""
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        new_steps = int(num_steps)
        new_dt = (-1.0 / float(new_steps)) if dt is None else float(dt)
        if new_steps == self.num_steps and abs(new_dt - self.dt) < 1e-9:
            return
        self.release_traces()
        self.num_steps = new_steps
        self.dt = new_dt
        self.expert_shared.upload_step_schedule(self.num_steps, self.dt)
        # Re-capture traces with new runtime common_args (zero C++ recompilation!)
        for b in self.prompt_buckets:
            self._enqueue_bucket(b)
        ttnn.synchronize_device(self.device)
        self.registry.verify()
        for b in self.prompt_buckets:
            self.device.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                self._enqueue_bucket(b)
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self.device.set_program_cache_misses_allowed(True)
            self.traces[b] = tid
        ttnn.synchronize_device(self.device)

    def select_prompt_bucket(self, instruction: str, override: Optional[int] = None) -> Tuple[int, List[int], int]:
        if override is not None:
            b = int(override)
            if b not in self.presets:
                raise ValueError(f"prompt_bucket={b} not in configured buckets {self.prompt_buckets}")
            ids, nv = self.preprocessor.tokenize(instruction, b - 1)
            return b, ids, nv
        # Tokenize up to largest bucket - 1, then pick smallest fitting bucket
        max_b = self.prompt_buckets[-1]
        ids_full, nv = self.preprocessor.tokenize(instruction, max_b - 1)
        for b in self.prompt_buckets:
            if nv <= b - 1:
                return b, ids_full[: b - 1], nv
        return max_b, ids_full, min(nv, max_b - 1)

    def _get_cached_text_host(self, bucket: int, instruction: str, ids: List[int], n_valid: int) -> Dict[str, Any]:
        import ttnn

        key = (bucket, instruction)
        cached = self._host_text_cache.get(key)
        if cached is not None:
            return cached
        dummy_st = torch.zeros(C.STATE_DIM, dtype=torch.float32)
        pi = C.build_prefix_inputs(
            num_cameras=self.num_cameras,
            prompt_bucket=bucket,
            lang_tokens=ids,
            lang_valid_len=n_valid,
            state_norm=dummy_st,
            pad_token_id=self.preprocessor.pad_token_id,
        )
        ei = C.build_expert_inputs(
            action_row_bucket=self.action_row_bucket,
            chunk_size=self.chunk_size,
            n_valid_prefix=pi["n_valid_prefix"],
            noise=torch.zeros(self.chunk_size, C.ACTION_DIM, dtype=torch.float32),
        )
        entry = {
            "tokens": ttnn.from_torch(pi["tokens"].to(torch.int32).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "mask_2d": ttnn.from_torch(pi["prefix_mask_2d"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p": ttnn.from_torch(pi["cos_prefix"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p": ttnn.from_torch(pi["sin_prefix"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "exp_pmask": ttnn.from_torch(pi["exp_prefix_mask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "smask": ttnn.from_torch(ei["suffix_mask_2d"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_ev": ttnn.from_torch(ei["cos_even"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_ev": ttnn.from_torch(ei["sin_even"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_od": ttnn.from_torch(ei["cos_odd"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_od": ttnn.from_torch(ei["sin_odd"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "n_valid_prefix": pi["n_valid_prefix"],
        }
        self._host_text_cache[key] = entry
        return entry

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: np.ndarray | torch.Tensor,
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        prompt_bucket: Optional[int] = None,
    ) -> SmolVLAPrediction:
        """Run one closed-loop SmolVLA inference via Metal trace replay on Blackhole."""
        import ttnn

        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} images, got {len(images)}")

        t_total0 = time.perf_counter()
        bucket, ids, nv = self.select_prompt_bucket(instruction, prompt_bucket)
        text_host = self._get_cached_text_host(bucket, instruction, ids, nv)

        # Preprocess images -> im2col [num_cameras * 1024, 768] bf16
        im2col = torch.cat([C.preprocess_image_to_im2col(im) for im in images], dim=0).to(torch.bfloat16).contiguous()
        st_norm = self.preprocessor.normalize_state(state)
        st_2t = torch.zeros(TILE, 2 * TILE, dtype=torch.bfloat16)
        st_flat = st_norm.reshape(-1)
        st_2t[TILE - 1, : min(C.STATE_DIM, st_flat.numel())] = st_flat[: C.STATE_DIM].to(torch.bfloat16)
        st_2t[TILE - 1, TILE] = 1.0

        if noise is None:
            g = torch.Generator().manual_seed(0 if seed is None else int(seed))
            nz_src = torch.randn(self.chunk_size, C.ACTION_DIM, generator=g, dtype=torch.float32)
        else:
            nz_src = noise.reshape(-1, noise.shape[-1]).to(torch.float32)
        nz_pad = torch.zeros(self.action_row_bucket, C.ACTION_DIM, dtype=torch.float32)
        nz_pad[: min(self.action_row_bucket, nz_src.shape[0]), : min(C.ACTION_DIM, nz_src.shape[1])] = nz_src[
            : self.action_row_bucket, : C.ACTION_DIM
        ]

        h_im2col = ttnn.from_torch(im2col, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        h_state = ttnn.from_torch(st_2t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        h_noise = ttnn.from_torch(nz_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        t_pre1 = time.perf_counter()

        # Verify sealed persistent addresses before upload & replay
        self.registry.verify()
        put = ttnn.copy_host_to_device_tensor
        put(h_im2col, self.im2col_buf)
        put(h_state, self.state_buf)
        put(h_noise, self.noise_buf)

        text_key = (bucket, instruction)
        if self._resident_text_key.get(bucket) != text_key:
            bb = self.bucket_bufs[bucket]
            for k in ("tokens", "mask_2d", "cos_p", "sin_p", "exp_pmask"):
                put(text_host[k], bb[k])
            self._resident_text_key[bucket] = text_key
        exp_key = (self.action_row_bucket, text_host["n_valid_prefix"])
        if self._resident_expert_key != exp_key:
            put(text_host["smask"], self.smask_buf)
            put(text_host["cos_ev"], self.cos_ev_buf)
            put(text_host["sin_ev"], self.sin_ev_buf)
            put(text_host["cos_od"], self.cos_od_buf)
            put(text_host["sin_od"], self.sin_od_buf)
            self._resident_expert_key = exp_key
        ttnn.synchronize_device(self.device)
        t_up1 = time.perf_counter()

        # Replay ONE Metal trace containing SMOL_VISION -> SMOL_PREFIX -> SMOL_EXPERT!
        ttnn.execute_trace(self.device, self.traces[bucket], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        t_dev1 = time.perf_counter()

        out_norm = ttnn.to_torch(self.out_buf).to(torch.float32)[: self.chunk_size, : self.action_dim].clone()
        actions = self.preprocessor.unnormalize_actions(out_norm, action_dim=self.action_dim)
        t_end = time.perf_counter()

        return SmolVLAPrediction(
            actions=actions,
            actions_norm=out_norm.numpy(),
            prompt_bucket=bucket,
            num_steps=self.num_steps,
            device_ms=(t_dev1 - t_up1) * 1e3,
            upload_ms=(t_up1 - t_pre1) * 1e3,
            preprocess_ms=(t_pre1 - t_total0) * 1e3,
            total_ms=(t_end - t_total0) * 1e3,
        )

    def benchmark_replay(self, bucket: int, *, n_warmup: int = 5, n_iters: int = 25) -> Tuple[float, float, float]:
        """Measure steady-state pure Blackhole Metal trace replay (median, p10, p90) in ms."""
        import ttnn

        self.registry.verify()
        tid = self.traces[bucket]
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
            "model": "smolvla-base-p150",
            "weights_repo": self.weights.repo_id,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "num_cameras": self.num_cameras,
            "prompt_buckets": list(self.prompt_buckets),
            "action_row_bucket": self.action_row_bucket,
            "chunk_size": self.chunk_size,
            "action_dim": self.action_dim,
            "num_steps": self.num_steps,
            "dt": self.dt,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "kernel_digest": self.kernel_digest,
            "stages": ["SMOL_VISION", "SMOL_PREFIX", "SMOL_EXPERT"],
        }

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
        if getattr(self, "_owns_device", False) and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
