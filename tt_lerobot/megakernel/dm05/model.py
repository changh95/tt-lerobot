"""``DM05Megakernel``: 3-stage persistent Blackhole megakernel with sealed buffers & 1-trace replay.

Pipeline captured in ONE Metal trace per prompt bucket:
  1. ``DM05_VISION``  (persistent ``ttnn.generic_op``): 27L SigLIP-1152 @ 448x448 + PostLN + 2x2 AvgPool + mm_soft_emb_norm + mm_proj + Untilize
  2. ``DM05_PREFIX``  (persistent ``ttnn.generic_op``): Interleaved Text/Image Embedding + 34L Gemma3-4B Prefill (QK-Norm, 4x RMSNorm, Full/Sliding RoPE) -> 34 K/V caches
  3. ``DM05_EXPERT``  (persistent ``ttnn.generic_op``): action_in_proj + 34L Gemma3-1B AdaRMSNorm Action Expert (QK-Norm, Precomputed Modulators, Streaming KV FlashAttn) x runtime N Euler Steps (1..16)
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
from .expert_program import DE_KERNELS, DM05ExpertProgram, DM05ExpertWeightsOnDevice
from .prefix_program import DP_KERNELS, DM05PrefixProgram, DM05PrefixWeightsOnDevice
from .vision_program import DV_KERNELS, DM05VisionProgram
from .weights import DM05FoldedWeights, load_dm05_weights

KDIR = Path(__file__).resolve().parent / "kernels"


def dm05_kernel_digest() -> str:
    """16-hex SHA256 digest over all DM0.5 C++ megakernel sources."""
    srcs = sorted(p for p in KDIR.iterdir() if p.suffix in (".cpp", ".hpp"))
    return kernel_source_digest(srcs)


@dataclass
class DM05Prediction:
    actions: np.ndarray  # [chunk_size, action_dim] unnormalized float32
    actions_norm: np.ndarray  # [chunk_size, action_dim] normalized float32
    prompt_bucket: int
    num_steps: int
    device_ms: float
    upload_ms: float
    preprocess_ms: float
    total_ms: float


class DM05Megakernel:
    """Modular persistent Blackhole megakernel host for DM0.5."""

    def __init__(
        self,
        device,
        weights: DM05FoldedWeights,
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

        env_mf = os.environ.get("DM05_MM_FID")
        env_af = os.environ.get("DM05_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.kernel_digest = dm05_kernel_digest()
        self.preprocessor = C.DM05Preprocessor(
            processor_dir=Path(weights.snapshot_dir) / "dm05_processor",
            image_keys=weights.image_keys,
            add_state=weights.add_state,
            state_q01=weights.state_q01,
            state_q99=weights.state_q99,
            action_q01=weights.action_q01,
            action_q99=weights.action_q99,
        )

        # Build CompiledPreset per prompt bucket
        self.presets: Dict[int, C.DM05CompiledPreset] = {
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
        self.vision_prog = DM05VisionProgram(device, weights, self.presets[self.prompt_buckets[0]], self.registry)
        self.prefix_shared = DM05PrefixWeightsOnDevice(
            device, weights, max_pt=max_pt, registry=self.registry, consts=self.vision_prog.consts_base
        )
        self.expert_shared = DM05ExpertWeightsOnDevice(
            device, weights, max_pt=max_pt, max_rt=max_rt, registry=self.registry, consts=self.vision_prog.consts_base
        )
        self.expert_shared.upload_step_schedule(self.num_steps, self.dt)

        self.prefix_progs: Dict[int, DM05PrefixProgram] = {
            b: DM05PrefixProgram(device, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.expert_progs: Dict[int, DM05ExpertProgram] = {
            b: DM05ExpertProgram(device, self.expert_shared, self.presets[b]) for b in self.prompt_buckets
        }

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.im2col_buf = self.registry.register(
            "req/im2col",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.num_cameras * C.PATCHES_PER_CAM, C.S_KP * TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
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
        self.cos_e_sl_buf = self.registry.register(
            "req/cos_e_sl",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, C.E_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.sin_e_sl_buf = self.registry.register(
            "req/sin_e_sl",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, C.E_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.cos_e_fu_buf = self.registry.register(
            "req/cos_e_fu",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, C.E_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.sin_e_fu_buf = self.registry.register(
            "req/sin_e_fu",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.action_row_bucket, C.E_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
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
                        torch.full((1, p), C.PAD_TOKEN_ID, dtype=torch.int32),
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
                "cos_p_sl": self.registry.register(
                    f"b{b}/cos_p_sl",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.V_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "sin_p_sl": self.registry.register(
                    f"b{b}/sin_p_sl",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.V_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "cos_p_fu": self.registry.register(
                    f"b{b}/cos_p_fu",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.V_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "sin_p_fu": self.registry.register(
                    f"b{b}/sin_p_fu",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.V_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                    ),
                ),
                "exp_pmask": self.registry.register(
                    f"b{b}/exp_pmask",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
                ),
            }

        self.traces: Dict[int, Any] = {}
        self._resident_text_key: Dict[int, Any] = {}
        self._resident_expert_key: Any = None
        self._host_text_cache: Dict[Tuple[int, str, Optional[Tuple[int, ...]]], Dict[str, Any]] = {}

        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = "lerobot/dm05_libero",
        *,
        device=None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "DM05Megakernel":
        weights = load_dm05_weights(repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    def _enqueue_bucket(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.vision_prog.run(self.im2col_buf)
        self.prefix_progs[bucket].run(
            self.vision_prog.img_rm,
            bb["tokens"],
            bb["mask_2d"],
            bb["cos_p_sl"],
            bb["sin_p_sl"],
            bb["cos_p_fu"],
            bb["sin_p_fu"],
        )
        self.expert_progs[bucket].run(
            num_steps=self.num_steps,
            dt=self.dt,
            noise=self.noise_buf,
            out=self.out_buf,
            k_all=self.prefix_shared.k_all,
            v_all=self.prefix_shared.v_all,
            pmask=bb["exp_pmask"],
            smask=self.smask_buf,
            cos_sl=self.cos_e_sl_buf,
            sin_sl=self.sin_e_sl_buf,
            cos_fu=self.cos_e_fu_buf,
            sin_fu=self.sin_e_fu_buf,
        )

    def warmup(self) -> float:
        """Compile all bucket programs eagerly, seal the persistent registry, then capture 1 trace per bucket."""
        import ttnn

        t0 = time.perf_counter()
        # Populate valid default inputs for bucket warmup (prevents NaNs during dummy warmup pass!)
        for b in self.prompt_buckets:
            ids, tt = self.preprocessor.tokenize("Execute the robot action.")
            th = self._get_cached_text_host(b, "Execute the robot action.", None, ids, tt)
            bb = self.bucket_bufs[b]
            for k in ("tokens", "mask_2d", "cos_p_sl", "sin_p_sl", "cos_p_fu", "sin_p_fu", "exp_pmask"):
                ttnn.copy_host_to_device_tensor(th[k], bb[k])
            self._resident_text_key[b] = (b, "Execute the robot action.", None)
            if self._resident_expert_key is None:
                ttnn.copy_host_to_device_tensor(th["smask"], self.smask_buf)
                ttnn.copy_host_to_device_tensor(th["cos_e_sl"], self.cos_e_sl_buf)
                ttnn.copy_host_to_device_tensor(th["sin_e_sl"], self.sin_e_sl_buf)
                ttnn.copy_host_to_device_tensor(th["cos_e_fu"], self.cos_e_fu_buf)
                ttnn.copy_host_to_device_tensor(th["sin_e_fu"], self.sin_e_fu_buf)
                self._resident_expert_key = (self.action_row_bucket, th["n_valid_prefix"])
        ttnn.synchronize_device(self.device)

        # 1. All eager passes FIRST (before sealing/trace capture!)
        for b in self.prompt_buckets:
            if b not in self.traces:
                self._enqueue_bucket(b)
        ttnn.synchronize_device(self.device)

        # 2. Seal persistent buffer addresses!
        self.registry.seal()

        # 3. Capture ONE Metal trace per prompt bucket (all 3 persistent generic_op programs!)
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

    def select_prompt_bucket(
        self,
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
        override: Optional[int] = None,
    ) -> Tuple[int, List[int], List[int], Optional[Tuple[int, ...]]]:
        ids, tt = self.preprocessor.tokenize(instruction, state=state)
        st_key = self.preprocessor.normalize_state_bins(state) if (self.preprocessor.add_state and state is not None) else None
        seq_len = len(ids)
        if override is not None:
            b = int(override)
            if b not in self.presets:
                raise ValueError(f"prompt_bucket={b} not in configured buckets {self.prompt_buckets}")
            if seq_len > self.presets[b].prefix_len:
                raise ValueError(f"Tokenized sequence length {seq_len} exceeds bucket {b} prefix_len {self.presets[b].prefix_len}")
            return b, ids, tt, st_key
        for b in self.prompt_buckets:
            if seq_len <= self.presets[b].prefix_len:
                return b, ids, tt, st_key
        raise ValueError(
            f"Tokenized sequence length {seq_len} exceeds largest prompt bucket {self.prompt_buckets[-1]} "
            f"(prefix_len={self.presets[self.prompt_buckets[-1]].prefix_len})"
        )

    def _get_cached_text_host(
        self,
        bucket: int,
        instruction: str,
        st_key: Optional[Tuple[int, ...]],
        ids: List[int],
        tt: List[int],
    ) -> Dict[str, Any]:
        import ttnn

        key = (bucket, instruction, st_key)
        cached = self._host_text_cache.get(key)
        if cached is not None:
            return cached
        inp = C.build_prefix_and_expert_inputs(
            input_ids=ids,
            token_type_ids=tt,
            preset=self.presets[bucket],
            chunk_size=self.chunk_size,
            noise=torch.zeros(self.chunk_size, C.ACTION_DIM, dtype=torch.float32),
        )
        entry = {
            "tokens": ttnn.from_torch(inp["tokens"].contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "mask_2d": ttnn.from_torch(inp["prefix_mask_2d"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p_sl": ttnn.from_torch(inp["cos_p_sl"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p_sl": ttnn.from_torch(inp["sin_p_sl"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p_fu": ttnn.from_torch(inp["cos_p_fu"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p_fu": ttnn.from_torch(inp["sin_p_fu"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "exp_pmask": ttnn.from_torch(inp["exp_pmask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "smask": ttnn.from_torch(inp["exp_smask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_e_sl": ttnn.from_torch(inp["cos_e_sl"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_e_sl": ttnn.from_torch(inp["sin_e_sl"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_e_fu": ttnn.from_torch(inp["cos_e_fu"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_e_fu": ttnn.from_torch(inp["sin_e_fu"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "n_valid_prefix": inp["n_valid_prefix"],
        }
        self._host_text_cache[key] = entry
        return entry

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        prompt_bucket: Optional[int] = None,
    ) -> DM05Prediction:
        """Run one closed-loop DM0.5 inference via Metal trace replay on Blackhole."""
        import ttnn

        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} images, got {len(images)}")

        t_total0 = time.perf_counter()
        bucket, ids, tt, st_key = self.select_prompt_bucket(instruction, state=state, override=prompt_bucket)
        text_host = self._get_cached_text_host(bucket, instruction, st_key, ids, tt)

        # Preprocess images -> im2col [num_cameras * 1024, 608] bf16
        im2col = torch.cat([C.preprocess_image_to_im2col(im) for im in images], dim=0).to(torch.bfloat16).contiguous()

        if noise is None:
            g = torch.Generator().manual_seed(0 if seed is None else int(seed))
            nz_src = torch.randn(self.chunk_size, C.ACTION_DIM, generator=g, dtype=torch.bfloat16).float()
        else:
            nz_src = noise.reshape(-1, noise.shape[-1]).to(torch.float32)
        nz_pad = torch.zeros(self.action_row_bucket, C.ACTION_DIM, dtype=torch.float32)
        nz_pad[: min(self.action_row_bucket, nz_src.shape[0]), : min(C.ACTION_DIM, nz_src.shape[1])] = nz_src[
            : self.action_row_bucket, : C.ACTION_DIM
        ]

        h_im2col = ttnn.from_torch(im2col, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        h_noise = ttnn.from_torch(nz_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        t_pre1 = time.perf_counter()

        # Verify sealed persistent addresses before upload & replay
        self.registry.verify()
        put = ttnn.copy_host_to_device_tensor
        put(h_im2col, self.im2col_buf)
        put(h_noise, self.noise_buf)

        text_key = (bucket, instruction, st_key)
        if self._resident_text_key.get(bucket) != text_key:
            bb = self.bucket_bufs[bucket]
            for k in ("tokens", "mask_2d", "cos_p_sl", "sin_p_sl", "cos_p_fu", "sin_p_fu", "exp_pmask"):
                put(text_host[k], bb[k])
            self._resident_text_key[bucket] = text_key
        exp_key = (self.action_row_bucket, text_host["n_valid_prefix"])
        if self._resident_expert_key != exp_key:
            put(text_host["smask"], self.smask_buf)
            put(text_host["cos_e_sl"], self.cos_e_sl_buf)
            put(text_host["sin_e_sl"], self.sin_e_sl_buf)
            put(text_host["cos_e_fu"], self.cos_e_fu_buf)
            put(text_host["sin_e_fu"], self.sin_e_fu_buf)
            self._resident_expert_key = exp_key
        ttnn.synchronize_device(self.device)
        t_up1 = time.perf_counter()

        # Replay ONE Metal trace containing DM05_VISION -> DM05_PREFIX -> DM05_EXPERT!
        ttnn.execute_trace(self.device, self.traces[bucket], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        t_dev1 = time.perf_counter()

        out_norm = ttnn.to_torch(self.out_buf).to(torch.float32)[: self.chunk_size, : self.action_dim].clone()
        actions = self.preprocessor.unnormalize_actions(out_norm, action_dim=self.action_dim)
        t_end = time.perf_counter()

        return DM05Prediction(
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
            "model": "dm05-base-p150",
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
            "stages": ["DM05_VISION", "DM05_PREFIX", "DM05_EXPERT"],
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
