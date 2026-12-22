"""``G05Megakernel``: 3-stage persistent Blackhole megakernel with sealed buffers & 1-trace replay.

Pipeline captured in ONE Metal trace per prompt bucket (``prompt_bucket in {64, 96, 128}``):
  1. ``G05_VISION`` (persistent ``ttnn.generic_op``): 24L Qwen3.5 Vision Tower (batched across cameras,
     2D axial RoPE, 1-pass FlashAttn, GELU-tanh) + 2x2 PatchMerger (4096 -> 4096 -> 2048, exact GELU)
  2. ``G05_PREFIX`` (persistent ``ttnn.generic_op``): Proprio MLP + Multimodal Embed Gather +
     24L Hybrid Qwen3.5 VLM (18 GatedDeltaNet linear-attention layers w/ SFPU ``triangle_solve_tile``
     + 6 Full-Attention layers w/ Q-gate, QK-norm, partial M-RoPE) -> 6 persistent KV caches
  3. ``G05_EXPERT`` (persistent ``ttnn.generic_op``): 24L Flow Action Expert (permanent-L1 residual,
     AdaRMS scale/shift/gate, Q-gate, QK-norm, partial RoPE, 18 self-only + 6 cross+self Attn layers,
     SwiGLU) x runtime ``N`` Euler steps (``1..16``) with ``action_dim_is_pad`` masking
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
from .expert_program import GE_KERNELS, G05ExpertProgram, G05ExpertWeightsOnDevice
from .prefix_program import GP_KERNELS, G05PrefixProgram, G05PrefixWeightsOnDevice
from .vision_program import GV_KERNELS, G05VisionProgram
from .weights import G05FoldedWeights, load_g05_weights

KDIR = Path(__file__).resolve().parent / "kernels"


def g05_kernel_digest() -> str:
    """16-hex SHA256 digest over all G0.5 C++ megakernel sources."""
    srcs = sorted(p for p in KDIR.iterdir() if p.suffix in (".cpp", ".hpp"))
    return kernel_source_digest(srcs)


@dataclass
class G05Prediction:
    actions: np.ndarray  # [32, 7] unnormalized LIBERO float32 (with gripper binarized)
    actions_norm: np.ndarray  # [32, 20] normalized policy-space float32
    prompt_bucket: int
    num_steps: int
    device_ms: float
    upload_ms: float
    preprocess_ms: float
    total_ms: float


class G05Megakernel:
    """Modular persistent Blackhole megakernel host for OpenGalaxea G0.5."""

    def __init__(
        self,
        device,
        weights: G05FoldedWeights,
        *,
        num_cameras: int = 2,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        action_row_bucket: int = C.CHUNK_SIZE,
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
        self.num_cameras = int(num_cameras)
        self.prompt_buckets = tuple(sorted(int(b) for b in prompt_buckets))
        for b in self.prompt_buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"Unsupported prompt_bucket={b} (expected in {C.SUPPORTED_PROMPT_BUCKETS})")
        self.chunk_size = C.CHUNK_SIZE
        self.n_action_steps = int(weights.config_json.get("n_action_steps", C.N_ACTION_STEPS))
        self.action_dim = C.RAW_ACTION_DIM
        self.action_row_bucket = int(action_row_bucket)
        if self.action_row_bucket not in C.SUPPORTED_ACTION_BUCKETS:
            raise ValueError(f"Unsupported action_row_bucket={action_row_bucket}")

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        self.num_steps = int(num_steps)
        self.dt = (-1.0 / float(self.num_steps)) if dt is None else float(dt)

        env_mf = os.environ.get("G05_MM_FID")
        env_af = os.environ.get("G05_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.kernel_digest = g05_kernel_digest()
        self.preprocessor = C.G05Preprocessor(
            snapshot_dir=weights.snapshot_dir,
            state_q01=weights.state_q01,
            state_q99=weights.state_q99,
            action_q01=weights.action_q01,
            action_q99=weights.action_q99,
            config_json=weights.config_json,
        )
        self._dim_valid_mask = C.make_libero_dim_valid_mask()

        # Build CompiledPreset per prompt bucket
        self.presets: Dict[int, C.G05CompiledPreset] = {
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

        # Allocate EVERY persistent buffer across ALL buckets BEFORE any Metal trace capture!
        self.registry = PersistentBufferRegistry()
        self.vision_prog = G05VisionProgram(device, weights, self.presets[self.prompt_buckets[0]], self.registry)
        self.prefix_shared = G05PrefixWeightsOnDevice(
            device, weights, max_pt=max_pt, registry=self.registry, consts=self.vision_prog.consts
        )
        self.expert_shared = G05ExpertWeightsOnDevice(
            device, weights, registry=self.registry, consts=self.vision_prog.consts
        )
        self.expert_shared.upload_step_schedule(self.num_steps, self.dt)

        self.prefix_progs: Dict[int, G05PrefixProgram] = {
            b: G05PrefixProgram(device, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.expert_progs: Dict[int, G05ExpertProgram] = {
            b: G05ExpertProgram(device, self.expert_shared, self.presets[b]) for b in self.prompt_buckets
        }

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.patches_buf = self.registry.register(
            "req/patches",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.num_cameras * C.PATCHES_PER_CAM, C.PATCH_IN_DIM]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.state_buf = self.registry.register(
            "req/state",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.noise_buf = self.registry.register(
            "req/noise",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self.out_buf = self.registry.register(
            "req/out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, dram),
        )
        self.cos_e_buf = self.registry.register(
            "req/cos_e",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.sin_e_buf = self.registry.register(
            "req/sin_e",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )

        # Per-bucket fixed-address prefix buffers
        self.bucket_bufs: Dict[int, Dict[str, Any]] = {}
        for b in self.prompt_buckets:
            p = self.presets[b].prefix_len
            self.bucket_bufs[b] = {
                "tok_src": self.registry.register(
                    f"b{b}/tok_src",
                    ttnn.from_torch(
                        torch.full((1, p), C.TOK_FLAG_PAD, dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "vlm_mask_2d": self.registry.register(
                    f"b{b}/vlm_mask_2d",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([p, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
                ),
                "gdn_valid_mask": self.registry.register(
                    f"b{b}/gdn_valid_mask",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([p, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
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
        self._resident_expert_pos: Optional[int] = None
        self._host_text_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}

        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = "lerobot/g05_libero",
        *,
        device=None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "G05Megakernel":
        weights = load_g05_weights(repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    def _enqueue_bucket(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.vision_prog.run(self.patches_buf)
        self.prefix_progs[bucket].run(
            self.vision_prog.vis_out,
            self.state_buf,
            bb["tok_src"],
            bb["vlm_mask_2d"],
            bb["gdn_valid_mask"],
            bb["cos_p"],
            bb["sin_p"],
        )
        self.expert_progs[bucket].run(
            num_steps=self.num_steps,
            dt=self.dt,
            noise=self.noise_buf,
            out=self.out_buf,
            pmask=bb["exp_pmask"],
            cos_e=self.cos_e_buf,
            sin_e=self.sin_e_buf,
            k_caches=self.prefix_shared.k_caches,
            v_caches=self.prefix_shared.v_caches,
        )

    def warmup(self) -> float:
        """Compile all bucket programs eagerly, seal persistent buffers, then capture 1 trace per bucket."""
        import ttnn

        t0 = time.perf_counter()
        # 1. Seed valid benign masks/tokens into every bucket before eager run so softmax never sees garbage!
        ids0, types0 = self.preprocessor.serialize_instruction("pick up the black bowl")
        put = ttnn.copy_host_to_device_tensor
        put(
            ttnn.from_torch(
                torch.zeros(self.num_cameras * C.PATCHES_PER_CAM, C.PATCH_IN_DIM, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            ),
            self.patches_buf,
        )
        put(
            ttnn.from_torch(torch.zeros(TILE, TILE, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.state_buf,
        )
        put(
            ttnn.from_torch(torch.zeros(TILE, TILE, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.noise_buf,
        )
        for b in self.prompt_buckets:
            th = self._get_cached_text_host(b, "pick up the black bowl", ids0, types0)
            bb = self.bucket_bufs[b]
            for k in ("tok_src", "vlm_mask_2d", "gdn_valid_mask", "cos_p", "sin_p", "exp_pmask"):
                put(th[k], bb[k])
            put(th["cos_e"], self.cos_e_buf)
            put(th["sin_e"], self.sin_e_buf)
            self._resident_text_key[b] = (b, "pick up the black bowl")
            self._resident_expert_pos = th["max_valid_pos"]
        ttnn.synchronize_device(self.device)

        # 2. All eager passes FIRST (compiles binaries for all buckets before sealing!)
        for b in self.prompt_buckets:
            if b not in self.traces:
                self._enqueue_bucket(b)
        ttnn.synchronize_device(self.device)

        # 3. Seal persistent buffer addresses!
        self.registry.seal()

        # 4. Capture ONE Metal trace per prompt bucket (G05_VISION -> G05_PREFIX -> G05_EXPERT)!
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

    def select_prompt_bucket(self, instruction: str, override: Optional[int] = None) -> Tuple[int, List[int], List[int]]:
        ids, types = self.preprocessor.serialize_instruction(instruction)
        seq_len = len(ids)
        if override is not None:
            b = int(override)
            if b not in self.presets:
                raise ValueError(f"prompt_bucket={b} not in configured buckets {self.prompt_buckets}")
            p = self.presets[b].prefix_len
            if seq_len > p:
                raise ValueError(f"Instruction sequence len {seq_len} exceeds bucket {b} prefix_len={p}")
            return b, ids, types
        for b in self.prompt_buckets:
            if seq_len <= self.presets[b].prefix_len:
                return b, ids, types
        max_b = self.prompt_buckets[-1]
        max_p = self.presets[max_b].prefix_len
        return max_b, ids[:max_p], types[:max_p]

    def _get_cached_text_host(
        self, bucket: int, instruction: str, ids: List[int], types: List[int]
    ) -> Dict[str, Any]:
        import ttnn

        key = (bucket, instruction)
        cached = self._host_text_cache.get(key)
        if cached is not None:
            return cached
        pt_t = C.build_prefix_and_expert_prompt_tensors(
            input_ids=ids,
            token_types=types,
            prefix_len=self.presets[bucket].prefix_len,
            num_cameras=self.num_cameras,
        )
        entry = {
            "tok_src": ttnn.from_torch(pt_t["tok_src"].contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "vlm_mask_2d": ttnn.from_torch(pt_t["vlm_mask_2d"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "gdn_valid_mask": ttnn.from_torch(
                pt_t["gdn_valid_mask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            ),
            "cos_p": ttnn.from_torch(pt_t["cos_p"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p": ttnn.from_torch(pt_t["sin_p"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "exp_pmask": ttnn.from_torch(pt_t["exp_pmask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_e": ttnn.from_torch(pt_t["cos_e"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_e": ttnn.from_torch(pt_t["sin_e"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "max_valid_pos": pt_t["max_valid_pos"],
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
    ) -> G05Prediction:
        """Run one closed-loop G0.5 inference via Metal trace replay on Blackhole."""
        import ttnn

        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} images, got {len(images)}")

        t_total0 = time.perf_counter()
        bucket, ids, types = self.select_prompt_bucket(instruction, prompt_bucket)
        text_host = self._get_cached_text_host(bucket, instruction, ids, types)

        # Preprocess images -> [NUM_CAMS*256, 1536] bf16 patches
        patches = torch.cat([C.preprocess_image_to_patches(im) for im in images], dim=0).to(torch.bfloat16).contiguous()
        st_norm = self.preprocessor.normalize_state(state)
        st_tile = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        st_tile[0, : C.POLICY_STATE_DIM] = st_norm.to(torch.bfloat16)

        if noise is None:
            g = torch.Generator().manual_seed(0 if seed is None else int(seed))
            nz_src = torch.randn(self.chunk_size, C.POLICY_ACTION_DIM, generator=g, dtype=torch.float32)
        else:
            nz_src = noise.reshape(-1, noise.shape[-1]).to(torch.float32)
        nz_tile = torch.zeros(TILE, TILE, dtype=torch.float32)
        nz_tile[: min(TILE, nz_src.shape[0]), : min(C.POLICY_ACTION_DIM, nz_src.shape[1])] = nz_src[
            :TILE, : C.POLICY_ACTION_DIM
        ]
        nz_tile *= self._dim_valid_mask

        h_patches = ttnn.from_torch(patches, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        h_state = ttnn.from_torch(st_tile, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        h_noise = ttnn.from_torch(nz_tile, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        t_pre1 = time.perf_counter()

        # Verify sealed persistent addresses before upload & replay
        self.registry.verify()
        put = ttnn.copy_host_to_device_tensor
        put(h_patches, self.patches_buf)
        put(h_state, self.state_buf)
        put(h_noise, self.noise_buf)

        text_key = (bucket, instruction)
        if self._resident_text_key.get(bucket) != text_key:
            bb = self.bucket_bufs[bucket]
            for k in ("tok_src", "vlm_mask_2d", "gdn_valid_mask", "cos_p", "sin_p", "exp_pmask"):
                put(text_host[k], bb[k])
            self._resident_text_key[bucket] = text_key
        if self._resident_expert_pos != text_host["max_valid_pos"]:
            put(text_host["cos_e"], self.cos_e_buf)
            put(text_host["sin_e"], self.sin_e_buf)
            self._resident_expert_pos = text_host["max_valid_pos"]
        ttnn.synchronize_device(self.device)
        t_up1 = time.perf_counter()

        # Replay ONE Metal trace containing G05_VISION -> G05_PREFIX -> G05_EXPERT!
        ttnn.execute_trace(self.device, self.traces[bucket], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        t_dev1 = time.perf_counter()

        out_norm = ttnn.to_torch(self.out_buf).to(torch.float32)[: self.chunk_size, : C.POLICY_ACTION_DIM].clone()
        actions = self.preprocessor.unnormalize_actions(out_norm)
        t_end = time.perf_counter()

        return G05Prediction(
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
            "model": "g05-base-p150",
            "weights_repo": self.weights.repo_id,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "num_cameras": self.num_cameras,
            "prompt_buckets": list(self.prompt_buckets),
            "action_row_bucket": self.action_row_bucket,
            "chunk_size": self.chunk_size,
            "n_action_steps": self.n_action_steps,
            "action_dim": self.action_dim,
            "num_steps": self.num_steps,
            "dt": self.dt,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "kernel_digest": self.kernel_digest,
            "stages": ["G05_VISION", "G05_PREFIX", "G05_EXPERT"],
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
