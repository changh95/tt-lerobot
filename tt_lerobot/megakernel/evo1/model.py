"""Self-contained modular persistent Blackhole megakernel for EVO-1 (``zuoxingdong/evo1_libero``).

Runs the entire VLA inference pipeline as 3 modular persistent ``ttnn.generic_op`` programs captured
into ONE Metal trace per compiled prompt bucket (``64 / 128 / 224`` non-image tokens):
  - Stage 1 (``EVO_VISION``): 24-layer InternViT-300M (1025 tokens = 1024 patches + CLS, LayerScale
    folded) + 2x2 pixel-shuffle + InternVLMultiModalProjector (4096 -> 896 -> GELU -> 896).
  - Stage 2 (``EVO_PREFIX``): Hybrid Vision+Text embedding + 14-layer Qwen2.5-0.5B causal prefill
    (hidden=896, GQA 7:1, QKV bias, dynamic RoPE theta=1e6, SwiGLU) + final ``language_model.norm``
    with bit-exact absent-view placeholder compaction.
  - Stage 3 (``EVO_EXPERT``): State MLP (24 -> 1024 -> 896) + one-time 8-layer Cross-Attn K/V
    precompute + runtime ``N`` Euler steps (``1..32``, ``FlowConvention.NOISE_AT_ZERO``, ``dt=+1/N``)
    of ActionEncoder + 8-layer DiT cross-attention blocks + norm_out + seq_pool_proj + mlp_head.
    Runtime ``num_steps`` and ``dt`` are read from a fixed-address 64-byte DRAM control buffer inside
    the captured Metal trace (zero recompilation, zero trace recapture!).
"""

from __future__ import annotations

import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    CompiledPreset,
    PersistentBufferRegistry,
    RuntimeRequest,
    TILE,
    kernel_source_digest,
    open_megakernel_device,
    resolve_dispatch_profile,
)
from . import config as C
from .expert_program import EE_KERNELS, EvoExpertProgram, EvoExpertWeightsOnDevice
from .prefix_program import EP_KERNELS, EvoPrefixProgram, EvoPrefixWeightsOnDevice
from .vision_program import EV_KERNELS, EvoVisionProgram
from .weights import Evo1FoldedWeights, load_evo1_weights

_KDIR = Path(__file__).resolve().parent / "kernels"


def evo1_kernel_digest() -> str:
    """16-hex SHA256 digest over all EVO-1 C++ kernel sources and headers."""
    paths = [
        _KDIR / "evo_common.hpp",
        _KDIR / "ev_defs.hpp",
        _KDIR / "ep_defs.hpp",
        _KDIR / "ee_defs.hpp",
        *EV_KERNELS.values(),
        *EP_KERNELS.values(),
        *EE_KERNELS.values(),
    ]
    return kernel_source_digest(paths)


class _BucketSlot:
    """Fixed-address per-prompt-bucket persistent device buffers & programs."""

    def __init__(
        self,
        device,
        preset: C.Evo1CompiledPreset,
        prefix_shared: EvoPrefixWeightsOnDevice,
        expert_shared: EvoExpertWeightsOnDevice,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.preset = preset
        self.prefix_prog = EvoPrefixProgram(device, prefix_shared, preset)
        self.expert_prog = EvoExpertProgram(device, expert_shared, preset)
        dram = ttnn.DRAM_MEMORY_CONFIG
        tag = preset.name
        p = preset.prefix_len
        pkt_cols = preset.pkt * TILE

        self.src_idx = registry.register(
            f"slot/{tag}/src_idx",
            ttnn.from_torch(
                torch.zeros(preset.pt, TILE, dtype=torch.uint32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.causal_mask = registry.register(
            f"slot/{tag}/causal_mask",
            ttnn.allocate_tensor_on_device(ttnn.Shape([p, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.cos_p = registry.register(
            f"slot/{tag}/cos_p",
            ttnn.allocate_tensor_on_device(ttnn.Shape([p, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.sin_p = registry.register(
            f"slot/{tag}/sin_p",
            ttnn.allocate_tensor_on_device(ttnn.Shape([p, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.ctx_mask = registry.register(
            f"slot/{tag}/ctx_mask",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, pkt_cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self._last_prompt_key: Optional[str] = None


_LIVE: "weakref.WeakSet[Evo1Megakernel]" = weakref.WeakSet()


class Evo1Megakernel:
    """Modular persistent Blackhole megakernel for EVO-1 with sealed persistent buffers & Metal trace replay."""

    def __init__(
        self,
        weights_repo_or_path: Union[str, Path] = "zuoxingdong/evo1_libero",
        *,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_cameras: int = 2,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        mm_fidelity: int = 2,
        att_fidelity: int = 2,
        action_dim_override: Optional[int] = None,
    ) -> None:
        import ttnn

        self.weights_repo = str(weights_repo_or_path)
        self.profile_name, self.dispatch_mode, grid_x = resolve_dispatch_profile(dispatch)
        self.grid_x = int(grid_x)
        self.grid_y = 10
        self.cameras = int(num_cameras)
        self.default_num_steps = int(num_steps)
        if not 1 <= self.default_num_steps <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={self.default_num_steps} outside 1..{C.MAX_NUM_STEPS}")

        self.weights: Evo1FoldedWeights = load_evo1_weights(
            weights_repo_or_path, action_dim_override=action_dim_override
        )
        self.horizon = self.weights.chunk_size
        self.action_dim = self.weights.action_dim_raw
        self.preprocessor = C.Evo1Preprocessor(
            state_min=self.weights.state_min,
            state_max=self.weights.state_max,
            action_min=self.weights.action_min,
            action_max=self.weights.action_max,
            max_views=self.weights.max_views,
            num_cameras=self.cameras,
            action_dim=self.action_dim,
        )

        self.presets: List[C.Evo1CompiledPreset] = sorted(
            [
                C.make_preset(
                    num_cameras=self.cameras,
                    prompt_bucket=int(b),
                    action_row_bucket=64,
                    grid_x=self.grid_x,
                    grid_y=self.grid_y,
                    mm_fidelity=mm_fidelity,
                    att_fidelity=att_fidelity,
                )
                for b in prompt_buckets
            ],
            key=lambda p: p.prompt_bucket,
        )
        if not self.presets:
            raise ValueError("prompt_buckets must be non-empty")

        self._owns_device = device is None
        self.device = open_megakernel_device(device_id=device_id, dispatch=dispatch) if device is None else device
        self._closed = False
        self._traces: Dict[int, int] = {}
        self.registry = PersistentBufferRegistry()
        _LIVE.add(self)

        # Allocate ALL persistent weights, scratch, and I/O buffers BEFORE any Metal trace capture
        max_pt = max(p.pt for p in self.presets)
        max_pkt = max(p.pkt for p in self.presets)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.vision_prog = EvoVisionProgram(self.device, self.weights, self.presets[0], self.registry)
        self.prefix_shared = EvoPrefixWeightsOnDevice(
            self.device, self.weights, max_pt=max_pt, registry=self.registry, consts=self.vision_prog.consts
        )
        self.expert_shared = EvoExpertWeightsOnDevice(
            self.device, self.weights, max_pkt=max_pkt, registry=self.registry, consts=self.vision_prog.consts, ncol=self.grid_x
        )
        self.expert_shared.upload_runtime_schedule(self.default_num_steps)

        # Shared fixed-address I/O buffers across all prompt buckets
        self.im2col = self.registry.register(
            "io/im2col",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.cameras * C.V_M * TILE, C.V_PATCH_K_PAD]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.vis_out = self.registry.register(
            "io/vis_out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.cameras * C.TOKENS_PER_CAM, C.P_HIDDEN]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.fused_out = self.registry.register(
            "io/fused_out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([max_pkt * TILE, C.P_HIDDEN]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.state_in = self.registry.register(
            "io/state_in",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram),
        )
        self.noise = self.registry.register(
            "io/noise",
            ttnn.allocate_tensor_on_device(ttnn.Shape([64, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram),
        )
        self.out = self.registry.register(
            "io/out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([64, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram),
        )

        self.slots: Dict[int, _BucketSlot] = {
            p.prompt_bucket: _BucketSlot(self.device, p, self.prefix_shared, self.expert_shared, self.registry)
            for p in self.presets
        }
        self._im2col_host = torch.zeros(self.cameras * C.V_M * TILE, C.V_PATCH_K_PAD, dtype=torch.bfloat16)
        self._state_tile_host = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        self._nz_pad_host = torch.zeros(64, TILE, dtype=torch.float32)
        self.kernel_digest = evo1_kernel_digest()

    @property
    def compiled_presets(self) -> List[CompiledPreset]:
        return list(self.presets)

    def select_bucket(self, n_non_img: int, explicit_bucket: Optional[int] = None) -> int:
        if explicit_bucket is not None:
            b = int(explicit_bucket)
            if b not in self.slots:
                raise ValueError(f"prompt_bucket={b} not compiled (available: {sorted(self.slots)})")
            if n_non_img > b:
                raise ValueError(f"Prompt has {n_non_img} non-image tokens, exceeding bucket {b}")
            return b
        for p in self.presets:
            if p.prompt_bucket >= n_non_img:
                return p.prompt_bucket
        raise ValueError(
            f"Prompt has {n_non_img} non-image tokens, exceeding max compiled bucket {self.presets[-1].prompt_bucket}"
        )

    def _run_3_stages(self, bucket: int) -> None:
        slot = self.slots[bucket]
        self.vision_prog.run(self.im2col, self.vis_out)
        slot.prefix_prog.run(
            self.vis_out, self.fused_out, slot.src_idx, slot.causal_mask, slot.cos_p, slot.sin_p
        )
        slot.expert_prog.run(self.fused_out, self.state_in, slot.ctx_mask, self.noise, self.out)

    def capture(self, bucket: int) -> None:
        """Seal persistent buffers and capture ONE Metal trace for ``bucket`` (all 3 stages!)."""
        import ttnn

        self._check_open()
        b = int(bucket)
        if b in self._traces:
            return
        # Eager compile before sealing/capture
        self._run_3_stages(b)
        ttnn.synchronize_device(self.device)
        self.registry.seal()
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            self._run_3_stages(b)
        except BaseException:
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.release_trace(self.device, tid)
            raise
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        self._traces[b] = tid

    def warmup(self, prompt_buckets: Optional[Sequence[int]] = None) -> None:
        """Eagerly compile and capture Metal traces for requested (or all) prompt buckets."""
        import ttnn

        buckets = [p.prompt_bucket for p in self.presets] if prompt_buckets is None else [int(x) for x in prompt_buckets]
        for b in buckets:
            if b not in self._traces:
                self._run_3_stages(b)
        ttnn.synchronize_device(self.device)
        for b in buckets:
            self.capture(b)

    def replay(self, bucket: int) -> Any:
        import ttnn

        self._check_open()
        self.registry.verify()
        ttnn.execute_trace(self.device, self._traces[int(bucket)], cq_id=0, blocking=True)
        return self.out

    def _write_inputs(
        self,
        *,
        bucket: int,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        prompt: str,
        state_norm: torch.Tensor,
        noise_50_24: torch.Tensor,
        num_steps: int,
        dt: Optional[float] = None,
    ) -> None:
        import ttnn

        slot = self.slots[bucket]
        # 1. Runtime schedule (64 B ctrl + step time emb; no-op if unchanged!)
        self.expert_shared.upload_runtime_schedule(num_steps, dt)

        # 2. Vision im2col patches [cameras * 1056, 640] bf16 (batched resize + preallocated buffer)
        im2 = C.preprocess_images_to_im2col_bf16(images_rgb, self._im2col_host)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(im2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.im2col,
        )

        # 3. Prompt tensors (cached per instruction string on device slot -> skipped when task unchanged!)
        pkey = prompt.strip()
        if slot._last_prompt_key != pkey:
            pt_in = self.preprocessor.build_prompt_tensors(pkey, bucket)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    pt_in["src_idx"].reshape(slot.preset.pt, TILE).contiguous(),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                ),
                slot.src_idx,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_in["causal_mask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.causal_mask,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_in["cos_p"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.cos_p,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_in["sin_p"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.sin_p,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_in["ctx_mask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.ctx_mask,
            )
            slot._last_prompt_key = pkey

        # 4. Normalized state tile [32, 32] bf16
        self._state_tile_host[0, : C.MAX_STATE_DIM] = state_norm[: C.MAX_STATE_DIM].to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._state_tile_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.state_in,
        )

        # 5. Masked initial uniform noise [64, 32] fp32 (cols action_dim..31 and rows 50..63 zeroed)
        src = noise_50_24.reshape(-1, noise_50_24.shape[-1]).to(torch.float32)
        h_n = min(self.horizon, src.shape[0])
        d_n = min(self.action_dim, src.shape[1])
        self._nz_pad_host[:h_n, :d_n] = src[:h_n, :d_n]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._nz_pad_host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.noise,
        )

    def predict(
        self,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        prompt: str,
        state: Union[np.ndarray, torch.Tensor, Sequence[float]],
        *,
        seed: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        request: Optional[RuntimeRequest] = None,
        binarize_gripper: bool = False,
    ) -> Tuple[np.ndarray, float, int]:
        """Run end-to-end 3-stage persistent Blackhole megakernel -> ``(actions [50, 7], infer_ms, bucket)``."""
        import ttnn

        if len(images_rgb) != self.cameras:
            raise ValueError(f"Expected {self.cameras} camera images, got {len(images_rgb)}")

        req_steps = int(
            num_steps
            if num_steps is not None
            else (request.num_steps if request is not None else self.default_num_steps)
        )
        req_bucket = (
            prompt_bucket
            if prompt_bucket is not None
            else (request.prompt_bucket if request is not None and request.prompt_bucket > 0 else None)
        )
        req_seed = seed if seed is not None else (request.seed if request is not None else None)

        n_non_img = self.preprocessor.count_non_img_tokens(prompt)
        bucket = self.select_bucket(n_non_img, req_bucket)
        self.capture(bucket)

        state_norm = self.preprocessor.normalize_state(state)
        if noise is not None:
            noise_t = torch.as_tensor(noise, dtype=torch.float32)
        else:
            if req_seed is not None:
                gen = torch.Generator().manual_seed(int(req_seed))
                noise_t = torch.rand(self.horizon, C.MAX_ACTION_DIM, generator=gen) * 2.0 - 1.0
            else:
                noise_t = torch.rand(self.horizon, C.MAX_ACTION_DIM) * 2.0 - 1.0

        t0 = time.perf_counter()
        self._write_inputs(
            bucket=bucket,
            images_rgb=images_rgb,
            prompt=prompt,
            state_norm=state_norm,
            noise_50_24=noise_t,
            num_steps=req_steps,
        )
        out_dev = self.replay(bucket)
        out_host = ttnn.to_torch(out_dev)[: self.horizon, : C.MAX_ACTION_DIM].float()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        actions = self.preprocessor.unnormalize_actions(out_host, binarize_gripper=binarize_gripper)
        return actions, lat_ms, bucket

    def benchmark_preset_replay(
        self,
        prompt_buckets: Optional[Sequence[int]] = None,
        step_counts: Sequence[int] = (10, 16, 32),
        *,
        n_warmup: int = 3,
        n_iters: int = 20,
    ) -> List[Tuple[str, float, float, float]]:
        """Measure pure Metal trace replay latency (median, p10, p90 ms) across buckets & runtime step counts."""
        buckets = [p.prompt_bucket for p in self.presets] if prompt_buckets is None else [int(x) for x in prompt_buckets]
        self.warmup(buckets)
        results: List[Tuple[str, float, float, float]] = []
        for b in buckets:
            preset = self.slots[b].preset
            for n_steps in step_counts:
                self.expert_shared.upload_runtime_schedule(int(n_steps))
                for _ in range(n_warmup):
                    self.replay(b)
                lats = []
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    self.replay(b)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                arr = np.asarray(lats, dtype=np.float64)
                results.append(
                    (
                        f"{preset.name}_n{int(n_steps)}",
                        round(float(np.median(arr)), 2),
                        round(float(np.percentile(arr, 10)), 2),
                        round(float(np.percentile(arr, 90)), 2),
                    )
                )
        # Restore default schedule
        self.expert_shared.upload_runtime_schedule(self.default_num_steps)
        return results

    def info(self) -> Dict[str, Any]:
        return {
            "model": "evo1-base-p150",
            "weights_repo": self.weights_repo,
            "dispatch_profile": self.profile_name,
            "dispatch_mode": self.dispatch_mode,
            "worker_grid": f"{self.grid_x}x{self.grid_y}",
            "num_cameras": self.cameras,
            "action_horizon": self.horizon,
            "action_dim": self.action_dim,
            "action_row_bucket": 64,
            "prompt_buckets": [p.prompt_bucket for p in self.presets],
            "default_num_steps": self.default_num_steps,
            "runtime_num_steps_range": [1, C.MAX_NUM_STEPS],
            "kernel_digest": self.kernel_digest,
            "compiled_presets": [p.name for p in self.presets],
        }

    def release_trace(self) -> None:
        import ttnn

        for tid in self._traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()

    def close(self) -> None:
        import ttnn

        if self._closed:
            return
        self.release_trace()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            try:
                ttnn.close_device(self.device)
            finally:
                self.device = None
        self._closed = True
        _LIVE.discard(self)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Evo1Megakernel is closed")

    def __enter__(self) -> "Evo1Megakernel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
