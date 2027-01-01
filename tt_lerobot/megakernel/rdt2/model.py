"""Unified modular 3-stage persistent Blackhole megakernel for RDT2-FM (``changh95/rdt2-base-p150``).

Runs the entire 4.75B-parameter VLA pipeline as 3 persistent ``ttnn.generic_op`` 8-bank ``bfloat8_b``
megakernels captured into ONE sealed Metal trace per compiled prompt bucket (``416 / 448 / 512``):
  - Stage 1 (``RDT2_VISION``): Folded PatchEmbed + 32L Qwen2.5-VL ViT + 2x2 Merger -> ``[384, 3584]`` RM.
  - Stage 2 (``RDT2_PREFIX``): Direct Token+Vision Embed + 13 full layers + Layer-13 K/V of Qwen2.5-VL-7B
    (uniform ``rpb=2`` bands across ``416/448/512`` -> ZERO hangs at bucket 512, 100% L1-resident fp32
    residual & SwiGLU H, Dual-NoC K-outer W_DOWN, exact mRoPE + k_bias T/D tables) -> 14L bfp8 K/V caches.
  - Stage 3 (``RDT2_EXPERT``): Zero-global-barrier 14L RDT DiT Action Expert with permanent L1 14L bfp8
    Cross-KV, continuous depth-4 ``trid`` 8-bank bfp8 weight streaming, 88-core systolic FFN, fused
    64-core FC1->FC2, and fixed 64B DRAM ``ctrl_buf`` for zero-recapture runtime ``num_steps`` (``1..16``).
"""

from __future__ import annotations

import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    L1_RING_GATE_BYTES,
    PersistentBufferRegistry,
    TILE,
    kernel_source_digest,
    open_megakernel_device,
    resolve_dispatch_profile,
)
from . import config as C
from .expert_program import RE_KERNELS, RDT2ExpertProgram, RDT2ExpertWeightsOnDevice
from .prefix_program import RP_KERNELS, RDT2PrefixProgram, RDT2PrefixWeightsOnDevice
from .vision_program import RV_KERNELS, RDT2VisionProgram
from .weights import RDT2FoldedWeights, load_rdt2_weights

_KDIR = Path(__file__).resolve().parent / "kernels"


def rdt2_kernel_digest() -> str:
    """16-hex SHA256 digest over all RDT2 C++ kernel sources and headers."""
    paths = [
        _KDIR / "rdt2_common.hpp",
        _KDIR / "rv_defs.hpp",
        _KDIR / "rp_defs.hpp",
        _KDIR / "re_defs.hpp",
        *RV_KERNELS.values(),
        *RP_KERNELS.values(),
        *RE_KERNELS.values(),
    ]
    return kernel_source_digest(paths)


class _BucketSlot:
    """Fixed-address per-prompt-bucket persistent device buffers, programs, & sealed Metal trace."""

    def __init__(
        self,
        device,
        prefix_preset: C.RDT2CompiledPreset,
        expert_preset: C.RDT2CompiledPreset,
        prefix_shared: RDT2PrefixWeightsOnDevice,
        expert_shared: RDT2ExpertWeightsOnDevice,
        registry: PersistentBufferRegistry,
        max_pt: int,
    ) -> None:
        import ttnn

        self.preset = prefix_preset
        self.bucket = prefix_preset.prefix_len
        self.prefix_prog = RDT2PrefixProgram(device, prefix_shared, prefix_preset, registry)
        self.expert_prog = RDT2ExpertProgram(device, expert_shared, expert_preset, max_pt=max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG
        tag = prefix_preset.name

        self.tokens = registry.register(
            f"slot/{tag}/tokens",
            ttnn.from_torch(
                torch.zeros(1, self.bucket, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.exp_mask = registry.register(
            f"slot/{tag}/exp_mask",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([TILE, self.bucket]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.trace_id: Optional[int] = None
        self._last_tok_key: Optional[Tuple[str, int]] = None


_LIVE: "weakref.WeakSet[RDT2Megakernel]" = weakref.WeakSet()


class RDT2Megakernel:
    """100% on-device 3-stage persistent Blackhole megakernel for RDT2-FM with sealed Metal traces."""

    def __init__(
        self,
        *,
        weights_dirs: Optional[Mapping[str, str]] = None,
        normalizer_file: Optional[str] = None,
        local_files_only: bool = False,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_cameras: int = 2,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        vis_mm_fidelity: int = 0,
        mm_fidelity: int = 0,
        expert_mm_fidelity: int = 2,
        att_fidelity: int = 2,
        trace_region_size: int = 64_000_000,
    ) -> None:
        import ttnn

        self.profile_name, self.dispatch_mode, grid_x = resolve_dispatch_profile(dispatch)
        self.grid_x = int(grid_x)
        self.grid_y = 10
        self.cameras = int(num_cameras)
        if self.cameras not in (2, 3):
            raise ValueError(f"num_cameras={self.cameras} must be 2 or 3")
        self.default_num_steps = int(num_steps)
        if not 1 <= self.default_num_steps <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={self.default_num_steps} outside 1..{C.MAX_NUM_STEPS}")

        buckets = tuple(sorted({int(b) for b in prompt_buckets}))
        for b in buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"prompt_bucket={b} not in {C.SUPPORTED_PROMPT_BUCKETS}")
        self.prompt_buckets = buckets
        self.max_pt = max(buckets) // TILE
        self.vis_mm_fidelity = int(vis_mm_fidelity)
        self.mm_fidelity = int(mm_fidelity)
        self.expert_mm_fidelity = int(expert_mm_fidelity)
        self.att_fidelity = int(att_fidelity)
        self.kernel_digest = rdt2_kernel_digest()
        self._lock = threading.Lock()

        # 1. Load & fold weights BEFORE opening device
        self.weights: RDT2FoldedWeights = load_rdt2_weights(
            weights_dirs=weights_dirs, normalizer_file=normalizer_file, local_files_only=local_files_only
        )
        self.action_dim = int(self.weights.action_dim)
        self.state_dim = int(self.weights.state_dim)
        self.preprocessor = C.RDT2Preprocessor(
            processor_dir=self.weights.weight_paths["processor"],
            action_scale=self.weights.action_scale,
            action_offset=self.weights.action_offset,
            action_dim=self.action_dim,
            num_cameras=self.cameras,
        )

        # 2. Open device & allocate ALL persistent buffers before trace seal
        self._owns_device = device is None
        self.device = (
            open_megakernel_device(device_id=device_id, dispatch=dispatch, trace_region_size=trace_region_size)
            if device is None
            else device
        )
        self.registry = PersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG

        vis_preset = C.make_preset(
            num_cameras=self.cameras,
            grid_x=self.grid_x,
            prompt_bucket=buckets[0],
            mm_fidelity=self.vis_mm_fidelity,
            att_fidelity=self.att_fidelity,
        )
        self.vision_prog = RDT2VisionProgram(self.device, self.weights, vis_preset, self.registry)
        self.prefix_shared = RDT2PrefixWeightsOnDevice(
            self.device, self.weights, max_pt=self.max_pt, registry=self.registry, ncol=self.grid_x
        )
        self.expert_shared = RDT2ExpertWeightsOnDevice(self.device, self.weights, self.registry)

        # Fixed-address shared Vision input buffer
        self.pix_in = self.registry.register(
            "io/pix_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.V_M * TILE, C.V_KP * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram
            ),
        )

        # Per-bucket slots (416 / 448 / 512)
        self.slots: Dict[int, _BucketSlot] = {}
        for b in self.prompt_buckets:
            p_pre = C.make_preset(
                num_cameras=self.cameras,
                grid_x=self.grid_x,
                prompt_bucket=b,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            p_exp = C.make_preset(
                num_cameras=self.cameras,
                grid_x=self.grid_x,
                prompt_bucket=b,
                mm_fidelity=self.expert_mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            self.slots[b] = _BucketSlot(
                self.device, p_pre, p_exp, self.prefix_shared, self.expert_shared, self.registry, max_pt=self.max_pt
            )

        # Initialize default runtime state/steps on device
        self.expert_shared.update_runtime(np.zeros(self.state_dim, dtype=np.float32), self.default_num_steps)
        self.expert_shared.upload_noise(torch.zeros(C.E_HORIZON, self.action_dim, dtype=torch.float32))
        self._warmed = False
        _LIVE.add(self)

    def _run_bucket_eager(self, slot: _BucketSlot) -> Any:
        img_out = self.vision_prog.run(self.pix_in)
        k_all, v_all = slot.prefix_prog.run(img_out, slot.tokens)
        return slot.expert_prog.run(k_all, v_all, slot.exp_mask)

    def warmup(self) -> None:
        """JIT-compile every stage & prompt bucket eagerly, seal persistent buffers, and capture 1 Metal trace per bucket."""
        import ttnn

        if self._warmed:
            return
        # Populate valid dummy tokens/masks for eager warmup so attention never sees uninitialized DRAM
        dummy_pix = torch.zeros(C.V_M * TILE, C.V_KP * TILE, dtype=torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(dummy_pix, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in
        )
        for b, slot in self.slots.items():
            tok_i32, pmask, _, _ = self.preprocessor.build_tokens_and_mask(
                "Pour water from the plastic bottle into the cup",
                prompt_bucket=b,
                available_buckets=self.prompt_buckets,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(tok_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), slot.tokens
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pmask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.exp_mask
            )
            self._run_bucket_eager(slot)
            ttnn.synchronize_device(self.device)

        # Seal persistent buffers BEFORE capturing ANY Metal trace!
        self.registry.seal()

        for b, slot in self.slots.items():
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._run_bucket_eager(slot)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            slot.trace_id = tid
            slot._last_tok_key = None

        self._warmed = True

    def predict(
        self,
        images: Sequence[np.ndarray],
        instruction: str,
        state: Optional[Sequence[float] | np.ndarray] = None,
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float], int, int]:
        """Run one end-to-end RDT2-FM inference call.

        Returns ``(actions [24, 20] fp32 unnormalized, timing_ms dict, prompt_bucket, num_tokens)``.
        """
        import ttnn

        with self._lock:
            if not self._warmed:
                self.warmup()

            t_all0 = time.perf_counter()
            n_steps = self.default_num_steps if num_steps is None else int(num_steps)
            st = np.zeros(self.state_dim, dtype=np.float32) if state is None else np.asarray(state, dtype=np.float32).reshape(-1)
            if st.size != self.state_dim or not np.all(np.isfinite(st)):
                raise ValueError(f"state must be {self.state_dim} finite floats, got shape {st.shape}")

            # Host preprocess
            t_pre0 = time.perf_counter()
            pix = self.preprocessor.preprocess_images_to_patches(images)
            tok_i32, pmask, bkt, n_tok = self.preprocessor.build_tokens_and_mask(
                instruction, prompt_bucket=prompt_bucket, available_buckets=self.prompt_buckets
            )
            if noise is None:
                g = torch.Generator()
                if seed is not None:
                    g.manual_seed(int(seed))
                noise_t = torch.randn((1, C.E_HORIZON, self.action_dim), generator=g, dtype=torch.float32)
            else:
                noise_t = noise
            pre_ms = (time.perf_counter() - t_pre0) * 1000.0

            # Upload fixed-address inputs & verify sealed buffer addresses
            t_inf0 = time.perf_counter()
            self.registry.verify()
            slot = self.slots[bkt]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pix.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in
            )
            tok_key = (instruction, n_tok)
            if slot._last_tok_key != tok_key:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(tok_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), slot.tokens
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(pmask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.exp_mask
                )
                slot._last_tok_key = tok_key

            self.expert_shared.update_runtime(st, n_steps)
            self.expert_shared.upload_noise(noise_t)

            assert slot.trace_id is not None
            t_dev0 = time.perf_counter()
            ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
            dev_ms = (time.perf_counter() - t_dev0) * 1000.0
            nsample = ttnn.to_torch(self.expert_shared.out).float()[: C.E_HORIZON, : self.action_dim]
            actions = self.preprocessor.unnormalize_actions(nsample)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            tot_ms = (time.perf_counter() - t_all0) * 1000.0

            return actions, {"preprocess": pre_ms, "device": dev_ms, "inference": inf_ms, "total": tot_ms}, bkt, n_tok

    def benchmark_preset_replay(
        self,
        *,
        prompt_buckets: Optional[Sequence[int]] = None,
        step_counts: Sequence[int] = (1, 5, 10),
        n_warmup: int = 5,
        n_iters: int = 30,
    ) -> List[Dict[str, Any]]:
        """Benchmark sealed unified 3-stage Metal trace replay across ``prompt_buckets x step_counts`` (ZERO recapture!)."""
        import ttnn

        if not self._warmed:
            self.warmup()
        bkts = list(prompt_buckets or self.prompt_buckets)
        zero_st = np.zeros(self.state_dim, dtype=np.float32)
        results: List[Dict[str, Any]] = []
        for b in bkts:
            slot = self.slots[b]
            assert slot.trace_id is not None
            for n in step_counts:
                self.expert_shared.update_runtime(zero_st, int(n))
                for _ in range(n_warmup):
                    ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
                times: List[float] = []
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
                    times.append((time.perf_counter() - t0) * 1000.0)
                med = float(np.median(times))
                # Total weights streamed across all 3 stages: Vision 0.768 GB + Prefix 3.223 GB + Expert N * 0.2134 GB
                total_gb = 0.768 + 3.223 + int(n) * 0.2134
                results.append(
                    {
                        "bucket": int(b),
                        "num_steps": int(n),
                        "median_ms": round(med, 3),
                        "p10_ms": round(float(np.percentile(times, 10)), 3),
                        "p90_ms": round(float(np.percentile(times, 90)), 3),
                        "eff_gbps": round(total_gb / (med / 1000.0), 1),
                    }
                )
        return results

    def check_elf_rings(self, cache_dir: str | Path) -> Dict[str, Any]:
        """Verify all 3 stages pass the strict `< 128 KiB` 5-RISC ELF kernel-config ring gate."""
        from tt_lerobot.megakernel.fabric_tp.mesh import check_mesh_elf_ring

        out = {
            "RDT2_VISION": check_mesh_elf_ring(cache_dir, {"brisc": "rv_brisc", "ncrisc": "rv_ncrisc", "trisc": "rv_trisc"}),
            "RDT2_PREFIX": check_mesh_elf_ring(cache_dir, {"brisc": "rp_brisc", "ncrisc": "rp_ncrisc", "trisc": "rp_trisc"}),
            "RDT2_EXPERT": check_mesh_elf_ring(cache_dir, {"brisc": "re_brisc", "ncrisc": "re_ncrisc", "trisc": "re_trisc"}),
        }
        out["all_pass"] = all(bool(v["passes_gate"]) for v in out.values())
        out["gate_bytes"] = L1_RING_GATE_BYTES
        return out

    def info(self) -> Dict[str, Any]:
        return {
            "model": "rdt2-base-p150",
            "backend": "ttnn.generic_op 3-stage 8-bank bfloat8_b persistent megakernel",
            "kernel_digest": self.kernel_digest,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": [self.grid_x, self.grid_y],
            "num_cameras": self.cameras,
            "camera_order": list(C.CAMERA_ORDER) if self.cameras == 2 else ["head_camera", "left_camera", "right_camera"],
            "prompt_buckets": list(self.prompt_buckets),
            "default_num_steps": self.default_num_steps,
            "num_steps_range": [1, C.MAX_NUM_STEPS],
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "chunk_shape": [C.E_HORIZON, self.action_dim],
            "rate_hz": C.ACTION_RATE_HZ,
            "action_layout": C.ACTION_LAYOUT,
            "action_units": C.ACTION_UNITS,
            "warmed": self._warmed,
        }

    def close(self) -> None:
        import ttnn

        for slot in self.slots.values():
            if slot.trace_id is not None:
                try:
                    ttnn.release_trace(self.device, slot.trace_id)
                except Exception:
                    pass
                slot.trace_id = None
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            try:
                ttnn.close_device(self.device)
            except Exception:
                pass
            self.device = None

    def __enter__(self) -> "RDT2Megakernel":
        self.warmup()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
