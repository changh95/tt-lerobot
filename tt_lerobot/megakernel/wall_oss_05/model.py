"""Unified modular 3-stage persistent Blackhole megakernel for Wall-OSS-0.5 (``lerobot/wall-oss-0.5``).

Runs the entire 4.1B-parameter Hard-Routed 2-Expert MoT Flow-Matching VLA as 3 persistent
``ttnn.generic_op`` 8-bank ``bfloat8_b`` megakernels captured into ONE sealed Metal trace per
compiled prompt bucket (``704 / 768``):
  - Stage 1 (``W05_VISION``): Folded PatchEmbed + 32L Qwen2.5-VL-3B ViT (2 x 448x448 -> 64 exact tiles,
    ZERO padding rows, ZERO attention mask tiles, 100% 8/8 DST fill) + 2x2 Merger -> ``[512, 2048]`` RM.
  - Stage 2 (``W05_PREFIX``): On-device multimodal Token+Vision embed + 35 full layers + Layer-35 K/V
    of Qwen2.5-VL-3B VLM pathway (``token_type=0``, H=2048, I=11008->11264, H_Q=16, H_KV=2, HD=128,
    mRoPE, exact fp64 k_bias T/D tables, 2-half L1 W_DOWN) -> 36L bfp8 K/V caches.
  - Stage 3 (``W05_EXPERT``): Zero-global-barrier 64-core continuous depth-4 trid 8-bank bfp8 36L Action
    Expert (``token_type=1``, H=1024, I=2048, H_Q=16, H_KV=2, 8:1 GQA dedup KV, causal action self-attn,
    exact fp64-folded w1+w2 action/time embedding, permanent L1 fp32 residual & Euler x_t, fixed 128B
    DRAM ``ctrl_buf`` for zero-recapture runtime ``num_steps`` 1..16).
"""

from __future__ import annotations

import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from .expert_program import WE_KERNELS, WallOSS05ExpertProgram, WallOSS05ExpertWeightsOnDevice
from .prefix_program import WP_KERNELS, WallOSS05PrefixProgram, WallOSS05PrefixWeightsOnDevice
from .vision_program import WV_KERNELS, WallOSS05VisionProgram
from .weights import WallOSS05FoldedWeights, load_wall_oss_05_weights

_KDIR = Path(__file__).resolve().parent / "kernels"


def wall_oss_05_kernel_digest() -> str:
    """16-hex SHA256 digest over all Wall-OSS-0.5 C++ kernel sources and headers."""
    paths = [
        _KDIR / "w05_common.hpp",
        _KDIR / "wv_defs.hpp",
        _KDIR / "wp_defs.hpp",
        _KDIR / "we_defs.hpp",
        *WV_KERNELS.values(),
        *WP_KERNELS.values(),
        *WE_KERNELS.values(),
    ]
    return kernel_source_digest(paths)


class _BucketSlot:
    """Fixed-address per-prompt-bucket persistent device buffers, programs, & sealed Metal trace."""

    def __init__(
        self,
        device,
        prefix_preset: C.WallOSS05CompiledPreset,
        expert_preset: C.WallOSS05CompiledPreset,
        prefix_shared: WallOSS05PrefixWeightsOnDevice,
        expert_shared: WallOSS05ExpertWeightsOnDevice,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.preset = prefix_preset
        self.bucket = prefix_preset.prefix_len
        self.prefix_prog = WallOSS05PrefixProgram(device, prefix_shared, prefix_preset, registry)
        self.expert_prog = WallOSS05ExpertProgram(device, expert_shared, expert_preset)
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
        self._last_pmask_n: Optional[int] = None


_LIVE: "weakref.WeakSet[WallOSS05Megakernel]" = weakref.WeakSet()


class WallOSS05Megakernel:
    """100% on-device 3-stage persistent Blackhole megakernel for Wall-OSS-0.5 with sealed Metal traces."""

    def __init__(
        self,
        *,
        pretrained_name_or_path: str | Path = C.REPO_ID,
        local_files_only: bool = False,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        vis_mm_fidelity: int = 0,
        mm_fidelity: int = 2,
        expert_mm_fidelity: int = 2,
        att_fidelity: int = 2,
        trace_region_size: int = 64_000_000,
    ) -> None:
        import ttnn

        self.profile_name, self.dispatch_mode, grid_x = resolve_dispatch_profile(dispatch)
        self.grid_x = int(grid_x)
        self.grid_y = 10
        self.cameras = C.V_N_CAM
        self.pretrained_name_or_path = str(pretrained_name_or_path)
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
        self.kernel_digest = wall_oss_05_kernel_digest()
        self._lock = threading.Lock()

        # 1. Load & fold weights into anonymous RAM BEFORE opening device
        self.weights: WallOSS05FoldedWeights = load_wall_oss_05_weights(
            pretrained_name_or_path, local_files_only=local_files_only
        )
        self.preprocessor = C.WallOSS05Preprocessor(
            checkpoint_dir=self.weights.checkpoint_dir,
            state_q01=self.weights.state_q01,
            state_q99=self.weights.state_q99,
            action_q01=self.weights.action_q01,
            action_q99=self.weights.action_q99,
        )

        # 2. Open device & allocate ALL persistent buffers BEFORE trace seal
        self._owns_device = device is None
        self.device = (
            open_megakernel_device(device_id=device_id, dispatch=dispatch, trace_region_size=trace_region_size)
            if device is None
            else device
        )
        self.registry = PersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG

        vis_preset = C.make_preset(
            grid_x=self.grid_x,
            prompt_bucket=buckets[0],
            mm_fidelity=self.vis_mm_fidelity,
            att_fidelity=self.att_fidelity,
        )
        self.vision_prog = WallOSS05VisionProgram(self.device, self.weights, vis_preset, self.registry)
        self.prefix_shared = WallOSS05PrefixWeightsOnDevice(
            self.device, self.weights, max_pt=self.max_pt, registry=self.registry, ncol=self.grid_x
        )
        self.expert_shared = WallOSS05ExpertWeightsOnDevice(
            self.device, self.weights, max_pt=self.max_pt, registry=self.registry, consts=self.prefix_shared.consts
        )

        self.pix_in = self.registry.register(
            "io/pix_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.V_M * TILE, C.V_KP * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram
            ),
        )

        self.slots: Dict[int, _BucketSlot] = {}
        for b in self.prompt_buckets:
            p_pre = C.make_preset(
                grid_x=self.grid_x,
                prompt_bucket=b,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            p_exp = C.make_preset(
                grid_x=self.grid_x,
                prompt_bucket=b,
                mm_fidelity=self.expert_mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            self.slots[b] = _BucketSlot(
                self.device, p_pre, p_exp, self.prefix_shared, self.expert_shared, self.registry
            )

        self.expert_shared.update_runtime(self.default_num_steps)
        self.expert_shared.upload_noise(torch.zeros(C.E_CHUNK_SIZE, C.E_ACTION_DIM, dtype=torch.float32))
        self._warmed = False
        _LIVE.add(self)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path = C.REPO_ID,
        *,
        local_files_only: bool = False,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        warmup: bool = True,
        **kwargs: Any,
    ) -> "WallOSS05Megakernel":
        model = cls(
            pretrained_name_or_path=pretrained_name_or_path,
            local_files_only=local_files_only,
            device=device,
            device_id=device_id,
            dispatch=dispatch,
            num_steps=num_steps,
            prompt_buckets=prompt_buckets,
            **kwargs,
        )
        if warmup:
            model.warmup()
        return model

    def _run_bucket_eager(self, slot: _BucketSlot) -> Any:
        img_out = self.vision_prog.run(self.pix_in)
        k_all, v_all = slot.prefix_prog.run(img_out, slot.tokens)
        return slot.expert_prog.run(k_all, v_all, slot.exp_mask)

    def warmup(self) -> None:
        """JIT-compile every stage & prompt bucket eagerly, seal persistent buffers, and capture 1 Metal trace per bucket."""
        import ttnn

        if self._warmed:
            return
        dummy_pix = torch.zeros(C.V_M * TILE, C.V_KP * TILE, dtype=torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(dummy_pix, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in
        )
        zero_st = np.zeros(C.E_STATE_DIM, dtype=np.float32)
        for b, slot in self.slots.items():
            tok_i32, pmask, act_rope, _, n_pre = self.preprocessor.build_prefix_inputs(
                "Pick up the cup and place it on the tray.",
                zero_st,
                prompt_bucket=b,
                available_buckets=self.prompt_buckets,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(tok_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), slot.tokens
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pmask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.exp_mask
            )
            self.expert_shared.upload_act_rope(act_rope, n_pre)
            self._run_bucket_eager(slot)
            ttnn.synchronize_device(self.device)

        self.registry.seal()

        for b, slot in self.slots.items():
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._run_bucket_eager(slot)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            slot.trace_id = tid
            slot._last_pmask_n = None

        self._warmed = True

    def reconfigure_runtime_steps(
        self,
        num_steps: int,
        dof_mask: Optional[torch.Tensor | np.ndarray] = None,
    ) -> None:
        """Change runtime Euler step count (``1..16``) via fixed 128B DRAM ``ctrl_buf`` (ZERO trace recapture!)."""
        n = int(num_steps)
        if not 1 <= n <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={n} outside 1..{C.MAX_NUM_STEPS}")
        with self._lock:
            self.default_num_steps = n
            self.expert_shared.update_runtime(n, dof_mask=dof_mask)

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[Sequence[float] | np.ndarray | torch.Tensor] = None,
        *,
        dof_mask: Optional[torch.Tensor | np.ndarray] = None,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        return_normalized: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float], int, int]:
        """Run one end-to-end Wall-OSS-0.5 inference call.

        Returns ``(actions [32, 26] fp32, timing_ms dict, prompt_bucket, prefix_len)``.
        """
        import ttnn

        with self._lock:
            if not self._warmed:
                self.warmup()

            t_all0 = time.perf_counter()
            n_steps = self.default_num_steps if num_steps is None else int(num_steps)
            st = (
                np.zeros(C.E_STATE_DIM, dtype=np.float32)
                if state is None
                else np.asarray(state, dtype=np.float32).reshape(-1)
            )
            if not np.all(np.isfinite(st)):
                raise ValueError("state must contain finite floats")

            t_pre0 = time.perf_counter()
            pix = self.preprocessor.preprocess_images_to_patches(images)
            tok_i32, pmask, act_rope, bkt, n_pre = self.preprocessor.build_prefix_inputs(
                instruction, st, prompt_bucket=prompt_bucket, available_buckets=self.prompt_buckets
            )
            if noise is None:
                g = torch.Generator()
                if seed is not None:
                    g.manual_seed(int(seed))
                noise_t = torch.randn((1, C.E_CHUNK_SIZE, C.E_ACTION_DIM), generator=g, dtype=torch.float32)
            else:
                noise_t = noise
            pre_ms = (time.perf_counter() - t_pre0) * 1000.0

            t_inf0 = time.perf_counter()
            self.registry.verify()
            slot = self.slots[bkt]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pix.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(tok_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), slot.tokens
            )
            if slot._last_pmask_n != n_pre:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(pmask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.exp_mask
                )
                slot._last_pmask_n = n_pre

            self.expert_shared.upload_act_rope(act_rope, n_pre)
            self.expert_shared.update_runtime(n_steps, dof_mask=dof_mask)
            self.expert_shared.upload_noise(noise_t)

            assert slot.trace_id is not None
            ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
            nsample = ttnn.to_torch(self.expert_shared.out).float()[: C.E_CHUNK_SIZE, : C.E_ACTION_DIM]
            actions = nsample.numpy() if return_normalized else self.preprocessor.unnormalize_actions(nsample)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            tot_ms = (time.perf_counter() - t_all0) * 1000.0

            return actions, {"preprocess": pre_ms, "inference": inf_ms, "total": tot_ms}, bkt, n_pre

    def benchmark_replay(
        self,
        *,
        prompt_buckets: Optional[Sequence[int]] = None,
        step_counts: Sequence[int] = (1, 5, 10),
        n_warmup: int = 5,
        n_iters: int = 25,
    ) -> List[Dict[str, Any]]:
        """Benchmark sealed unified 3-stage Metal trace replay across ``prompt_buckets x step_counts`` (ZERO recapture!)."""
        import ttnn

        if not self._warmed:
            self.warmup()
        bkts = list(prompt_buckets or self.prompt_buckets)
        results: List[Dict[str, Any]] = []
        for b in bkts:
            slot = self.slots[b]
            assert slot.trace_id is not None
            for n in step_counts:
                self.expert_shared.update_runtime(int(n))
                for _ in range(n_warmup):
                    ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
                times: List[float] = []
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
                    times.append((time.perf_counter() - t0) * 1000.0)
                med = float(np.median(times))
                # Total bfp8 weights streamed across all 3 stages: Vision 0.710 GB + Prefix 2.870 GB + Expert N * 0.436 GB
                total_gb = 0.710 + 2.870 + int(n) * 0.436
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
            "W05_VISION": check_mesh_elf_ring(cache_dir, {"brisc": "wv_brisc", "ncrisc": "wv_ncrisc", "trisc": "wv_trisc"}),
            "W05_PREFIX": check_mesh_elf_ring(cache_dir, {"brisc": "wp_brisc", "ncrisc": "wp_ncrisc", "trisc": "wp_trisc"}),
            "W05_EXPERT": check_mesh_elf_ring(cache_dir, {"brisc": "we_brisc", "ncrisc": "we_ncrisc", "trisc": "we_trisc"}),
        }
        out["all_pass"] = all(bool(v["passes_gate"]) for v in out.values())
        out["gate_bytes"] = L1_RING_GATE_BYTES
        return out

    def info(self) -> Dict[str, Any]:
        return {
            "model": "wall_oss_05",
            "checkpoint": self.pretrained_name_or_path,
            "backend": "ttnn.generic_op 3-stage 8-bank bfloat8_b persistent Blackhole megakernel",
            "kernel_digest": self.kernel_digest,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": [self.grid_x, self.grid_y],
            "num_cameras": self.cameras,
            "camera_keys": list(C.CAMERA_KEYS),
            "camera_slots": list(C.CAMERA_SLOTS),
            "prompt_buckets": list(self.prompt_buckets),
            "default_num_steps": self.default_num_steps,
            "num_steps_range": [1, C.MAX_NUM_STEPS],
            "chunk_shape": [C.E_CHUNK_SIZE, C.E_ACTION_DIM],
            "state_dim": C.E_STATE_DIM,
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

    def __enter__(self) -> "WallOSS05Megakernel":
        self.warmup()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
