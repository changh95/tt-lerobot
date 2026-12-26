"""Unified modular 3-stage persistent Blackhole megakernel for EO-1 (``lerobot/eo1-base``).

Runs the entire 3.8B-parameter unified Qwen2.5-VL-3B + 2-layer MLP Flow-Matching VLA as 3 persistent
``ttnn.generic_op`` 8-bank ``bfloat8_b`` weight / 100% ``bfloat16`` activation megakernels captured into
ONE sealed Metal trace per compiled prompt bucket (``256 / 384 / 512``) with ZERO host round-trip
between stages:
  - Stage 1 (``EO1_VISION``): Folded PatchEmbed + 32L Qwen2.5-VL-3B ViT (dynamic multi-resolution 2-cam
    window + per-camera full attn, 2-half zero-reread bf16 H) + 2x2 Merger -> ``[257, 2048]`` RM.
  - Stage 2 (``EO1_PREFIX``): On-device Token + Vision + dedicated ``C_STATE_EMB`` scatter-embed + 36L
    Qwen2.5-VL-3B causal prefill (exact 50/50 West/East 150.0 pages/bank 8-bank bfp8 backbone arena
    SHARED with Stage 3, 1-pass bf16 H at bucket 256 / zero-reread 2-half bf16 H at 384 & 512, exact
    mRoPE + shared-mu fp64 DC-shifted k_bias tables) -> 36 compact bf16 ``(K_all, V_all)`` caches.
  - Stage 3 (``EO1_DENOISE_LOOP``): Zero-global-barrier persistent multi-step (``N=1..16`` via 64B DRAM
    ``ctrl_buf`` with ZERO trace recapture!) 36L shared-arena flow-matching engine (continuous depth-4
    ``trid`` weight streaming directly from Stage 2's 3.01 GB arena, Row-8 overlapped Prefix KV feeders,
    causal FlashAttn over ``[PT | 1]``, folded ``action_in/time_mlp`` & ``action_out``, exact fp32 Euler).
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
from .denoise_program import ED_KERNELS, EO1DenoiseProgram, EO1DenoiseSharedOnDevice
from .prefix_program import EP_KERNELS, EO1BackboneWeightsOnDevice, EO1PrefixProgram
from .vision_program import EV_KERNELS, EO1VisionProgram
from .weights import EO1FoldedWeights, load_eo1_weights

_KDIR = Path(__file__).resolve().parent / "kernels"

# Exact packed 8-bank bfp8 weight stream sizes (GB) for effective bandwidth reporting:
#   Vision: PatchEmbed (bf16, 1.56 MB) + 32 blocks (643.8 MB) + Merger (40.3 MB) = 0.686 GB
#   Shared 36L LLM Backbone: 36 * 83.558 MB = 3.008 GB (+ 4.46 MB w_time_out = 3.013 GB/denoise step)
_VISION_STREAM_GB = 0.686
_PREFIX_STREAM_GB = 3.008
_DENOISE_STEP_STREAM_GB = 3.013


def eo1_kernel_digest() -> str:
    """16-hex SHA256 digest over all EO-1 C++ kernel sources and headers."""
    paths = [
        _KDIR / "eo1_common.hpp",
        _KDIR / "ev_defs.hpp",
        _KDIR / "ep_defs.hpp",
        _KDIR / "ed_defs.hpp",
        *EV_KERNELS.values(),
        *EP_KERNELS.values(),
        *ED_KERNELS.values(),
    ]
    return kernel_source_digest(paths)


class _BucketSlot:
    """Fixed-address per-prompt-bucket persistent device buffers, programs, & sealed Metal trace."""

    def __init__(
        self,
        device,
        lm_preset: C.EO1CompiledPreset,
        backbone: EO1BackboneWeightsOnDevice,
        denoise_shared: EO1DenoiseSharedOnDevice,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.preset = lm_preset
        self.bucket = lm_preset.prefix_len
        self.pt = lm_preset.pt
        self.prefix_prog = EO1PrefixProgram(device, backbone, lm_preset, registry)
        self.denoise_prog = EO1DenoiseProgram(device, denoise_shared, lm_preset)
        dram = ttnn.DRAM_MEMORY_CONFIG
        tag = lm_preset.name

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
        self.den_mask = registry.register(
            f"slot/{tag}/den_mask",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([TILE, (self.pt + 1) * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.trace_id: Optional[int] = None
        self._last_pref_key: Optional[Tuple[str, Tuple[int, int, int, int], int]] = None


_LIVE: "weakref.WeakSet[EO1Megakernel]" = weakref.WeakSet()


class EO1Megakernel:
    """100% on-device 3-stage persistent Blackhole megakernel for LeRobot ``eo1`` (``lerobot/eo1-base``)."""

    def __init__(
        self,
        *,
        repo_or_dir: str = C.DEFAULT_REPO,
        local_files_only: bool = False,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        env_action_dim: int = C.DEFAULT_ENV_ACTION_DIM,
        vis_mm_fidelity: int = 3,
        mm_fidelity: int = 3,
        denoise_mm_fidelity: int = 3,
        att_fidelity: int = 3,
        trace_region_size: int = 64_000_000,
    ) -> None:
        import ttnn

        self.repo_or_dir = str(repo_or_dir)
        self.profile_name, self.dispatch_mode, grid_x = resolve_dispatch_profile(dispatch)
        self.grid_x = int(grid_x)
        self.grid_y = 10
        self.cameras = C.NUM_CAMERAS
        self.env_action_dim = int(env_action_dim)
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
        self.denoise_mm_fidelity = int(denoise_mm_fidelity)
        self.att_fidelity = int(att_fidelity)
        self.kernel_digest = eo1_kernel_digest()
        self._lock = threading.Lock()

        # 1. Load & algebraically fold weights into anonymous RAM BEFORE opening device
        self.weights: EO1FoldedWeights = load_eo1_weights(
            repo_or_dir=self.repo_or_dir, local_files_only=local_files_only
        )
        self.preprocessor = C.EO1Preprocessor(
            tokenizer_dir=self.weights.snapshot_dir,
            state_proj_w=self.weights.state_proj_w,
            state_proj_b=self.weights.state_proj_b,
            k_biases_36_2_128=self.weights.k_biases_f32,
            env_action_dim=self.env_action_dim,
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
            grid_x=self.grid_x,
            prompt_bucket=buckets[0],
            mm_fidelity=self.vis_mm_fidelity,
            att_fidelity=self.att_fidelity,
        )
        self.vision_prog = EO1VisionProgram(self.device, self.weights, vis_preset, self.registry)
        self.backbone = EO1BackboneWeightsOnDevice(
            self.device, self.weights, max_pt=self.max_pt, registry=self.registry, ncol=self.grid_x
        )
        self.denoise_shared = EO1DenoiseSharedOnDevice(self.device, self.backbone, self.registry)

        # Fixed-address shared Vision input buffer
        self.pix_in = self.registry.register(
            "io/pix_in",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.V_M * TILE, C.V_KP * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram
            ),
        )

        # Per-bucket slots (256 / 384 / 512), ALL sharing the single 3.01 GB 36L backbone arena!
        self.slots: Dict[int, _BucketSlot] = {}
        for b in self.prompt_buckets:
            p_pre = C.make_preset(
                grid_x=self.grid_x,
                prompt_bucket=b,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            p_den = C.make_preset(
                grid_x=self.grid_x,
                prompt_bucket=b,
                mm_fidelity=self.denoise_mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            slot = _BucketSlot(self.device, p_pre, self.backbone, self.denoise_shared, self.registry)
            if p_den != p_pre:
                slot.denoise_prog = EO1DenoiseProgram(self.device, self.denoise_shared, p_den)
            self.slots[b] = slot

        # Initialize runtime mutable buffers
        self.backbone.upload_state_emb(self.preprocessor.project_state_bf16(None))
        self.denoise_shared.update_runtime_steps(self.default_num_steps)
        self.denoise_shared.upload_noise(torch.zeros(C.CHUNK_SIZE, C.MAX_ACTION_DIM, dtype=torch.float32))
        self._last_act_key: Optional[Tuple[int, int, int, int, int, int]] = None
        self._warmed = False
        _LIVE.add(self)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = C.DEFAULT_REPO,
        *,
        warmup: bool = True,
        **kwargs: Any,
    ) -> "EO1Megakernel":
        """Load, allocate, and optionally JIT-warmup + trace-seal an ``EO1Megakernel``."""
        inst = cls(repo_or_dir=repo_or_dir, **kwargs)
        if warmup:
            inst.warmup()
        return inst

    def _run_bucket_eager(self, slot: _BucketSlot) -> Any:
        img_out = self.vision_prog.run(self.pix_in)
        k_all, v_all = slot.prefix_prog.run(img_out, slot.tokens)
        return slot.denoise_prog.run(k_all, v_all, slot.den_mask)

    def _upload_slot_inputs(
        self,
        slot: _BucketSlot,
        instruction: str,
        grid_thw: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
        vtables: Dict[str, Any],
    ) -> int:
        import ttnn

        res_key = (grid_thw[0][1], grid_thw[0][2], grid_thw[1][1], grid_thw[1][2])
        pd = self.preprocessor.build_prefix_and_denoise_inputs(
            instruction,
            grid_thw,
            vtables,
            prompt_bucket=slot.bucket,
            available_buckets=self.prompt_buckets,
        )
        n_tok = int(pd["prefix_len"])
        pref_key = (instruction, res_key, slot.bucket)
        if slot._last_pref_key != pref_key:
            put = ttnn.copy_host_to_device_tensor
            put(ttnn.from_torch(pd["tokens"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), slot.tokens)
            put(ttnn.from_torch(pd["pref_rope"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.prefix_prog.rope)
            put(ttnn.from_torch(pd["pref_ktab"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.prefix_prog.ktab)
            put(ttnn.from_torch(pd["den_mask"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot.den_mask)
            slot._last_pref_key = pref_key

        act_key = (*res_key, n_tok, slot.bucket)
        if self._last_act_key != act_key:
            put = ttnn.copy_host_to_device_tensor
            put(
                ttnn.from_torch(pd["act_rope"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self.denoise_shared.act_rope,
            )
            put(
                ttnn.from_torch(pd["act_ktab"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self.denoise_shared.act_ktab,
            )
            self._last_act_key = act_key
        return n_tok

    def warmup(self) -> None:
        """JIT-compile every stage & prompt bucket eagerly, seal persistent buffers, & capture 1 unified Metal trace per bucket."""
        import ttnn

        if self._warmed:
            return
        dummy_imgs = [np.zeros((256, 256, 3), dtype=np.uint8), np.zeros((256, 256, 3), dtype=np.uint8)]
        pix, grid_thw, vtables = self.preprocessor.preprocess_images(dummy_imgs)
        self.vision_prog.upload_vision_tables(grid_thw, vtables)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pix.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in
        )
        self.backbone.upload_state_emb(self.preprocessor.project_state_bf16(None))

        for _, slot in self.slots.items():
            self._upload_slot_inputs(slot, "Pick up the object and place it on the table.", grid_thw, vtables)
            self._run_bucket_eager(slot)
            ttnn.synchronize_device(self.device)

        # Seal ALL persistent buffer addresses BEFORE capturing ANY Metal trace!
        self.registry.seal()

        for _, slot in self.slots.items():
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._run_bucket_eager(slot)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            slot.trace_id = tid
            slot._last_pref_key = None

        self._last_act_key = None
        self._warmed = True

    def reconfigure_runtime_steps(self, num_steps: int) -> None:
        """Update runtime Euler step count (``1..16``) via fixed 64B DRAM ``ctrl_buf`` with ZERO trace recapture!"""
        with self._lock:
            n = int(num_steps)
            self.denoise_shared.update_runtime_steps(n)
            self.default_num_steps = n

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[Sequence[float] | np.ndarray | torch.Tensor] = None,
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        action_dim: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float], int, int]:
        """Run one end-to-end 100% on-device EO-1 VLA inference call via sealed unified Metal trace.

        Returns ``(actions [16, action_dim] fp32, timing_ms dict, prompt_bucket, prefix_len)``.
        """
        import ttnn

        with self._lock:
            if not self._warmed:
                self.warmup()

            t_all0 = time.perf_counter()
            n_steps = self.default_num_steps if num_steps is None else int(num_steps)
            if not 1 <= n_steps <= C.MAX_NUM_STEPS:
                raise ValueError(f"num_steps={n_steps} outside 1..{C.MAX_NUM_STEPS}")
            act_d = self.env_action_dim if action_dim is None else int(action_dim)
            if not 1 <= act_d <= C.MAX_ACTION_DIM:
                raise ValueError(f"action_dim={act_d} outside 1..{C.MAX_ACTION_DIM}")

            # 1. Host preprocessing (exact PIL BICUBIC + tokenization + mRoPE/D_l + state_proj)
            t_pre0 = time.perf_counter()
            pix, grid_thw, vtables = self.preprocessor.preprocess_images(images)
            st_emb = self.preprocessor.project_state_bf16(state)
            g0, g1 = vtables["cam0"], vtables["cam1"]
            ids = self.preprocessor.tokenize_prompt(instruction, g0["n_merged"], g1["n_merged"])
            prefix_len = ids.index(self.preprocessor.action_token_id)
            bkt = (
                C.choose_bucket(prefix_len, self.prompt_buckets)
                if prompt_bucket is None
                else int(prompt_bucket)
            )
            if bkt not in self.slots:
                raise ValueError(f"prompt_bucket={bkt} not compiled (available: {list(self.prompt_buckets)})")
            if prefix_len > bkt:
                raise ValueError(f"Prefix length {prefix_len} exceeds prompt_bucket={bkt}")

            if noise is None:
                gen = torch.Generator()
                if seed is not None:
                    gen.manual_seed(int(seed))
                noise_t = torch.randn((1, C.CHUNK_SIZE, C.MAX_ACTION_DIM), generator=gen, dtype=torch.float32)
            else:
                noise_t = noise
            pre_ms = (time.perf_counter() - t_pre0) * 1000.0

            # 2. Upload fixed-address inputs, verify sealed registry, & replay ONE unified 3-stage trace!
            t_inf0 = time.perf_counter()
            self.registry.verify()
            slot = self.slots[bkt]
            self.vision_prog.upload_vision_tables(grid_thw, vtables)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pix.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.pix_in
            )
            self.backbone.upload_state_emb(st_emb)
            n_tok = self._upload_slot_inputs(slot, instruction, grid_thw, vtables)
            self.denoise_shared.update_runtime_steps(n_steps)
            self.denoise_shared.upload_noise(noise_t)

            assert slot.trace_id is not None
            ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
            actions = ttnn.to_torch(self.denoise_shared.out).float()[: C.CHUNK_SIZE, :act_d].numpy().copy()
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            tot_ms = (time.perf_counter() - t_all0) * 1000.0

            return actions, {"preprocess": pre_ms, "inference": inf_ms, "total": tot_ms}, bkt, n_tok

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
                self.denoise_shared.update_runtime_steps(int(n))
                for _ in range(n_warmup):
                    ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
                times: List[float] = []
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(self.device, slot.trace_id, cq_id=0, blocking=True)
                    times.append((time.perf_counter() - t0) * 1000.0)
                med = float(np.median(times))
                total_gb = _VISION_STREAM_GB + _PREFIX_STREAM_GB + int(n) * _DENOISE_STEP_STREAM_GB
                results.append(
                    {
                        "bucket": int(b),
                        "num_steps": int(n),
                        "median_ms": round(med, 3),
                        "p10_ms": round(float(np.percentile(times, 10)), 3),
                        "p90_ms": round(float(np.percentile(times, 90)), 3),
                        "hz": round(1000.0 / med, 2),
                        "eff_gbps": round(total_gb / (med / 1000.0), 1),
                    }
                )
        return results

    # Consistent alias with RDT2Megakernel / other megakernels
    benchmark_preset_replay = benchmark_replay

    def check_elf_rings(self, cache_dir: str | Path) -> Dict[str, Any]:
        """Verify all 3 stages pass the strict ``< 128 KiB`` 5-RISC ELF kernel-config ring gate."""
        from tt_lerobot.megakernel.fabric_tp.mesh import check_mesh_elf_ring

        out = {
            "EO1_VISION": check_mesh_elf_ring(cache_dir, {"brisc": "ev_brisc", "ncrisc": "ev_ncrisc", "trisc": "ev_trisc"}),
            "EO1_PREFIX": check_mesh_elf_ring(cache_dir, {"brisc": "ep_brisc", "ncrisc": "ep_ncrisc", "trisc": "ep_trisc"}),
            "EO1_DENOISE_LOOP": check_mesh_elf_ring(cache_dir, {"brisc": "ed_brisc", "ncrisc": "ed_ncrisc", "trisc": "ed_trisc"}),
        }
        out["all_pass"] = all(bool(v["passes_gate"]) for v in out.values())
        out["gate_bytes"] = L1_RING_GATE_BYTES
        return out

    def info(self) -> Dict[str, Any]:
        return {
            "model": self.repo_or_dir,
            "architecture": "EO-1 3.8B unified Qwen2.5-VL-3B + 2-layer MLP Flow-Matching VLA",
            "backend": "ttnn.generic_op 3-stage shared-arena 8-bank bfp8-W / bf16-A persistent megakernel",
            "kernel_digest": self.kernel_digest,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": [self.grid_x, self.grid_y],
            "dram_east_x": self.backbone.east_x,
            "num_cameras": self.cameras,
            "prompt_buckets": list(self.prompt_buckets),
            "default_num_steps": self.default_num_steps,
            "num_steps_range": [1, C.MAX_NUM_STEPS],
            "chunk_shape": [C.CHUNK_SIZE, self.env_action_dim],
            "max_action_dim": C.MAX_ACTION_DIM,
            "max_state_dim": C.MAX_STATE_DIM,
            "fidelity": {
                "vision_mm": self.vis_mm_fidelity,
                "prefix_mm": self.mm_fidelity,
                "denoise_mm": self.denoise_mm_fidelity,
                "attention": self.att_fidelity,
            },
            "shared_backbone_arena_gb": _PREFIX_STREAM_GB,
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

    def __enter__(self) -> "EO1Megakernel":
        self.warmup()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
