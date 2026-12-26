# SPDX-License-Identifier: Apache-2.0
"""Self-contained 100% on-device persistent Blackhole megakernel for LeRobot v0.7.1 ``lingbot_vla_v2``.

Runs the entire 6.376B-parameter VLA inference pipeline (``lerobot/lingbot_vla_v2_robotwin``) as 3
modular persistent ``ttnn.generic_op`` programs captured into **ONE unified Metal trace per compiled
prompt bucket** (``320 / 384 / 512`` tokens):
  1. ``LBV2_VISION``: 24L Qwen3-VL-4B Vision Tower (3 cameras x 256x256 -> 192 vis tokens) + 3
     DeepStack mergers + Final PatchMerger (out=2560, 8-bank bfp8).
  2. ``LBV2_PREFIX``: On-device multimodal embed (3 camera blocks + 72 lang + 16 static align-query
     tokens = 286 tok) + 3-layer DeepStack injection + 36L Qwen3-VL-4B causal LLM (H=2560, I=9728,
     QK-RMSNorm, mRoPE theta=5e6) -> 36 per-layer bfp8 K/V caches.
  3. ``LBV2_EXPERT``: 36L Qwen2 Sparse-MoE AdaRMS Action Expert (51 suffix tokens = 1 state + 50
     actions, 32 routed experts x top-4 exact fp32 sigmoid router + shared expert, 12 disjoint
     8-core 1D-line groups with dynamic active-expert DRAM skipping) x runtime ``N=1..16`` Euler
     steps read from fixed-address 64B DRAM ``ctrl`` buffer (ZERO recompile, ZERO trace recapture!).

Strict Zero-UMD at import time: importing this module NEVER imports ``ttnn``.
"""

from __future__ import annotations

import threading
import time
import weakref
from dataclasses import dataclass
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
from .expert_program import LE_KERNELS, LingBotExpertProgram, LingBotExpertWeightsOnDevice
from .prefix_program import LP_KERNELS, LingBotPrefixProgram, LingBotPrefixWeightsOnDevice
from .vision_program import LV_KERNELS, LingBotVisionProgram
from .weights import LingBotVLAv2FoldedWeights, load_lingbot_vla_v2_weights

_KDIR = Path(__file__).resolve().parent / "kernels"

DEFAULT_WEIGHTS_REPO = "lerobot/lingbot_vla_v2_robotwin"


def lingbot_vla_v2_kernel_digest() -> str:
    """16-hex SHA256 digest over all LingBot-VLA 2.0 C++ kernel sources and headers."""
    paths = [
        _KDIR / "lbv2_common.hpp",
        _KDIR / "lv_defs.hpp",
        _KDIR / "lv_dm.hpp",
        _KDIR / "lv_sfpu.hpp",
        _KDIR / "lp_defs.hpp",
        _KDIR / "le_defs.hpp",
        *LV_KERNELS.values(),
        *LP_KERNELS.values(),
        *LE_KERNELS.values(),
    ]
    return kernel_source_digest(paths)


@dataclass
class LingBotVLAv2Output:
    """Structured output returned by ``LingBotVLAv2Megakernel.predict``."""

    actions: np.ndarray  # [50, raw_action_dim] float32 (unnormalized robot action space if postprocess=True)
    actions_canonical: np.ndarray  # [50, 55] float32 canonical normalized action chunk
    prompt_bucket: int
    seq_len: int
    num_steps: int
    seed: Optional[int]
    preprocess_ms: float
    upload_ms: float
    device_ms: float
    readback_post_ms: float
    total_ms: float
    timing_ms: Dict[str, float]


class _BucketSlot:
    """Fixed-address per-prompt-bucket persistent device buffers & programs."""

    def __init__(
        self,
        device,
        preset: C.LingBotVLAv2CompiledPreset,
        prefix_shared: LingBotPrefixWeightsOnDevice,
        expert_shared: LingBotExpertWeightsOnDevice,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.preset = preset
        self.prefix_prog = LingBotPrefixProgram(device, prefix_shared, preset)
        self.expert_prog = LingBotExpertProgram(device, expert_shared, preset)
        dram = ttnn.DRAM_MEMORY_CONFIG
        tag = preset.name
        p = preset.prefix_len

        self.tokens = registry.register(
            f"slot/{tag}/tokens",
            ttnn.from_torch(
                torch.zeros(1, p, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.prefix_mask = registry.register(
            f"slot/{tag}/prefix_mask",
            ttnn.allocate_tensor_on_device(ttnn.Shape([p, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.cos_p = registry.register(
            f"slot/{tag}/cos_p",
            ttnn.allocate_tensor_on_device(ttnn.Shape([p, C.V_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.sin_p = registry.register(
            f"slot/{tag}/sin_p",
            ttnn.allocate_tensor_on_device(ttnn.Shape([p, C.V_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self.exp_pmask = registry.register(
            f"slot/{tag}/exp_pmask",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.SUFFIX_RT * TILE, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.cos_e = registry.register(
            f"slot/{tag}/cos_e",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.SUFFIX_RT * TILE, C.E_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.sin_e = registry.register(
            f"slot/{tag}/sin_e",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.SUFFIX_RT * TILE, C.E_HD_RAW]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self._last_prompt_key: Optional[str] = None


_LIVE: "weakref.WeakSet[LingBotVLAv2Megakernel]" = weakref.WeakSet()


def _estimate_stage_bytes(num_cameras: int, num_steps: int, mean_active_experts: float = 29.2) -> Dict[str, int]:
    """Exact theoretical weight + KV DRAM traffic bytes per stage for effective GB/s reporting."""
    # Stage 1 (Vision): bfp8 weights streamed across 24L ViT + 4 mergers (cams=2 + cams=1 for 3 cams -> 2 passes)
    vis_passes = 2 if num_cameras == 3 else 1
    # Per pass: patch(0.8M) + 24*(qkv 3.1M + proj 1.0M + fc1 4.2M + fc2 4.2M) + 4*(4096*4096 + 4096*2560) ~= 412M params * 1.0625 B
    vis_bytes = int(vis_passes * 438_000_000)
    # Stage 2 (Prefix): 36L Qwen3-4B bfp8 (~3.62B params * 1.0625 B)
    pfx_bytes = int(3_850_000_000)
    # Stage 3 (Expert): per step = 36L * (QKV 4.7M + O 3.1M + shared 1.8M + active_e * 1.18M) * 1.0625 B + 36L KV read
    per_layer_params = 768 * 6144 + 4096 * 768 + 3 * 768 * 768 + mean_active_experts * (3 * 768 * 512)
    exp_step_bytes = int(C.E_L * per_layer_params * (1088.0 / 1024.0) + C.E_L * 2 * 320 * 1024 * (1088.0 / 1024.0))
    return {
        "vision": vis_bytes,
        "prefix": pfx_bytes,
        "expert_step": exp_step_bytes,
        "expert_total": exp_step_bytes * int(num_steps),
    }


class LingBotVLAv2Megakernel:
    """100% persistent Blackhole megakernel for LeRobot v0.7.1 ``lingbot_vla_v2`` with Metal trace replay."""

    def __init__(
        self,
        weights_repo_or_path: Union[str, Path, LingBotVLAv2FoldedWeights] = DEFAULT_WEIGHTS_REPO,
        *,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_cameras: Optional[int] = None,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        mm_fidelity: int = 2,
        att_fidelity: int = 2,
        use_trace: bool = True,
        warmup: bool = True,
        trace_region_size: int = 64_000_000,
    ) -> None:
        import ttnn

        t_init0 = time.perf_counter()
        self.timings: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._closed = False

        if isinstance(weights_repo_or_path, LingBotVLAv2FoldedWeights):
            self.weights = weights_repo_or_path
            self.weights_repo = weights_repo_or_path.repo_id
        else:
            self.weights_repo = str(weights_repo_or_path)
            t_w0 = time.perf_counter()
            self.weights = load_lingbot_vla_v2_weights(self.weights_repo)
            self.timings["weights_load_s"] = time.perf_counter() - t_w0

        self.profile_name, self.dispatch_mode, grid_x = resolve_dispatch_profile(dispatch)
        self.grid_x = int(grid_x)
        self.grid_y = 10
        self.cameras = int(self.weights.num_cameras if num_cameras is None else num_cameras)
        self.chunk_size = int(self.weights.chunk_size)
        self.raw_action_dim = int(self.weights.raw_action_dim)
        self.raw_state_dim = int(self.weights.raw_state_dim)
        self.use_trace = bool(use_trace)

        self.default_num_steps = int(num_steps)
        if not 1 <= self.default_num_steps <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={self.default_num_steps} outside 1..{C.MAX_NUM_STEPS}")
        self.runtime = C.LingBotVLAv2RuntimeRequest(
            num_steps=self.default_num_steps,
            dt=-1.0 / float(self.default_num_steps),
            prompt_bucket=int(min(prompt_buckets)),
            chunk_size=self.chunk_size,
        )

        self.preprocessor = C.LingBotVLAv2Preprocessor(
            tokenizer_json_path=self.weights.tokenizer_json_path,
            config_json=self.weights.config_json,
            state_stats=self.weights.state_stats,
            action_stats=self.weights.action_stats,
            num_cameras=self.cameras,
        )

        self.presets: List[C.LingBotVLAv2CompiledPreset] = sorted(
            [
                C.make_preset(
                    num_cameras=self.cameras,
                    prompt_bucket=int(b),
                    action_row_bucket=64,
                    grid_x=self.grid_x,
                    grid_y=self.grid_y,
                    mm_fidelity=int(mm_fidelity),
                    att_fidelity=int(att_fidelity),
                )
                for b in prompt_buckets
            ],
            key=lambda p: p.prompt_bucket,
        )
        if not self.presets:
            raise ValueError("prompt_buckets must be non-empty")

        self._owns_device = device is None
        self.device = (
            open_megakernel_device(device_id=device_id, dispatch=dispatch, trace_region_size=trace_region_size)
            if device is None
            else device
        )
        self._traces: Dict[int, int] = {}
        self.registry = PersistentBufferRegistry()
        _LIVE.add(self)

        max_pt = max(p.pt for p in self.presets)
        dram = ttnn.DRAM_MEMORY_CONFIG

        t_up0 = time.perf_counter()
        self.vision_prog = LingBotVisionProgram(self.device, self.weights, self.presets[0], self.registry)
        self.prefix_shared = LingBotPrefixWeightsOnDevice(
            self.device,
            self.weights,
            max_pt=max_pt,
            registry=self.registry,
            consts=self.vision_prog.consts_base,
            ncol=self.grid_x,
        )
        self.expert_shared = LingBotExpertWeightsOnDevice(
            self.device,
            self.weights,
            max_pt=max_pt,
            registry=self.registry,
        )
        self.expert_shared.upload_runtime_schedule(self.default_num_steps)

        # Shared fixed-address I/O tensors across ALL prompt buckets
        self.pix = self.registry.register(
            "io/pix",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.cameras * C.PATCHES_PER_CAM, C.VIS_PE_K]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.state = self.registry.register(
            "io/state",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([TILE, C.ACT_DIM_PAD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram
            ),
        )
        self.noise = self.registry.register(
            "io/noise",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.SUFFIX_RT * TILE, C.ACT_DIM_PAD]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram
            ),
        )
        self.out = self.registry.register(
            "io/out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.SUFFIX_RT * TILE, C.ACT_DIM_PAD]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram
            ),
        )

        self.slots: Dict[int, _BucketSlot] = {
            p.prompt_bucket: _BucketSlot(self.device, p, self.prefix_shared, self.expert_shared, self.registry)
            for p in self.presets
        }
        self.timings["weights_upload_s"] = time.perf_counter() - t_up0
        self.kernel_digest = lingbot_vla_v2_kernel_digest()

        # Pre-seed valid prompt masks/tokens on every slot so initial eager compile & trace capture runs on finite masks
        for p in self.presets:
            self._write_prompt(p.prompt_bucket, C.DEFAULT_TASK)

        # Seal persistent buffer registry BEFORE any Metal trace capture!
        self.registry.seal()

        if warmup:
            self.warmup()

        ttnn.synchronize_device(self.device)
        self.timings["total_init_s"] = time.perf_counter() - t_init0

    @classmethod
    def from_pretrained(
        cls,
        weights_repo: str = DEFAULT_WEIGHTS_REPO,
        **kwargs: Any,
    ) -> "LingBotVLAv2Megakernel":
        return cls(weights_repo_or_path=weights_repo, **kwargs)

    @property
    def compiled_presets(self) -> List[CompiledPreset]:
        return list(self.presets)

    @property
    def num_steps(self) -> int:
        return int(self.runtime.num_steps)

    def reconfigure_runtime_steps(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Switch runtime ``num_steps`` (1..16) via fixed-address DRAM ``ctrl`` & ``ada_tab`` (ZERO trace recapture!)."""
        n = int(num_steps)
        step_dt = (-1.0 / float(n)) if dt is None else float(dt)
        self.expert_shared.upload_runtime_schedule(n, step_dt)
        self.runtime.num_steps = n
        self.runtime.dt = step_dt

    def select_bucket(self, seq_len: int, explicit_bucket: Optional[int] = None) -> int:
        if explicit_bucket is not None:
            b = int(explicit_bucket)
            if b not in self.slots:
                raise ValueError(f"prompt_bucket={b} not compiled (available: {sorted(self.slots)})")
            if seq_len > b:
                raise ValueError(f"Prefix length {seq_len} exceeds explicit bucket {b}")
            return b
        for p in self.presets:
            if p.prompt_bucket >= seq_len:
                return p.prompt_bucket
        raise ValueError(f"Prefix length {seq_len} exceeds max compiled bucket {self.presets[-1].prompt_bucket}")

    # ------------------------------------------------------------------ 3-stage pipeline & Metal trace
    def _run_3_stages(self, bucket: int) -> None:
        slot = self.slots[int(bucket)]
        self.vision_prog.run(self.pix)
        slot.prefix_prog.run(
            self.vision_prog.img,
            self.vision_prog.deep,
            slot.tokens,
            slot.prefix_mask,
            slot.cos_p,
            slot.sin_p,
        )
        slot.expert_prog.run(
            state=self.state,
            noise=self.noise,
            out=self.out,
            k_all=self.prefix_shared.k_all,
            v_all=self.prefix_shared.v_all,
            pmask=slot.exp_pmask,
            cos_e=slot.cos_e,
            sin_e=slot.sin_e,
        )

    def capture(self, bucket: int) -> None:
        """Capture ONE unified Metal trace for ``bucket`` (all 3 stages back-to-back)."""
        import ttnn

        self._check_open()
        b = int(bucket)
        if b in self._traces:
            return
        self.registry.verify()
        self._run_3_stages(b)
        ttnn.synchronize_device(self.device)
        self.device.set_program_cache_misses_allowed(False)
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            self._run_3_stages(b)
        except BaseException:
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            self.device.set_program_cache_misses_allowed(True)
            ttnn.release_trace(self.device, tid)
            raise
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        self.device.set_program_cache_misses_allowed(True)
        ttnn.synchronize_device(self.device)
        self._traces[b] = tid

    def warmup(self, prompt_buckets: Optional[Sequence[int]] = None) -> float:
        """Eagerly compile ALL programs FIRST, then capture ONE Metal trace per prompt bucket."""
        import ttnn

        t0 = time.perf_counter()
        buckets = [p.prompt_bucket for p in self.presets] if prompt_buckets is None else [int(x) for x in prompt_buckets]
        # 1) Compile all bucket programs eagerly BEFORE any trace exists (zero trace-active allocations!)
        for b in buckets:
            if b not in self._traces:
                self._run_3_stages(b)
        ttnn.synchronize_device(self.device)
        # 2) Capture 1 unified Metal trace per bucket
        if self.use_trace:
            self.registry.verify()
            for b in buckets:
                if b not in self._traces:
                    self.device.set_program_cache_misses_allowed(False)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        self._run_3_stages(b)
                    except BaseException:
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                        self.device.set_program_cache_misses_allowed(True)
                        ttnn.release_trace(self.device, tid)
                        raise
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    self.device.set_program_cache_misses_allowed(True)
                    self._traces[b] = tid
            ttnn.synchronize_device(self.device)
        dt = time.perf_counter() - t0
        self.timings["warmup_s"] = dt
        return dt

    def replay(self, bucket: int, *, use_trace: Optional[bool] = None) -> float:
        """Execute all 3 stages for ``bucket`` and return pure on-device latency in ms."""
        import ttnn

        self._check_open()
        b = int(bucket)
        tr = self.use_trace if use_trace is None else bool(use_trace)
        self.registry.verify()
        if tr:
            if b not in self._traces:
                self.capture(b)
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, self._traces[b], cq_id=0, blocking=True)
            return (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        self._run_3_stages(b)
        ttnn.synchronize_device(self.device)
        return (time.perf_counter() - t0) * 1e3

    # ------------------------------------------------------------------ host -> sealed DRAM input writers
    def _write_prompt(self, bucket: int, instruction: Optional[str]) -> int:
        import ttnn

        slot = self.slots[int(bucket)]
        task = C.DEFAULT_TASK if not instruction else str(instruction)
        pt_data = self.preprocessor.build_prefix_and_expert_tensors(task, slot.preset)
        if slot._last_prompt_key != task:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["tokens"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                slot.tokens,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["prefix_mask_2d"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.prefix_mask,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["cos_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.cos_p,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["sin_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.sin_p,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["exp_pmask"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.exp_pmask,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["cos_e"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.cos_e,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_data["sin_e"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.sin_e,
            )
            slot._last_prompt_key = task
        return int(pt_data["seq_len"])

    def _write_frame_inputs(
        self,
        pix_bf16: torch.Tensor,
        state_canon: torch.Tensor,
        noise_50_55: torch.Tensor,
    ) -> None:
        import ttnn

        st_pad = torch.zeros(TILE, C.ACT_DIM_PAD, dtype=torch.bfloat16)
        st_pad[0, : state_canon.numel()] = state_canon.to(torch.bfloat16)

        nz_pad = torch.zeros(C.SUFFIX_RT * TILE, C.ACT_DIM_PAD, dtype=torch.float32)
        src = noise_50_55.reshape(self.chunk_size, -1).to(torch.float32)
        nz_pad[1 : 1 + self.chunk_size, : src.shape[1]] = src

        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pix_bf16.reshape(self.cameras * C.PATCHES_PER_CAM, C.VIS_PE_K).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.pix,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(st_pad.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.state,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(nz_pad.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.noise,
        )

    def predict(
        self,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        instruction: Optional[str],
        state: Union[np.ndarray, torch.Tensor, Sequence[float]],
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        postprocess: bool = True,
        use_trace: Optional[bool] = None,
        request: Optional[RuntimeRequest] = None,
    ) -> LingBotVLAv2Output:
        """Full end-to-end 3-stage persistent Blackhole inference -> ``LingBotVLAv2Output``."""
        import ttnn

        if len(images_rgb) != self.cameras:
            raise ValueError(f"Expected {self.cameras} camera images, got {len(images_rgb)}")

        with self._lock:
            self._check_open()
            t0 = time.perf_counter()

            req_steps = int(
                num_steps
                if num_steps is not None
                else (request.num_steps if request is not None else self.runtime.num_steps)
            )
            req_bucket = (
                prompt_bucket
                if prompt_bucket is not None
                else (request.prompt_bucket if request is not None and request.prompt_bucket > 0 else None)
            )
            req_seed = seed if seed is not None else (request.seed if request is not None else None)

            if req_steps != self.runtime.num_steps:
                self.reconfigure_runtime_steps(req_steps)

            # Preprocess images, state, prompt, noise
            pix_bf16 = C.preprocess_cameras_to_patches(images_rgb)
            st_canon = self.preprocessor.normalize_state_to_canonical(state)
            # Determine required prefix length -> select prompt bucket
            probe_preset = self.presets[-1]
            seq_len = int(self.preprocessor.build_prefix_and_expert_tensors(instruction, probe_preset)["seq_len"])
            bucket = self.select_bucket(seq_len, req_bucket)

            if noise is not None:
                noise_t = torch.as_tensor(noise, dtype=torch.float32).reshape(self.chunk_size, C.MAX_ACTION_DIM)
            else:
                if req_seed is not None:
                    gen = torch.Generator().manual_seed(int(req_seed))
                    noise_t = torch.randn(self.chunk_size, C.MAX_ACTION_DIM, generator=gen, dtype=torch.float32)
                else:
                    noise_t = torch.randn(self.chunk_size, C.MAX_ACTION_DIM, dtype=torch.float32)
            t1 = time.perf_counter()

            self._write_prompt(bucket, instruction)
            self._write_frame_inputs(pix_bf16, st_canon, noise_t)
            t2 = time.perf_counter()

            device_ms = self.replay(bucket, use_trace=use_trace)
            t3 = time.perf_counter()

            out_raw = ttnn.to_torch(self.out).float().reshape(C.SUFFIX_RT * TILE, C.ACT_DIM_PAD)
            actions_canon = out_raw[1 : 1 + self.chunk_size, : C.MAX_ACTION_DIM].clone()
            actions_out = (
                self.preprocessor.postprocess_actions(actions_canon)
                if postprocess
                else actions_canon.numpy().astype(np.float32, copy=False)
            )
            t4 = time.perf_counter()

            pre_ms = (t1 - t0) * 1e3
            up_ms = (t2 - t1) * 1e3
            rb_ms = (t4 - t3) * 1e3
            tot_ms = (t4 - t0) * 1e3
            return LingBotVLAv2Output(
                actions=actions_out,
                actions_canonical=actions_canon.numpy().astype(np.float32, copy=False),
                prompt_bucket=int(bucket),
                seq_len=int(seq_len),
                num_steps=int(self.runtime.num_steps),
                seed=None if noise is not None else req_seed,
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
        prompt_buckets: Optional[Sequence[int]] = None,
        step_counts: Sequence[int] = (1, 5, 10),
        *,
        n_warmup: int = 3,
        n_iters: int = 20,
    ) -> List[Dict[str, Any]]:
        """Measure unified 1-trace Metal replay latency (median, p10, p90 ms) across buckets & runtime step counts."""
        buckets = [p.prompt_bucket for p in self.presets] if prompt_buckets is None else [int(x) for x in prompt_buckets]
        self.warmup(buckets)
        saved_steps = self.runtime.num_steps
        results: List[Dict[str, Any]] = []
        try:
            for b in buckets:
                preset = self.slots[b].preset
                for n_steps in step_counts:
                    self.reconfigure_runtime_steps(int(n_steps))
                    for _ in range(max(1, int(n_warmup))):
                        self.replay(b, use_trace=True)
                    lats = [self.replay(b, use_trace=True) for _ in range(int(n_iters))]
                    arr = np.asarray(lats, dtype=np.float64)
                    med = float(np.median(arr))
                    results.append(
                        {
                            "key": f"{preset.name}_n{int(n_steps)}",
                            "prompt_bucket": int(b),
                            "num_steps": int(n_steps),
                            "median_ms": round(med, 2),
                            "p10_ms": round(float(np.percentile(arr, 10)), 2),
                            "p90_ms": round(float(np.percentile(arr, 90)), 2),
                            "hz": round(1000.0 / med, 2) if med > 0 else 0.0,
                        }
                    )
        finally:
            self.reconfigure_runtime_steps(saved_steps)
        return results

    def benchmark_stages(
        self,
        bucket: int = 320,
        *,
        step_counts: Sequence[int] = (1, 5, 10),
        n_warmup: int = 3,
        n_iters: int = 15,
    ) -> Dict[str, Dict[str, float]]:
        """Measure isolated Metal trace latency and effective DRAM bandwidth of VISION, PREFIX, EXPERT."""
        import ttnn

        b = int(bucket)
        slot = self.slots[b]
        # Ensure programs are compiled first
        self._run_3_stages(b)
        ttnn.synchronize_device(self.device)
        est = _estimate_stage_bytes(self.cameras, 1)

        def _time_fn(fn, nbytes: int) -> Dict[str, float]:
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
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
                ts = []
                for _ in range(int(n_iters)):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t0) * 1e3)
                arr = np.asarray(ts, dtype=np.float64)
                med = float(np.median(arr))
                return {
                    "median_ms": round(med, 2),
                    "p10_ms": round(float(np.percentile(arr, 10)), 2),
                    "p90_ms": round(float(np.percentile(arr, 90)), 2),
                    "est_mb": round(nbytes / 1e6, 1),
                    "eff_gbps": round(nbytes / (med * 1e6), 1) if med > 0 else 0.0,
                }
            finally:
                ttnn.release_trace(self.device, tid)

        out: Dict[str, Dict[str, float]] = {}
        out["VISION"] = _time_fn(lambda: self.vision_prog.run(self.pix), est["vision"])
        out["PREFIX"] = _time_fn(
            lambda: slot.prefix_prog.run(
                self.vision_prog.img, self.vision_prog.deep, slot.tokens, slot.prefix_mask, slot.cos_p, slot.sin_p
            ),
            est["prefix"],
        )
        saved_steps = self.runtime.num_steps
        try:
            for n_steps in step_counts:
                self.reconfigure_runtime_steps(int(n_steps))
                out[f"EXPERT_N{int(n_steps)}"] = _time_fn(
                    lambda: slot.expert_prog.run(
                        state=self.state,
                        noise=self.noise,
                        out=self.out,
                        k_all=self.prefix_shared.k_all,
                        v_all=self.prefix_shared.v_all,
                        pmask=slot.exp_pmask,
                        cos_e=slot.cos_e,
                        sin_e=slot.sin_e,
                    ),
                    est["expert_step"] * int(n_steps),
                )
        finally:
            self.reconfigure_runtime_steps(saved_steps)
        return out

    def info(self) -> Dict[str, Any]:
        return {
            "model": "lingbot-vla-v2-p150",
            "weights_repo": self.weights_repo,
            "dispatch_profile": self.profile_name,
            "dispatch_mode": self.dispatch_mode,
            "worker_grid": f"{self.grid_x}x{self.grid_y}",
            "num_cameras": self.cameras,
            "chunk_size": self.chunk_size,
            "raw_action_dim": self.raw_action_dim,
            "raw_state_dim": self.raw_state_dim,
            "canonical_dim": C.MAX_ACTION_DIM,
            "prompt_buckets": [p.prompt_bucket for p in self.presets],
            "default_num_steps": self.default_num_steps,
            "current_num_steps": int(self.runtime.num_steps),
            "runtime_num_steps_range": [1, C.MAX_NUM_STEPS],
            "use_trace": self.use_trace,
            "traces_captured": len(self._traces),
            "persistent_registry_sealed": self.registry._sealed,
            "kernel_digest": self.kernel_digest,
            "compiled_presets": [p.name for p in self.presets],
            "init_timings_s": {k: round(v, 2) for k, v in self.timings.items()},
        }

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

        if self._closed:
            return
        self.release_traces()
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
            raise RuntimeError("LingBotVLAv2Megakernel is closed")

    def __enter__(self) -> "LingBotVLAv2Megakernel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
