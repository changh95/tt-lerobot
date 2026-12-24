"""Self-contained modular persistent Blackhole megakernel for MolmoAct2 (``allenai/MolmoAct2-LIBERO-LeRobot``).

Runs the entire 5.4B-parameter VLA inference pipeline as 3 modular persistent ``ttnn.generic_op``
programs captured into ONE Metal trace per compiled prompt bucket (``512 / 576 / 640`` tokens):
  - Stage 1 (``MOLMO_VISION``): 25-layer SigLIP-1152 (378x378 -> 729 patches padded to 768, fusing
    layers 24 & 18) + 2x2 masked attention pooling (196 tokens/cam, fp32 softmax) + SwiGLU projector
    (1152 -> 9728 -> 2560, with ``wte[image_patch_id]`` folded as output bias).
  - Stage 2 (``MOLMO_PREFIX``): Interleaved Text & Vision embedding + 36-layer Qwen3-4B VLM
    (hidden=2560, H_Q=32, H_KV=8, GQA 4:1, head_dim=128, QK-RMSNorm, RoPE theta=5e6, SwiGLU=9728,
    causal + image-block bidirectional mask) -> 36 per-layer K/V caches [P, 1024].
  - Stage 3 (``MOLMO_EXPERT``): One-time 36-layer Context K/V projection (1024 -> 768 + RMSNorm(768)
    + per-head k_norm RMSNorm(96)) + runtime ``N`` Euler steps (``1..16``, ``dt = +1/N``, read from
    fixed-address 64-byte DRAM ``ctrl`` buffer inside the captured Metal trace, zero recapture!) of
    action_embed (32 -> 768) + 36-layer AdaLN-Zero ActionExpertBlock (hidden=768, 8 heads,
    head_dim=96, self-attn w/ QK-RMSNorm & exact 96D RoPE via ``P_ROT96``, cross-attn w/ Q-RMSNorm
    over layer K/V cache, SwiGLU=3072) + masked final_layer (768 -> 32).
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
from .expert_program import ME_KERNELS, MolmoExpertProgram, MolmoExpertWeightsOnDevice
from .prefix_program import MP_KERNELS, MolmoPrefixProgram, MolmoPrefixWeightsOnDevice
from .vision_program import MV_KERNELS, MolmoVisionProgram
from .weights import MolmoAct2FoldedWeights, load_molmoact2_weights

_KDIR = Path(__file__).resolve().parent / "kernels"


def molmoact2_kernel_digest() -> str:
    """16-hex SHA256 digest over all MolmoAct2 C++ kernel sources and headers."""
    paths = [
        _KDIR / "molmo_common.hpp",
        _KDIR / "mv_defs.hpp",
        _KDIR / "mp_defs.hpp",
        _KDIR / "me_defs.hpp",
        *MV_KERNELS.values(),
        *MP_KERNELS.values(),
        *ME_KERNELS.values(),
    ]
    return kernel_source_digest(paths)


class _BucketSlot:
    """Fixed-address per-prompt-bucket persistent device buffers & programs."""

    def __init__(
        self,
        device,
        preset: C.MolmoAct2CompiledPreset,
        prefix_shared: MolmoPrefixWeightsOnDevice,
        expert_shared: MolmoExpertWeightsOnDevice,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.preset = preset
        self.prefix_prog = MolmoPrefixProgram(device, prefix_shared, preset)
        self.expert_prog = MolmoExpertProgram(device, expert_shared, preset)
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
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )
        self._last_prompt_shape_key: Optional[Tuple[str, int]] = None


_LIVE: "weakref.WeakSet[MolmoAct2Megakernel]" = weakref.WeakSet()


class MolmoAct2Megakernel:
    """Modular persistent Blackhole megakernel for MolmoAct2 with sealed persistent buffers & Metal trace replay."""

    def __init__(
        self,
        weights_repo_or_path: Union[str, Path] = "allenai/MolmoAct2-LIBERO-LeRobot",
        *,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_cameras: int = 2,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        mm_fidelity: int = 2,
        att_fidelity: int = 2,
        bidirectional_image_attn: bool = True,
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

        self.weights: MolmoAct2FoldedWeights = load_molmoact2_weights(
            weights_repo_or_path, action_dim_override=action_dim_override
        )
        self.horizon = self.weights.chunk_size
        self.action_dim = self.weights.action_dim_raw
        cfg = self.weights.config_json
        self.preprocessor = C.MolmoAct2Preprocessor(
            tokenizer_dir=self.weights.tokenizer_dir,
            state_q01=self.weights.state_q01,
            state_q99=self.weights.state_q99,
            state_mask=self.weights.state_mask,
            action_q01=self.weights.action_q01,
            action_q99=self.weights.action_q99,
            action_mask=self.weights.action_mask,
            num_cameras=self.cameras,
            action_dim=self.action_dim,
            setup_type=str(cfg.get("setup_type", C.DEFAULT_SETUP_TYPE)),
            control_mode=str(cfg.get("control_mode", C.DEFAULT_CONTROL_MODE)),
            add_setup_tokens=bool(cfg.get("add_setup_tokens", True)),
            add_control_tokens=bool(cfg.get("add_control_tokens", True)),
            normalize_language=bool(cfg.get("normalize_language", True)),
            num_state_tokens=int(cfg.get("num_state_tokens", C.NUM_STATE_TOKENS)),
            bidirectional_image_attn=bidirectional_image_attn,
        )

        self.presets: List[C.MolmoAct2CompiledPreset] = sorted(
            [
                C.make_preset(
                    num_cameras=self.cameras,
                    prompt_bucket=int(b),
                    action_row_bucket=32,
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
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.vision_prog = MolmoVisionProgram(self.device, self.weights, self.presets[0], self.registry)
        self.prefix_shared = MolmoPrefixWeightsOnDevice(
            self.device,
            self.weights,
            max_pt=max_pt,
            registry=self.registry,
            consts=self.vision_prog.consts_base,
            ncol=self.grid_x,
        )
        self.expert_shared = MolmoExpertWeightsOnDevice(
            self.device, self.weights, max_pt=max_pt, registry=self.registry, consts=self.vision_prog.consts_base
        )
        self.expert_shared.upload_runtime_schedule(self.default_num_steps)

        # Shared fixed-address I/O buffers across all prompt buckets
        self.im2col = self.registry.register(
            "io/im2col",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.cameras * C.S_M * TILE, C.S_KP * TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                dram,
            ),
        )
        self.noise = self.registry.register(
            "io/noise",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram),
        )
        self.out = self.registry.register(
            "io/out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram),
        )

        self.slots: Dict[int, _BucketSlot] = {
            p.prompt_bucket: _BucketSlot(self.device, p, self.prefix_shared, self.expert_shared, self.registry)
            for p in self.presets
        }
        self.kernel_digest = molmoact2_kernel_digest()

    @property
    def compiled_presets(self) -> List[CompiledPreset]:
        return list(self.presets)

    def select_bucket(self, seq_len: int, explicit_bucket: Optional[int] = None) -> int:
        if explicit_bucket is not None:
            b = int(explicit_bucket)
            if b not in self.slots:
                raise ValueError(f"prompt_bucket={b} not compiled (available: {sorted(self.slots)})")
            if seq_len > b:
                raise ValueError(f"Prompt length {seq_len} exceeds explicit bucket {b}")
            return b
        for p in self.presets:
            if p.prompt_bucket >= seq_len:
                return p.prompt_bucket
        raise ValueError(f"Prompt length {seq_len} exceeds max compiled bucket {self.presets[-1].prompt_bucket}")

    def _run_3_stages(self, bucket: int) -> None:
        slot = self.slots[bucket]
        self.vision_prog.run(self.im2col)
        slot.prefix_prog.run(
            self.vision_prog.img_rm, slot.tokens, slot.prefix_mask, slot.cos_p, slot.sin_p
        )
        slot.expert_prog.run(
            noise=self.noise,
            out=self.out,
            k_all=self.prefix_shared.k_all,
            v_all=self.prefix_shared.v_all,
            pmask=slot.exp_pmask,
        )

    def capture(self, bucket: int) -> None:
        """Seal persistent buffers and capture ONE Metal trace for ``bucket`` (all 3 stages!)."""
        import ttnn

        self._check_open()
        b = int(bucket)
        if b in self._traces:
            return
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
        state: Union[np.ndarray, torch.Tensor, Sequence[float]],
        noise_10_32: torch.Tensor,
        num_steps: int,
        dt: Optional[float] = None,
        tokenized: Optional[Tuple[List[int], List[int]]] = None,
    ) -> None:
        import ttnn

        slot = self.slots[bucket]
        # 1. Runtime schedule (64 B ctrl + mod_tab; no-op if unchanged!)
        self.expert_shared.upload_runtime_schedule(num_steps, dt)

        # 2. Vision im2col patches [cameras * 768, 608] bf16
        im2 = torch.cat([C.preprocess_image_to_im2col(im) for im in images_rgb], dim=0).to(torch.bfloat16).contiguous()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(im2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.im2col,
        )

        # 3. Token stream + cached mask/RoPE: check prompt cache key BEFORE building 2D mask & RoPE!
        ids, tt = tokenized if tokenized is not None else self.preprocessor.tokenize(prompt, state)
        tok_i32 = self.preprocessor.build_tokens_tensor(ids, slot.preset)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(tok_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            slot.tokens,
        )
        shape_key = (prompt.strip(), len(ids))
        if slot._last_prompt_shape_key != shape_key:
            mr = self.preprocessor.build_mask_rope_tensors(prompt, ids, tt, slot.preset)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(mr["prefix_mask_2d"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.prefix_mask,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(mr["cos_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.cos_p,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(mr["sin_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.sin_p,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(mr["exp_pmask"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                slot.exp_pmask,
            )
            slot._last_prompt_shape_key = shape_key

        # 4. Masked Gaussian initial noise [32, 32] fp32 (rows 0..horizon-1, cols 0..action_dim-1 active)
        nz_pad = torch.zeros(TILE, TILE, dtype=torch.float32)
        src = noise_10_32.reshape(-1, noise_10_32.shape[-1]).to(torch.float32)
        h_n = min(self.horizon, src.shape[0])
        d_n = min(self.action_dim, src.shape[1])
        nz_pad[:h_n, :d_n] = src[:h_n, :d_n]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(nz_pad.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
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
    ) -> Tuple[np.ndarray, float, int]:
        """Run end-to-end 3-stage persistent Blackhole megakernel -> ``(actions [10, 7], infer_ms, bucket)``."""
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

        ids, tt = self.preprocessor.tokenize(prompt, state)
        bucket = self.select_bucket(len(ids), req_bucket)
        self.capture(bucket)

        if noise is not None:
            noise_t = torch.as_tensor(noise, dtype=torch.float32)
        else:
            if req_seed is not None:
                gen = torch.Generator().manual_seed(int(req_seed))
                noise_t = torch.randn(self.horizon, C.MAX_ACTION_DIM, generator=gen, dtype=torch.float32)
            else:
                noise_t = torch.randn(self.horizon, C.MAX_ACTION_DIM, dtype=torch.float32)

        t0 = time.perf_counter()
        self._write_inputs(
            bucket=bucket,
            images_rgb=images_rgb,
            prompt=prompt,
            state=state,
            noise_10_32=noise_t,
            num_steps=req_steps,
            tokenized=(ids, tt),
        )
        out_dev = self.replay(bucket)
        out_host = ttnn.to_torch(out_dev)[: self.horizon, : self.action_dim].float()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        actions = self.preprocessor.unnormalize_actions(out_host)
        return actions, lat_ms, bucket

    def benchmark_preset_replay(
        self,
        prompt_buckets: Optional[Sequence[int]] = None,
        step_counts: Sequence[int] = (1, 4, 8, 10),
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
        self.expert_shared.upload_runtime_schedule(self.default_num_steps)
        return results

    def info(self) -> Dict[str, Any]:
        return {
            "model": "molmoact2-base-p150",
            "weights_repo": self.weights_repo,
            "dispatch_profile": self.profile_name,
            "dispatch_mode": self.dispatch_mode,
            "worker_grid": f"{self.grid_x}x{self.grid_y}",
            "num_cameras": self.cameras,
            "action_horizon": self.horizon,
            "action_dim": self.action_dim,
            "action_row_bucket": 32,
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
            raise RuntimeError("MolmoAct2Megakernel is closed")

    def __enter__(self) -> "MolmoAct2Megakernel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
